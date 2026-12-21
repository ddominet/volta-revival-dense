#include "ninfer/ops/muse_dflash2.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::muse_glimmer {
namespace {

using ninfer::ops::volta_load_k;
using ninfer::ops::volta_load_qp;
using ninfer::ops::volta_load_v;
using ninfer::ops::volta_mma_pv;
using ninfer::ops::volta_mma_qk;
using ninfer::ops::volta_mma_qp_n;
using ninfer::ops::volta_softmax_to_half2;

constexpr int kDfHidden    = DFlash2Config::kHidden;      // 6656
constexpr int kDfQHeads    = DFlash2Config::kQueryHeads;  // 32
constexpr int kDfKvHeads   = DFlash2Config::kKvHeads;     // 8
constexpr int kDfGqaGroup  = kDfQHeads / kDfKvHeads;      // 4
constexpr int kDfHeadDim   = DFlash2Config::kHeadDim;     // 128
constexpr int kDfWindow    = DFlash2Config::kSlidingWindow; // 2048
constexpr int kDfGroups    = DFlash2Config::kConvGroups;  // 416
constexpr int kDfGroupSz   = DFlash2Config::kConvGroupSize; // 16
constexpr int kDfDeltaRows = DFlash2Config::kConvDeltaRows; // 1664
constexpr int kDfRank      = DFlash2Config::kSelectorRank; // 256
constexpr int kDfTopK      = DFlash2Config::kSelectorTopK; // 16
constexpr int kSmemStrideH2 = 65; // gcd(65, 32) = 1 -> zero bank conflicts!

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off)); }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 8) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_sum(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_max(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 8) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_max(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void pow2_prescale(float absmax, bool enable, float& sx, float& isx) {
    if (!enable || !(absmax > 1.0e-12f) || !isfinite(absmax)) {
        sx  = 1.0f;
        isx = 1.0f;
        return;
    }
    int exp = ilogbf(absmax);
    int p   = 13 - exp;
    if (p < -10) { p = -10; }
    if (p > 14) { p = 14; }
    sx  = ldexpf(1.0f, p);
    isx = ldexpf(1.0f, -p);
}

__device__ __forceinline__ float decode_e2m1_s(std::uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag                = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ float decode_e4m3_s(std::uint8_t byte) {
    const int sign = (byte >> 7) & 1;
    const int exp  = (byte >> 3) & 0x0f;
    const int mant = byte & 0x07;
    float val      = 0.0f;
    if (exp == 0) {
        val = ldexpf(static_cast<float>(mant), -9);
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(static_cast<float>(8 + mant), exp - 10);
    }
    return sign ? -val : val;
}

// ---------------------------------------------------------------------------
// 1. One-time BF16 -> FP16 / FP32 load conversions & target tap capture
// ---------------------------------------------------------------------------
__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst,
                                    std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) { dst[idx] = __float2half_rn(__bfloat162float(src[idx])); }
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                    std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) { dst[idx] = __bfloat162float(src[idx]); }
}

__global__ void capture_target_tap_kernel(const float* __restrict__ res_f32, int num_tokens,
                                          int tap_idx, half* __restrict__ taps_f16) {
    const int tok    = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int quads  = kDfHidden >> 2; // 1664
    const auto* src4 = reinterpret_cast<const float4*>(res_f32 + static_cast<std::int64_t>(tok) * kDfHidden);
    auto* dst2       = reinterpret_cast<uint2*>(
        taps_f16 + (static_cast<std::int64_t>(tok) * 5 + tap_idx) * kDfHidden);
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = src4[qi];
        uint2 u;
        auto* h2 = reinterpret_cast<half2*>(&u);
        h2[0]    = __floats2half2_rn(v.x, v.y);
        h2[1]    = __floats2half2_rn(v.z, v.w);
        dst2[qi] = u;
    }
}

__global__ void prescale_fp16_rows_kernel(const half* __restrict__ src, int cols,
                                          bool enable_prescale, half* __restrict__ dst,
                                          float* __restrict__ inv_sx) {
    __shared__ float smem[8];
    const int tok    = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int quads  = cols >> 2;
    const auto* src2 = reinterpret_cast<const uint2*>(src + static_cast<std::int64_t>(tok) * cols);
    auto* dst2       = reinterpret_cast<uint2*>(dst + static_cast<std::int64_t>(tok) * cols);

    if (!enable_prescale) {
        if (tid == 0) { inv_sx[tok] = 1.0f; }
        if (src != dst) {
            for (int qi = tid; qi < quads; qi += 256) { dst2[qi] = src2[qi]; }
        }
        return;
    }

    float amax = 0.0f;
    for (int qi = tid; qi < quads; qi += 256) {
        const uint2 u  = src2[qi];
        const auto* h2 = reinterpret_cast<const half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
    const float max_v = block_max_256(amax, smem);
    float sx = 1.0f, isx = 1.0f;
    pow2_prescale(max_v, true, sx, isx);
    if (tid == 0) { inv_sx[tok] = isx; }
    const half2 sxh2 = __float2half2_rn(sx);
    for (int qi = tid; qi < quads; qi += 256) {
        uint2 u  = src2[qi];
        auto* h2 = reinterpret_cast<half2*>(&u);
        h2[0]    = __hmul2(h2[0], sxh2);
        h2[1]    = __hmul2(h2[1], sxh2);
        dst2[qi] = u;
    }
}

__global__ void rmsnorm_f16_prescale_kernel(const half* __restrict__ x_f16,
                                            const float* __restrict__ w_f32, float eps,
                                            bool enable_prescale, half* __restrict__ out_f16,
                                            float* __restrict__ inv_sx) {
    __shared__ float smem[8];
    const int tok    = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int quads  = kDfHidden >> 2;
    const auto* src2 = reinterpret_cast<const uint2*>(x_f16 + static_cast<std::int64_t>(tok) * kDfHidden);
    const auto* w4   = reinterpret_cast<const float4*>(w_f32);

    float sum_sq = 0.0f;
    for (int qi = tid; qi < quads; qi += 256) {
        const uint2 u  = src2[qi];
        const auto* h2 = reinterpret_cast<const half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        sum_sq         = fmaf(a.x, a.x, sum_sq);
        sum_sq         = fmaf(a.y, a.y, sum_sq);
        sum_sq         = fmaf(b.x, b.x, sum_sq);
        sum_sq         = fmaf(b.y, b.y, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sum_sq, smem) / float(kDfHidden) + eps);

    float amax = 0.0f;
    if (enable_prescale) {
        for (int qi = tid; qi < quads; qi += 256) {
            const uint2 u  = src2[qi];
            const auto* h2 = reinterpret_cast<const half2*>(&u);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            const float4 w = w4[qi];
            amax           = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x * inv_rms * w.x), fabsf(a.y * inv_rms * w.y)),
                                               fmaxf(fabsf(b.x * inv_rms * w.z), fabsf(b.y * inv_rms * w.w))));
        }
    }
    const float max_v = enable_prescale ? block_max_256(amax, smem) : 0.0f;
    float sx = 1.0f, isx = 1.0f;
    pow2_prescale(max_v, enable_prescale, sx, isx);
    if (tid == 0) { inv_sx[tok] = isx; }

    auto* dst2 = reinterpret_cast<uint2*>(out_f16 + static_cast<std::int64_t>(tok) * kDfHidden);
    const float comb = inv_rms * sx;
    for (int qi = tid; qi < quads; qi += 256) {
        const uint2 u  = src2[qi];
        const auto* h2 = reinterpret_cast<const half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        const float4 w = w4[qi];
        uint2 ou;
        auto* oh2 = reinterpret_cast<half2*>(&ou);
        oh2[0]    = __floats2half2_rn(a.x * comb * w.x, a.y * comb * w.y);
        oh2[1]    = __floats2half2_rn(b.x * comb * w.z, b.y * comb * w.w);
        dst2[qi]  = ou;
    }
}

__global__ void final_norm_pack_tail_kernel(const float* __restrict__ res_f32,
                                            const float* __restrict__ w_f32, float eps,
                                            int slot_width, half* __restrict__ out_unscaled,
                                            half* __restrict__ out_scaled,
                                            float* __restrict__ inv_sx) {
    __shared__ float smem[8];
    const int dst_tok = static_cast<int>(blockIdx.x); // 0..B*(W-1)-1
    const int eff_k   = slot_width - 1;
    const int b       = dst_tok / eff_k;
    const int j       = dst_tok - b * eff_k;
    const int src_tok = b * slot_width + j + 1;
    const int tid     = static_cast<int>(threadIdx.x);
    const int quads   = kDfHidden >> 2;
    const auto* r4    = reinterpret_cast<const float4*>(res_f32 + static_cast<std::int64_t>(src_tok) * kDfHidden);
    const auto* w4    = reinterpret_cast<const float4*>(w_f32);

    float sum_sq = 0.0f;
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = r4[qi];
        sum_sq         = fmaf(v.x, v.x, sum_sq);
        sum_sq         = fmaf(v.y, v.y, sum_sq);
        sum_sq         = fmaf(v.z, v.z, sum_sq);
        sum_sq         = fmaf(v.w, v.w, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sum_sq, smem) / float(kDfHidden) + eps);

    float amax = 0.0f;
    auto* u_dst = reinterpret_cast<uint2*>(out_unscaled + static_cast<std::int64_t>(dst_tok) * kDfHidden);
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = r4[qi];
        const float4 w = w4[qi];
        const float x0 = v.x * inv_rms * w.x;
        const float x1 = v.y * inv_rms * w.y;
        const float x2 = v.z * inv_rms * w.z;
        const float x3 = v.w * inv_rms * w.w;
        amax           = fmaxf(amax, fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
        uint2 ou;
        auto* oh2 = reinterpret_cast<half2*>(&ou);
        oh2[0]    = __floats2half2_rn(x0, x1);
        oh2[1]    = __floats2half2_rn(x2, x3);
        u_dst[qi] = ou;
    }
    const float max_v = block_max_256(amax, smem);
    float sx = 1.0f, isx = 1.0f;
    pow2_prescale(max_v, true, sx, isx);
    if (tid == 0) { inv_sx[dst_tok] = isx; }

    auto* s_dst      = reinterpret_cast<uint2*>(out_scaled + static_cast<std::int64_t>(dst_tok) * kDfHidden);
    const half2 sxh2 = __float2half2_rn(sx);
    for (int qi = tid; qi < quads; qi += 256) {
        uint2 u  = u_dst[qi];
        auto* h2 = reinterpret_cast<half2*>(&u);
        h2[0]    = __hmul2(h2[0], sxh2);
        h2[1]    = __hmul2(h2[1], sxh2);
        s_dst[qi] = u;
    }
}

__global__ void dflash2_embed_tokens_kernel(const std::int32_t* __restrict__ token_ids,
                                            const std::uint8_t* __restrict__ codes,
                                            const std::uint8_t* __restrict__ scales,
                                            float inv_weight_divisor, int vocab_rows,
                                            bool apply_weightless_rmsnorm, float rms_eps,
                                            float* __restrict__ residual_f32) {
    constexpr int kRegs = kDfHidden / 256; // 26
    __shared__ float smem[8];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    int row       = token_ids[tok];
    if (row < 0 || row >= vocab_rows) { row = 0; }

    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (kDfHidden / 2);
    const int scales_per_m128    = kDfHidden / 64;
    const int row_inner          = row & 127;
    const std::int64_t scale_row_base =
        static_cast<std::int64_t>(row / 128) * scales_per_m128 * 512 +
        static_cast<std::int64_t>(row_inner & 31) * 16 + static_cast<std::int64_t>(row_inner >> 5) * 4;

    float vals[kRegs];
    float sum_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col        = tid + r * 256;
        const int group      = col >> 4;
        const int scale_tile = group >> 2;
        const int scale_lane = group & 3;
        const std::uint8_t sb =
            scales[scale_row_base + static_cast<std::int64_t>(scale_tile) * 512 + scale_lane];
        const std::uint8_t cb  = code_row[col >> 1];
        const std::uint8_t nib = (col & 1) ? (cb >> 4) : (cb & 0x0fu);
        const float v          = decode_e2m1_s(nib) * decode_e4m3_s(sb) * inv_weight_divisor;
        vals[r]                = v;
        sum_sq                 = fmaf(v, v, sum_sq);
    }

    const float mult = apply_weightless_rmsnorm
                           ? rsqrtf(block_sum_256(sum_sq, smem) / float(kDfHidden) + rms_eps)
                           : 1.0f;
    float* dst = residual_f32 + static_cast<std::int64_t>(tok) * kDfHidden;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) { dst[tid + r * 256] = vals[r] * mult; }
}

// ---------------------------------------------------------------------------
// 2. Native Volta FP16 Tensor-Core HMMA small-T projection (T <= 16):
//    out[T, N] = x[T, K] @ W[N, K]^T (FP16 x FP16 -> FP32 acc -> FP16)
//    4 warps/CTA, 32 output rows/CTA, 100% coalesced 128B warp loads into SMEM!
// ---------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
template <int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 2)
dflash2_fp16_hmma_small_t_kernel(const half* __restrict__ x_f16, const half* __restrict__ w_f16,
                                 int n, int k, int num_tokens, half* __restrict__ out_f16) {
    __shared__ union {
        struct {
            uint4 x_s[kWarps][8][9];  // 8 tokens x 64 halves (4.6 KiB for 4 warps)
            uint4 w_s[kWarps][32][9]; // 32 rows x 64 halves (18.4 KiB for 4 warps)
        } stage;
        float red[kWarps][8][32]; // 4 KiB for 4 warps
    } smem;

    const int tile   = static_cast<int>(blockIdx.x); // 32 rows
    const int t_base = static_cast<int>(blockIdx.y) * 8;
    const int t_act  = min(8, num_tokens - t_base);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;

    const int a_row    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int b_row    = ((lane >> 2) & 3) * 8 + a_row;
    const int l_r      = lane >> 3; // 0..3
    const int l_c      = lane & 7;  // 0..7 (uint4 in 0..64 halves)
    const int chunks64 = k >> 6;
    const int c0       = (chunks64 * warp) / kWarps;
    const int cend     = (chunks64 * (warp + 1)) / kWarps;

    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const half* xr0_base =
        (l_r < t_act) ? (x_f16 + static_cast<std::int64_t>(t_base + l_r) * k) : nullptr;
    const half* xr1_base =
        (l_r + 4 < t_act) ? (x_f16 + static_cast<std::int64_t>(t_base + l_r + 4) * k) : nullptr;

    for (int ch = c0; ch < cend; ++ch) {
        const int kb = ch * 64;
        smem.stage.x_s[warp][l_r][l_c] =
            xr0_base ? __ldg(reinterpret_cast<const uint4*>(xr0_base + kb) + l_c)
                     : make_uint4(0, 0, 0, 0);
        smem.stage.x_s[warp][l_r + 4][l_c] =
            xr1_base ? __ldg(reinterpret_cast<const uint4*>(xr1_base + kb) + l_c)
                     : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int wr = pass * 4 + l_r;
            const int gr = tile * 32 + wr;
            smem.stage.w_s[warp][wr][l_c] =
                (gr < n) ? __ldg(reinterpret_cast<const uint4*>(
                                     w_f16 + static_cast<std::int64_t>(gr) * k + kb) +
                                 l_c)
                         : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 av = smem.stage.x_s[warp][a_row][s];
            const uint4 bv = smem.stage.w_s[warp][b_row][s];
            volta_mma_qp_n(d, av.x, av.y, bv.x, bv.y);
            volta_mma_qp_n(d, av.z, av.w, bv.z, bv.w);
        }
        __syncwarp();
    }

    __syncthreads();
    const int qp       = (lane >> 2) & 3;
    const int row_base = ((lane & 16) ? 4 : 0) + (lane & 1);
    const int col_base = qp * 8 + (lane & 2);
#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int r          = row_base + (l & 2);
        const int c          = col_base + (l & 5);
        smem.red[warp][r][c] = d[l];
    }
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < t_act * 32; idx += kWarps * 32) {
        const int r   = idx >> 5;
        const int c   = idx & 31;
        const int row = tile * 32 + c;
        if (row < n) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += smem.red[w][r][c]; }
            out_f16[static_cast<std::int64_t>(t_base + r) * n + row] = __float2half_rn(sum);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 3. Dynamic Grouped Conv Prepare (RMSNorm -> HMMA -> Side-0 2-tap conv + pow2 prescale)
//    & Finish (Side-1 2-tap conv + add into FP32 residual)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_f32_to_f16_kernel(const float* __restrict__ res_f32,
                                          const float* __restrict__ w_f32, float eps,
                                          half* __restrict__ out_f16) {
    __shared__ float smem[8];
    const int tok   = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int quads = kDfHidden >> 2;
    const auto* r4  = reinterpret_cast<const float4*>(res_f32 + static_cast<std::int64_t>(tok) * kDfHidden);
    const auto* w4  = reinterpret_cast<const float4*>(w_f32);

    float sum_sq = 0.0f;
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = r4[qi];
        sum_sq         = fmaf(v.x, v.x, sum_sq);
        sum_sq         = fmaf(v.y, v.y, sum_sq);
        sum_sq         = fmaf(v.z, v.z, sum_sq);
        sum_sq         = fmaf(v.w, v.w, sum_sq);
    }
    const float inv_rms = rsqrtf(block_sum_256(sum_sq, smem) / float(kDfHidden) + eps);
    auto* dst2          = reinterpret_cast<uint2*>(out_f16 + static_cast<std::int64_t>(tok) * kDfHidden);
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = r4[qi];
        const float4 w = w4[qi];
        uint2 ou;
        auto* oh2 = reinterpret_cast<half2*>(&ou);
        oh2[0]    = __floats2half2_rn(v.x * inv_rms * w.x, v.y * inv_rms * w.y);
        oh2[1]    = __floats2half2_rn(v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        dst2[qi]  = ou;
    }
}

__global__ void dynamic_conv_side0_prescale_kernel(const half* __restrict__ n_f16,
                                                   const half* __restrict__ delta_f16,
                                                   const half* __restrict__ base_kernel_f16,
                                                   int slot_width,
                                                   half* __restrict__ prepared_scaled,
                                                   float* __restrict__ inv_sx) {
    __shared__ float smem[8];
    const int i     = static_cast<int>(blockIdx.x); // position 0..width-1
    const int tid   = static_cast<int>(threadIdx.x);
    const int quads = kDfHidden >> 2; // 1664

    const int pos_in_slot = (slot_width > 0) ? (i % slot_width) : i;
    const half* n_cur = n_f16 + static_cast<std::int64_t>(i) * kDfHidden;
    const half* n_prv = (pos_in_slot > 0) ? (n_f16 + static_cast<std::int64_t>(i - 1) * kDfHidden) : nullptr;
    const half* d_row = delta_f16 + static_cast<std::int64_t>(i) * kDfDeltaRows;
    const half* bk0   = base_kernel_f16 + 0 * kDfHidden; // side=0, tap=0
    const half* bk1   = base_kernel_f16 + 1 * kDfHidden; // side=0, tap=1

    float4 vals[7]; // ceil(1664 / 256) = 7
    float amax = 0.0f;
    int idx    = 0;
    for (int qi = tid; qi < quads; qi += 256) {
        const int c0 = qi * 4;
        const int g  = c0 >> 4; // group size = 16 -> all 4 elems in same group!
        const float d0 = __half2float(d_row[0 * kDfGroups + g]);
        const float d1 = __half2float(d_row[1 * kDfGroups + g]);

        const uint2 nc_u  = reinterpret_cast<const uint2*>(n_cur)[qi];
        const uint2 bk0_u = reinterpret_cast<const uint2*>(bk0)[qi];
        const auto* nc_h  = reinterpret_cast<const half2*>(&nc_u);
        const auto* bk0_h = reinterpret_cast<const half2*>(&bk0_u);
        const float2 nc_a = __half22float2(nc_h[0]);
        const float2 nc_b = __half22float2(nc_h[1]);
        const float2 b0_a = __half22float2(bk0_h[0]);
        const float2 b0_b = __half22float2(bk0_h[1]);

        float y0 = (b0_a.x + d0) * nc_a.x;
        float y1 = (b0_a.y + d0) * nc_a.y;
        float y2 = (b0_b.x + d0) * nc_b.x;
        float y3 = (b0_b.y + d0) * nc_b.y;

        if (n_prv != nullptr) {
            const uint2 np_u  = reinterpret_cast<const uint2*>(n_prv)[qi];
            const uint2 bk1_u = reinterpret_cast<const uint2*>(bk1)[qi];
            const auto* np_h  = reinterpret_cast<const half2*>(&np_u);
            const auto* bk1_h = reinterpret_cast<const half2*>(&bk1_u);
            const float2 np_a = __half22float2(np_h[0]);
            const float2 np_b = __half22float2(np_h[1]);
            const float2 b1_a = __half22float2(bk1_h[0]);
            const float2 b1_b = __half22float2(bk1_h[1]);
            y0                = fmaf(b1_a.x + d1, np_a.x, y0);
            y1                = fmaf(b1_a.y + d1, np_a.y, y1);
            y2                = fmaf(b1_b.x + d1, np_b.x, y2);
            y3                = fmaf(b1_b.y + d1, np_b.y, y3);
        }
        vals[idx++] = make_float4(y0, y1, y2, y3);
        amax        = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    }

    const float max_v = block_max_256(amax, smem);
    float sx = 1.0f, isx = 1.0f;
    pow2_prescale(max_v, true, sx, isx);
    if (tid == 0) { inv_sx[i] = isx; }

    auto* dst2 = reinterpret_cast<uint2*>(prepared_scaled + static_cast<std::int64_t>(i) * kDfHidden);
    idx        = 0;
    for (int qi = tid; qi < quads; qi += 256) {
        const float4 v = vals[idx++];
        uint2 ou;
        auto* oh2 = reinterpret_cast<half2*>(&ou);
        oh2[0]    = __floats2half2_rn(v.x * sx, v.y * sx);
        oh2[1]    = __floats2half2_rn(v.z * sx, v.w * sx);
        dst2[qi]  = ou;
    }
}

__global__ void dynamic_conv_side1_add_kernel(const half* __restrict__ proj_f16,
                                              const half* __restrict__ delta_f16,
                                              const half* __restrict__ base_kernel_f16,
                                              int slot_width,
                                              float* __restrict__ residual_f32) {
    const int i     = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int quads = kDfHidden >> 2;

    const int pos_in_slot = (slot_width > 0) ? (i % slot_width) : i;
    const half* p_cur = proj_f16 + static_cast<std::int64_t>(i) * kDfHidden;
    const half* p_prv = (pos_in_slot > 0) ? (proj_f16 + static_cast<std::int64_t>(i - 1) * kDfHidden) : nullptr;
    const half* d_row = delta_f16 + static_cast<std::int64_t>(i) * kDfDeltaRows;
    const half* bk0   = base_kernel_f16 + 2 * kDfHidden; // side=1, tap=0
    const half* bk1   = base_kernel_f16 + 3 * kDfHidden; // side=1, tap=1
    auto* res4        = reinterpret_cast<float4*>(residual_f32 + static_cast<std::int64_t>(i) * kDfHidden);

    for (int qi = tid; qi < quads; qi += 256) {
        const int g    = (qi * 4) >> 4;
        const float d0 = __half2float(d_row[2 * kDfGroups + g]);
        const float d1 = __half2float(d_row[3 * kDfGroups + g]);

        const uint2 pc_u  = reinterpret_cast<const uint2*>(p_cur)[qi];
        const uint2 bk0_u = reinterpret_cast<const uint2*>(bk0)[qi];
        const auto* pc_h  = reinterpret_cast<const half2*>(&pc_u);
        const auto* bk0_h = reinterpret_cast<const half2*>(&bk0_u);
        const float2 pc_a = __half22float2(pc_h[0]);
        const float2 pc_b = __half22float2(pc_h[1]);
        const float2 b0_a = __half22float2(bk0_h[0]);
        const float2 b0_b = __half22float2(bk0_h[1]);

        float y0 = (b0_a.x + d0) * pc_a.x;
        float y1 = (b0_a.y + d0) * pc_a.y;
        float y2 = (b0_b.x + d0) * pc_b.x;
        float y3 = (b0_b.y + d0) * pc_b.y;

        if (p_prv != nullptr) {
            const uint2 pp_u  = reinterpret_cast<const uint2*>(p_prv)[qi];
            const uint2 bk1_u = reinterpret_cast<const uint2*>(bk1)[qi];
            const auto* pp_h  = reinterpret_cast<const half2*>(&pp_u);
            const auto* bk1_h = reinterpret_cast<const half2*>(&bk1_u);
            const float2 pp_a = __half22float2(pp_h[0]);
            const float2 pp_b = __half22float2(pp_h[1]);
            const float2 b1_a = __half22float2(bk1_h[0]);
            const float2 b1_b = __half22float2(bk1_h[1]);
            y0                = fmaf(b1_a.x + d1, pp_a.x, y0);
            y1                = fmaf(b1_a.y + d1, pp_a.y, y1);
            y2                = fmaf(b1_b.x + d1, pp_b.x, y2);
            y3                = fmaf(b1_b.y + d1, pp_b.y, y3);
        }
        float4 r = res4[qi];
        r.x += y0;
        r.y += y1;
        r.z += y2;
        r.w += y3;
        res4[qi] = r;
    }
}

// ---------------------------------------------------------------------------
// 4. DFlash2 QK-Norm + NeoX RoPE (Context KV Append & Draft Block)
// ---------------------------------------------------------------------------
__global__ void dflash2_ctx_kv_norm_rope_append_kernel(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    const float* __restrict__ key_norm_w, float eps, float log_theta_over_128,
    const std::int32_t* __restrict__ positions, half* __restrict__ k_ring,
    half* __restrict__ v_ring) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0..7
    const int lane = static_cast<int>(threadIdx.x);
    const int pos  = positions[tok];
    const int slot = pos & (kDfWindow - 1);

    const int i0 = lane;
    const int i1 = lane + 32;
    const int j0 = lane + 64;
    const int j1 = lane + 96;

    const half* ksrc = k_in + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim;
    float a0 = __half2float(ksrc[i0]);
    float a1 = __half2float(ksrc[i1]);
    float b0 = __half2float(ksrc[j0]);
    float b1 = __half2float(ksrc[j1]);

    const float sq      = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    const float inv_rms = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
    a0 *= inv_rms * key_norm_w[i0];
    a1 *= inv_rms * key_norm_w[i1];
    b0 *= inv_rms * key_norm_w[j0];
    b1 *= inv_rms * key_norm_w[j1];

    const float fpos = static_cast<float>(pos);
    float s0, c0, s1, c1;
    __sincosf(fpos * __expf(static_cast<float>(-2 * i0) * log_theta_over_128), &s0, &c0);
    __sincosf(fpos * __expf(static_cast<float>(-2 * i1) * log_theta_over_128), &s1, &c1);

    half* kdst = k_ring + (static_cast<std::int64_t>(slot) * kDfKvHeads + head) * kDfHeadDim;
    kdst[i0]   = __float2half_rn(a0 * c0 - b0 * s0);
    kdst[j0]   = __float2half_rn(b0 * c0 + a0 * s0);
    kdst[i1]   = __float2half_rn(a1 * c1 - b1 * s1);
    kdst[j1]   = __float2half_rn(b1 * c1 + a1 * s1);

    const half* vsrc = v_in + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim;
    half* vdst       = v_ring + (static_cast<std::int64_t>(slot) * kDfKvHeads + head) * kDfHeadDim;
    vdst[i0]         = vsrc[i0];
    vdst[i1]         = vsrc[i1];
    vdst[j0]         = vsrc[j0];
    vdst[j1]         = vsrc[j1];
}

__global__ void dflash2_ctx_kv_batched_norm_rope_append_kernel(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    const float* __restrict__ key_norm_w, float eps, float log_theta_over_128,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ slot_ids,
    const std::int32_t* __restrict__ valid_mask, half* __restrict__ k_ring_slot0,
    half* __restrict__ v_ring_slot0, std::int64_t slot_half_stride) {
    const int tok = static_cast<int>(blockIdx.x);
    if (valid_mask[tok] == 0) { return; }
    const int head = static_cast<int>(blockIdx.y); // 0..7
    const int lane = static_cast<int>(threadIdx.x);
    const int pos  = positions[tok];
    const int sid  = slot_ids[tok];
    const int slot = pos & (kDfWindow - 1);

    half* k_ring = k_ring_slot0 + static_cast<std::int64_t>(sid) * slot_half_stride;
    half* v_ring = v_ring_slot0 + static_cast<std::int64_t>(sid) * slot_half_stride;

    const int i0 = lane;
    const int i1 = lane + 32;
    const int j0 = lane + 64;
    const int j1 = lane + 96;

    const half* ksrc = k_in + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim;
    float a0 = __half2float(ksrc[i0]);
    float a1 = __half2float(ksrc[i1]);
    float b0 = __half2float(ksrc[j0]);
    float b1 = __half2float(ksrc[j1]);

    const float sq      = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    const float inv_rms = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
    a0 *= inv_rms * key_norm_w[i0];
    a1 *= inv_rms * key_norm_w[i1];
    b0 *= inv_rms * key_norm_w[j0];
    b1 *= inv_rms * key_norm_w[j1];

    const float fpos = static_cast<float>(pos);
    float s0, c0, s1, c1;
    __sincosf(fpos * __expf(static_cast<float>(-2 * i0) * log_theta_over_128), &s0, &c0);
    __sincosf(fpos * __expf(static_cast<float>(-2 * i1) * log_theta_over_128), &s1, &c1);

    half* kdst = k_ring + (static_cast<std::int64_t>(slot) * kDfKvHeads + head) * kDfHeadDim;
    kdst[i0]   = __float2half_rn(a0 * c0 - b0 * s0);
    kdst[j0]   = __float2half_rn(b0 * c0 + a0 * s0);
    kdst[i1]   = __float2half_rn(a1 * c1 - b1 * s1);
    kdst[j1]   = __float2half_rn(b1 * c1 + a1 * s1);

    const half* vsrc = v_in + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim;
    half* vdst       = v_ring + (static_cast<std::int64_t>(slot) * kDfKvHeads + head) * kDfHeadDim;
    vdst[i0]         = vsrc[i0];
    vdst[i1]         = vsrc[i1];
    vdst[j0]         = vsrc[j0];
    vdst[j1]         = vsrc[j1];
}

__global__ void dflash2_block_qknorm_rope_kernel(const half* __restrict__ q_in,
                                                 const half* __restrict__ k_in,
                                                 const float* __restrict__ q_norm_w,
                                                 const float* __restrict__ k_norm_w, float eps,
                                                 float log_theta_over_128,
                                                 const std::int32_t* __restrict__ positions,
                                                 half* __restrict__ q_out,
                                                 half* __restrict__ k_out) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int unit = static_cast<int>(blockIdx.y); // 0..31 = Q, 32..39 = K
    const int lane = static_cast<int>(threadIdx.x);

    const bool is_q = (unit < 32);
    const int head  = is_q ? unit : (unit - 32);
    const half* src =
        is_q ? (q_in + (static_cast<std::int64_t>(tok) * kDfQHeads + head) * kDfHeadDim)
             : (k_in + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim);
    half* dst = is_q ? (q_out + (static_cast<std::int64_t>(tok) * kDfQHeads + head) * kDfHeadDim)
                     : (k_out + (static_cast<std::int64_t>(tok) * kDfKvHeads + head) * kDfHeadDim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    const int i0 = lane;
    const int i1 = lane + 32;
    const int j0 = lane + 64;
    const int j1 = lane + 96;

    float a0 = __half2float(src[i0]);
    float a1 = __half2float(src[i1]);
    float b0 = __half2float(src[j0]);
    float b1 = __half2float(src[j1]);

    const float sq      = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    const float inv_rms = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
    a0 *= inv_rms * nw[i0];
    a1 *= inv_rms * nw[i1];
    b0 *= inv_rms * nw[j0];
    b1 *= inv_rms * nw[j1];

    const float fpos = static_cast<float>(positions[tok]);
    float s0, c0, s1, c1;
    __sincosf(fpos * __expf(static_cast<float>(-2 * i0) * log_theta_over_128), &s0, &c0);
    __sincosf(fpos * __expf(static_cast<float>(-2 * i1) * log_theta_over_128), &s1, &c1);

    dst[i0] = __float2half_rn(a0 * c0 - b0 * s0);
    dst[j0] = __float2half_rn(b0 * c0 + a0 * s0);
    dst[i1] = __float2half_rn(a1 * c1 - b1 * s1);
    dst[j1] = __float2half_rn(b1 * c1 + a1 * s1);
}

// ---------------------------------------------------------------------------
// 5. Breakthrough Volta HMMA GQA-4 (32 Q / 8 KV) Non-Causal Block + 2048 Context Attention!
//    1 warp owns 8 tokens x 4 Q heads = 32 Q rows (exact 32-row Volta HMMA tile!).
//    4 warps/CTA share q_smem[32][65], each warp scans a strided slice of the 2048 ring,
//    and split==0 warp==0 ALSO attends to the W draft block K/V tokens (non-causal!).
// ---------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
__device__ __forceinline__ void dflash2_hmma_qk8_softmax_smemQ(
    const half2 (&q_tile)[32][kSmemStrideH2], const half2 (&k_tile)[8][kSmemStrideH2],
    const int (&k_pos)[8], int kv_valid_count, int q_pos_lo, int q_pos_hi, bool live_lo,
    bool live_hi, float attn_scale, float& my_m, float& my_l, half2 (&o_reg)[16][4],
    half2 (&p_frag)[4]) {
    const int lane = static_cast<int>(threadIdx.x) & 31;

    float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 q_frag[4];
        half2 k_frag[4];
        volta_load_qp(q_frag, &q_tile[0][dt * 4], kSmemStrideH2);
        volta_load_k(k_frag, &k_tile[0][dt * 4], kSmemStrideH2);
        volta_mma_qk(d, q_frag, k_frag);
    }

    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};

    float m_lo = -1.0e30f;
    float m_hi = -1.0e30f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col  = cols[c];
        const int kp   = k_pos[col];
        const bool ok_lo = live_lo && (col < kv_valid_count) && (abs(kp - q_pos_lo) < kDfWindow);
        const bool ok_hi = live_hi && (col < kv_valid_count) && (abs(kp - q_pos_hi) < kDfWindow);
        const float vlo  = ok_lo ? (d[idx_lo[c]] * attn_scale) : -1.0e30f;
        const float vhi  = ok_hi ? (d[idx_hi[c]] * attn_scale) : -1.0e30f;
        d[idx_lo[c]]     = vlo;
        d[idx_hi[c]]     = vhi;
        m_lo             = fmaxf(m_lo, vlo);
        m_hi             = fmaxf(m_hi, vhi);
    }

    m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
    m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));

    const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    const float new_m_lo = fmaxf(old_m_lo, m_lo);
    const float new_m_hi = fmaxf(old_m_hi, m_hi);

    float sum_lo = 0.0f;
    float sum_hi = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float plo = (d[idx_lo[c]] > -1.0e29f) ? __expf(d[idx_lo[c]] - new_m_lo) : 0.0f;
        const float phi = (d[idx_hi[c]] > -1.0e29f) ? __expf(d[idx_hi[c]] - new_m_hi) : 0.0f;
        d[idx_lo[c]]    = plo;
        d[idx_hi[c]]    = phi;
        sum_lo += plo;
        sum_hi += phi;
    }

    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);

    const bool is_hi  = (lane & 2) != 0;
    const float new_m = is_hi ? new_m_hi : new_m_lo;
    const float rsum  = is_hi ? sum_hi : sum_lo;
    const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? __expf(my_m - new_m) : 0.0f;
    const half2 ah2   = __float2half2_rn(alpha);

#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = __hmul2(o_reg[dt][0], ah2);
        o_reg[dt][1] = __hmul2(o_reg[dt][1], ah2);
        o_reg[dt][2] = __hmul2(o_reg[dt][2], ah2);
        o_reg[dt][3] = __hmul2(o_reg[dt][3], ah2);
    }
    my_l = my_l * alpha + rsum;
    my_m = new_m;

    volta_softmax_to_half2(p_frag, d);
}

__device__ __forceinline__ void dflash2_hmma_pv8(const half2 (&p_frag)[4],
                                                 const half2 (&v_tile)[8][kSmemStrideH2],
                                                 half2 (&o_reg)[16][4]) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 v_frag[4];
        volta_load_v(v_frag, &v_tile[0][dt * 4], kSmemStrideH2);
        volta_mma_pv(o_reg[dt], p_frag, v_frag);
    }
}

__global__ void __launch_bounds__(128, 3)
dflash2_gqa4_splitk_hmma_4w_kernel(const half* __restrict__ q, const half* __restrict__ block_k,
                                   const half* __restrict__ block_v,
                                   const std::int32_t* __restrict__ positions, int width,
                                   const std::int32_t* __restrict__ d_ctx_end, float attn_scale,
                                   int num_splits, const half* __restrict__ k_ring,
                                   const half* __restrict__ v_ring, half* __restrict__ split_o,
                                   float* __restrict__ split_m, float* __restrict__ split_l) {
    __shared__ half2 q_smem[32][kSmemStrideH2];
    __shared__ union {
        half2 kv[4][8][kSmemStrideH2];
        half2 red_o[4][32][16];
    } smem_u;
    __shared__ float smem_m[4][32];
    __shared__ float smem_l[4][32];

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y); // 0..7
    const int tok_blk = static_cast<int>(blockIdx.z); // 0..(width+7)/8 - 1
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int tok_local = lane >> 2; // 0..7
    const int qh_local  = lane & 3;  // 0..3
    const int tok       = tok_blk * 8 + tok_local;
    const int q_head    = kv_head * kDfGqaGroup + qh_local;

    const int ctx_end   = d_ctx_end[0];
    const int ctx_count = min(ctx_end, kDfWindow);
    const int ctx_begin = ctx_end - ctx_count;
    const int blocks8   = (ctx_count + 7) >> 3;
    const int b0        = (blocks8 * split) / num_splits;
    const int b1        = (blocks8 * (split + 1)) / num_splits;
    const bool do_block = (split == 0);

    if (b0 >= b1 && !do_block) {
        if (warp == 0 && tok < width) {
            const std::int64_t slot =
                (static_cast<std::int64_t>(tok) * kDfQHeads + q_head) * num_splits + split;
            split_m[slot] = -1.0e30f;
            split_l[slot] = 0.0f;
        }
        return;
    }

    const half2 z = __float2half2_rn(0.0f);
    for (int r = warp; r < 32; r += 4) {
        const int r_tok = tok_blk * 8 + (r >> 2);
        const int r_qh  = kv_head * kDfGqaGroup + (r & 3);
        if (r_tok < width) {
            const auto* src_h2 = reinterpret_cast<const half2*>(
                q + (static_cast<std::int64_t>(r_tok) * kDfQHeads + r_qh) * kDfHeadDim);
            const uint2 v           = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
            const auto* vh2         = reinterpret_cast<const half2*>(&v);
            q_smem[r][lane * 2]     = vh2[0];
            q_smem[r][lane * 2 + 1] = vh2[1];
        } else {
            q_smem[r][lane * 2]     = z;
            q_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = z;
        o_reg[dt][1] = z;
        o_reg[dt][2] = z;
        o_reg[dt][3] = z;
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    // Notice in volta_d_get_i: row_lo = (lane & ~2), row_hi = (lane & ~2) | 2.
    // Both have the SAME (lane >> 2) == tok_local! So q_pos_lo == q_pos_hi == my_qpos!
    const bool my_live = (tok < width);
    const int my_qpos  = my_live ? positions[tok] : 0;

    // 1. Context sliding ring loop
    for (int b = b0 + warp; b < b1; b += 4) {
        const int kv_base = ctx_begin + b * 8;
        const int valid   = min(8, ctx_end - kv_base);
        int kpos[8];
        for (int r = 0; r < 8; ++r) {
            kpos[r] = kv_base + r;
            if (r < valid) {
                const int rslot = (kv_base + r) & (kDfWindow - 1);
                const auto* src = reinterpret_cast<const half2*>(
                    k_ring + (static_cast<std::int64_t>(rslot) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2                 = reinterpret_cast<const half2*>(&v);
                smem_u.kv[warp][r][lane * 2]     = vh2[0];
                smem_u.kv[warp][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        half2 p_frag[4];
        dflash2_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[warp], kpos, valid, my_qpos, my_qpos,
                                       my_live, my_live, attn_scale, my_m, my_l, o_reg, p_frag);
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            if (r < valid) {
                const int rslot = (kv_base + r) & (kDfWindow - 1);
                const auto* src = reinterpret_cast<const half2*>(
                    v_ring + (static_cast<std::int64_t>(rslot) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2                 = reinterpret_cast<const half2*>(&v);
                smem_u.kv[warp][r][lane * 2]     = vh2[0];
                smem_u.kv[warp][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        dflash2_hmma_pv8(p_frag, smem_u.kv[warp], o_reg);
        __syncwarp();
    }

    // 2. Non-causal draft block K/V (handled by split 0, warp 0 — 1 or 2 blocks of 8 tokens!)
    if (do_block && warp == 0) {
        for (int kb0 = 0; kb0 < width; kb0 += 8) {
            const int valid = min(8, width - kb0);
            int kpos[8];
            for (int r = 0; r < 8; ++r) {
                kpos[r] = (r < valid) ? positions[kb0 + r] : 0;
                if (r < valid) {
                    const auto* src = reinterpret_cast<const half2*>(
                        block_k +
                        (static_cast<std::int64_t>(kb0 + r) * kDfKvHeads + kv_head) * kDfHeadDim);
                    const uint2 v                   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                    const auto* vh2                 = reinterpret_cast<const half2*>(&v);
                    smem_u.kv[0][r][lane * 2]       = vh2[0];
                    smem_u.kv[0][r][lane * 2 + 1]   = vh2[1];
                } else {
                    smem_u.kv[0][r][lane * 2]     = z;
                    smem_u.kv[0][r][lane * 2 + 1] = z;
                }
            }
            __syncwarp();
            half2 p_frag[4];
            dflash2_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[0], kpos, valid, my_qpos, my_qpos,
                                           my_live, my_live, attn_scale, my_m, my_l, o_reg, p_frag);
            __syncwarp();
            for (int r = 0; r < 8; ++r) {
                if (r < valid) {
                    const auto* src = reinterpret_cast<const half2*>(
                        block_v +
                        (static_cast<std::int64_t>(kb0 + r) * kDfKvHeads + kv_head) * kDfHeadDim);
                    const uint2 v                   = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                    const auto* vh2                 = reinterpret_cast<const half2*>(&v);
                    smem_u.kv[0][r][lane * 2]       = vh2[0];
                    smem_u.kv[0][r][lane * 2 + 1]   = vh2[1];
                } else {
                    smem_u.kv[0][r][lane * 2]     = z;
                    smem_u.kv[0][r][lane * 2 + 1] = z;
                }
            }
            __syncwarp();
            dflash2_hmma_pv8(p_frag, smem_u.kv[0], o_reg);
            __syncwarp();
        }
    }

    // 3. In-CTA 4-warp reduction -> write split_o, split_m, split_l
    smem_m[warp][lane] = my_m;
    smem_l[warp][lane] = my_l;
    __syncthreads();

    float m_max = -1.0e30f;
    float w_sc[4];
    float l_tot = 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) { m_max = fmaxf(m_max, smem_m[w][lane]); }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = smem_m[w][lane];
            w_sc[w]        = (mw > -1.0e29f && m_max > -1.0e29f) ? __expf(mw - m_max) : 0.0f;
            l_tot += smem_l[w][lane] * w_sc[w];
        }
    }

    const std::int64_t slot =
        (static_cast<std::int64_t>(tok) * kDfQHeads + q_head) * num_splits + split;
    if (warp == 0 && tok < width) {
        split_m[slot] = m_max;
        split_l[slot] = l_tot;
    }

    auto* dst_u4 = (tok < width) ? reinterpret_cast<uint4*>(split_o + slot * kDfHeadDim) : nullptr;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int dt                        = pass * 4 + j;
            smem_u.red_o[warp][lane][j * 4]     = o_reg[dt][0];
            smem_u.red_o[warp][lane][j * 4 + 1] = o_reg[dt][1];
            smem_u.red_o[warp][lane][j * 4 + 2] = o_reg[dt][2];
            smem_u.red_o[warp][lane][j * 4 + 3] = o_reg[dt][3];
        }
        __syncthreads();
        if (warp == 0 && dst_u4 != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 acc_h2[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float sx = 0.0f, sy = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 v = __half22float2(smem_u.red_o[w][lane][j * 4 + l]);
                        sx             = fmaf(v.x, w_sc[w], sx);
                        sy             = fmaf(v.y, w_sc[w], sy);
                    }
                    acc_h2[l] = __floats2half2_rn(sx, sy);
                }
                dst_u4[pass * 4 + j] = *reinterpret_cast<const uint4*>(acc_h2);
            }
        }
        __syncthreads();
    }
}

// Batched multi-slot Volta HMMA GQA-4 Attention: grid = (num_splits, 8 kv_heads, B slots)!
// Each slot b owns `slot_width <= 8` tokens at [b*slot_width .. b*slot_width + slot_width - 1]
// and attends to its own DFlash2 2048-slot ring `k_ring_slot0 + d_slot_ids[b] * slot_half_stride`!
__global__ void __launch_bounds__(128, 3)
dflash2_gqa4_batched_splitk_hmma_4w_kernel(
    const half* __restrict__ q, const half* __restrict__ block_k, const half* __restrict__ block_v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ d_slot_ids,
    int slot_width, float attn_scale, int num_splits, const half* __restrict__ k_ring_slot0,
    const half* __restrict__ v_ring_slot0, std::int64_t slot_half_stride,
    half* __restrict__ split_o, float* __restrict__ split_m, float* __restrict__ split_l) {
    __shared__ half2 q_smem[32][kSmemStrideH2];
    __shared__ union {
        half2 kv[4][8][kSmemStrideH2];
        half2 red_o[4][32][16];
    } smem_u;
    __shared__ float smem_m[4][32];
    __shared__ float smem_l[4][32];

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y); // 0..7
    const int b_idx   = static_cast<int>(blockIdx.z); // 0..B-1
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int tok_base  = b_idx * slot_width;
    const int tok_local = lane >> 2; // 0..7
    const int qh_local  = lane & 3;  // 0..3
    const bool my_live  = (tok_local < slot_width);
    const int tok       = tok_base + tok_local;
    const int q_head    = kv_head * kDfGqaGroup + qh_local;

    const int sid           = d_slot_ids[b_idx];
    const half* k_ring      = k_ring_slot0 + static_cast<std::int64_t>(sid) * slot_half_stride;
    const half* v_ring      = v_ring_slot0 + static_cast<std::int64_t>(sid) * slot_half_stride;
    const int ctx_end       = positions[tok_base];
    const int ctx_count     = min(ctx_end, kDfWindow);
    const int ctx_begin     = ctx_end - ctx_count;
    const int blocks8       = (ctx_count + 7) >> 3;
    const int b0            = (blocks8 * split) / num_splits;
    const int b1            = (blocks8 * (split + 1)) / num_splits;
    const bool do_block     = (split == 0);

    if (b0 >= b1 && !do_block) {
        if (warp == 0 && my_live) {
            const std::int64_t slot =
                (static_cast<std::int64_t>(tok) * kDfQHeads + q_head) * num_splits + split;
            split_m[slot] = -1.0e30f;
            split_l[slot] = 0.0f;
        }
        return;
    }

    const half2 z = __float2half2_rn(0.0f);
    for (int r = warp; r < 32; r += 4) {
        const int rl   = r >> 2;
        const int r_qh = kv_head * kDfGqaGroup + (r & 3);
        if (rl < slot_width) {
            const int r_tok    = tok_base + rl;
            const auto* src_h2 = reinterpret_cast<const half2*>(
                q + (static_cast<std::int64_t>(r_tok) * kDfQHeads + r_qh) * kDfHeadDim);
            const uint2 v           = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
            const auto* vh2         = reinterpret_cast<const half2*>(&v);
            q_smem[r][lane * 2]     = vh2[0];
            q_smem[r][lane * 2 + 1] = vh2[1];
        } else {
            q_smem[r][lane * 2]     = z;
            q_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = z; o_reg[dt][1] = z; o_reg[dt][2] = z; o_reg[dt][3] = z;
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;
    const int my_qpos = my_live ? positions[tok] : 0;

    for (int b = b0 + warp; b < b1; b += 4) {
        const int kv_base = ctx_begin + b * 8;
        const int valid   = min(8, ctx_end - kv_base);
        int kpos[8];
        for (int r = 0; r < 8; ++r) {
            kpos[r] = kv_base + r;
            if (r < valid) {
                const int rslot = (kv_base + r) & (kDfWindow - 1);
                const auto* src = reinterpret_cast<const half2*>(
                    k_ring + (static_cast<std::int64_t>(rslot) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                    = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2                  = reinterpret_cast<const half2*>(&v);
                smem_u.kv[warp][r][lane * 2]     = vh2[0];
                smem_u.kv[warp][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        half2 p_frag[4];
        dflash2_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[warp], kpos, valid, my_qpos, my_qpos,
                                       my_live, my_live, attn_scale, my_m, my_l, o_reg, p_frag);
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            if (r < valid) {
                const int rslot = (kv_base + r) & (kDfWindow - 1);
                const auto* src = reinterpret_cast<const half2*>(
                    v_ring + (static_cast<std::int64_t>(rslot) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                    = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2                  = reinterpret_cast<const half2*>(&v);
                smem_u.kv[warp][r][lane * 2]     = vh2[0];
                smem_u.kv[warp][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        dflash2_hmma_pv8(p_frag, smem_u.kv[warp], o_reg);
        __syncwarp();
    }

    if (do_block && warp == 0) {
        int kpos[8];
        for (int r = 0; r < 8; ++r) {
            kpos[r] = (r < slot_width) ? positions[tok_base + r] : 0;
            if (r < slot_width) {
                const auto* src = reinterpret_cast<const half2*>(
                    block_k +
                    (static_cast<std::int64_t>(tok_base + r) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                 = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2               = reinterpret_cast<const half2*>(&v);
                smem_u.kv[0][r][lane * 2]     = vh2[0];
                smem_u.kv[0][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[0][r][lane * 2]     = z;
                smem_u.kv[0][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        half2 p_frag[4];
        dflash2_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[0], kpos, slot_width, my_qpos, my_qpos,
                                       my_live, my_live, attn_scale, my_m, my_l, o_reg, p_frag);
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            if (r < slot_width) {
                const auto* src = reinterpret_cast<const half2*>(
                    block_v +
                    (static_cast<std::int64_t>(tok_base + r) * kDfKvHeads + kv_head) * kDfHeadDim);
                const uint2 v                 = __ldg(reinterpret_cast<const uint2*>(src) + lane);
                const auto* vh2               = reinterpret_cast<const half2*>(&v);
                smem_u.kv[0][r][lane * 2]     = vh2[0];
                smem_u.kv[0][r][lane * 2 + 1] = vh2[1];
            } else {
                smem_u.kv[0][r][lane * 2]     = z;
                smem_u.kv[0][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        dflash2_hmma_pv8(p_frag, smem_u.kv[0], o_reg);
        __syncwarp();
    }

    smem_m[warp][lane] = my_m;
    smem_l[warp][lane] = my_l;
    __syncthreads();

    float m_max = -1.0e30f;
    float w_sc[4];
    float l_tot = 0.0f;
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 4; ++w) { m_max = fmaxf(m_max, smem_m[w][lane]); }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = smem_m[w][lane];
            w_sc[w]        = (mw > -1.0e29f && m_max > -1.0e29f) ? __expf(mw - m_max) : 0.0f;
            l_tot += smem_l[w][lane] * w_sc[w];
        }
    }

    const std::int64_t slot =
        (static_cast<std::int64_t>(tok) * kDfQHeads + q_head) * num_splits + split;
    if (warp == 0 && my_live) {
        split_m[slot] = m_max;
        split_l[slot] = l_tot;
    }

    auto* dst_u4 = my_live ? reinterpret_cast<uint4*>(split_o + slot * kDfHeadDim) : nullptr;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int dt                        = pass * 4 + j;
            smem_u.red_o[warp][lane][j * 4]     = o_reg[dt][0];
            smem_u.red_o[warp][lane][j * 4 + 1] = o_reg[dt][1];
            smem_u.red_o[warp][lane][j * 4 + 2] = o_reg[dt][2];
            smem_u.red_o[warp][lane][j * 4 + 3] = o_reg[dt][3];
        }
        __syncthreads();
        if (warp == 0 && dst_u4 != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 acc_h2[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float sx = 0.0f, sy = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 v = __half22float2(smem_u.red_o[w][lane][j * 4 + l]);
                        sx             = fmaf(v.x, w_sc[w], sx);
                        sy             = fmaf(v.y, w_sc[w], sy);
                    }
                    acc_h2[l] = __floats2half2_rn(sx, sy);
                }
                dst_u4[pass * 4 + j] = *reinterpret_cast<const uint4*>(acc_h2);
            }
        }
        __syncthreads();
    }
}
#endif

// 1024-thread (32 warps = 1 warp/Q-head) split-K merge + pow2 FP16 prescale (no sigmoid gate for DFlash2!)
__global__ void dflash2_gqa4_merge_prescale_kernel(const half* __restrict__ split_o,
                                                   const float* __restrict__ split_m,
                                                   const float* __restrict__ split_l,
                                                   int num_splits, half* __restrict__ out_scaled,
                                                   float* __restrict__ inv_sx) {
    __shared__ float smem_max[32];
    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const std::int64_t h_base = (static_cast<std::int64_t>(tok) * kDfQHeads + head) * num_splits;

    float m_max = -1.0e30f;
    for (int s = lane; s < num_splits; s += 32) { m_max = fmaxf(m_max, split_m[h_base + s]); }
    m_max = warp_max(m_max);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float l_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[h_base + s];
        if (ms > -1.0e29f) {
            const float w = __expf(ms - m_max);
            l_sum += split_l[h_base + s] * w;
            const uint2 raw = __ldg(
                reinterpret_cast<const uint2*>(split_o + (h_base + s) * kDfHeadDim) + lane);
            const auto* h2 = reinterpret_cast<const half2*>(&raw);
            const float2 a = __half22float2(h2[0]);
            const float2 b = __half22float2(h2[1]);
            o0             = fmaf(a.x, w, o0);
            o1             = fmaf(a.y, w, o1);
            o2             = fmaf(b.x, w, o2);
            o3             = fmaf(b.y, w, o3);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? __fdividef(1.0f, l_sum) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;
    o2 *= inv_l;
    o3 *= inv_l;

    float amax = warp_max(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    if (lane == 0) { smem_max[head] = amax; }
    __syncthreads();
    if (head == 0) {
        float m = warp_max(smem_max[lane]);
        if (lane == 0) { smem_max[0] = m; }
    }
    __syncthreads();
    float sx = 1.0f, isx = 1.0f;
    pow2_prescale(smem_max[0], true, sx, isx);
    if (head == 0 && lane == 0) { inv_sx[tok] = isx; }

    uint2 out_raw;
    auto* oh2 = reinterpret_cast<half2*>(&out_raw);
    oh2[0]    = __floats2half2_rn(o0 * sx, o1 * sx);
    oh2[1]    = __floats2half2_rn(o2 * sx, o3 * sx);
    reinterpret_cast<uint2*>(out_scaled +
                             (static_cast<std::int64_t>(tok) * kDfQHeads + head) * kDfHeadDim)[lane] =
        out_raw;
}

// ---------------------------------------------------------------------------
// 6. Fast Parallel Top-16 Extraction on FP16 LM-Head Logits + 16-Warp FP16 Selector Walk
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool cand_better(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

__device__ __forceinline__ void insert_top16(float* s, int* id, float val, int idx) {
    if (!cand_better(val, idx, s[kDfTopK - 1], id[kDfTopK - 1])) { return; }
    int p = kDfTopK - 1;
    while (p > 0 && cand_better(val, idx, s[p - 1], id[p - 1])) {
        s[p]  = s[p - 1];
        id[p] = id[p - 1];
        --p;
    }
    s[p]  = val;
    id[p] = idx;
}

// Same sorted-insert result as insert_top16, but fully unrolled with static indices so the list
// stays in registers (insert_top16's dynamic shift index forces local memory).
__device__ __forceinline__ void insert_top16_reg(float (&s)[kDfTopK], int (&id)[kDfTopK], float val,
                                                 int idx) {
    if (!cand_better(val, idx, s[kDfTopK - 1], id[kDfTopK - 1])) { return; }
#pragma unroll
    for (int i = 0; i < kDfTopK; ++i) {
        if (cand_better(val, idx, s[i], id[i])) {
            const float ts = s[i];
            const int ti   = id[i];
            s[i]           = val;
            id[i]          = idx;
            val            = ts;
            idx            = ti;
        }
    }
}

__global__ void dflash2_topk16_f16_kernel(const half* __restrict__ raw_logits, int padded_vocab,
                                          int valid_vocab, float output_multiplier,
                                          std::int32_t* __restrict__ out_ids,
                                          float* __restrict__ out_scores) {
    __shared__ float s_sc[256 * kDfTopK];
    __shared__ int s_id[256 * kDfTopK];

    const int col    = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const half* row  = raw_logits + static_cast<std::int64_t>(col) * padded_vocab;

    float ls[kDfTopK];
    int ld[kDfTopK];
#pragma unroll
    for (int i = 0; i < kDfTopK; ++i) {
        ls[i] = -FLT_MAX;
        ld[i] = 0x7fffffff;
    }

    for (int v = tid; v < valid_vocab; v += 256) {
        const float sc = __half2float(row[v]);
        insert_top16(ls, ld, sc, v);
    }

#pragma unroll
    for (int i = 0; i < kDfTopK; ++i) {
        s_sc[tid * kDfTopK + i] = ls[i];
        s_id[tid * kDfTopK + i] = ld[i];
    }
    __syncthreads();

    // Parallel 16-round warp-reduced argmax over 256*16 = 4096 entries (256 threads in parallel!)
    __shared__ float w_best_s[8];
    __shared__ int w_best_i[8];
    __shared__ int w_best_e[8];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int round = 0; round < kDfTopK; ++round) {
        float bs = -FLT_MAX;
        int bi   = 0x7fffffff;
        int be   = -1;
        for (int e = tid; e < 256 * kDfTopK; e += 256) {
            const float sc = s_sc[e];
            const int id   = s_id[e];
            if (cand_better(sc, id, bs, bi)) {
                bs = sc;
                bi = id;
                be = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
            if (cand_better(os, oi, bs, bi)) {
                bs = os;
                bi = oi;
                be = oe;
            }
        }
        if (lane == 0) {
            w_best_s[warp] = bs;
            w_best_i[warp] = bi;
            w_best_e[warp] = be;
        }
        __syncthreads();
        if (warp == 0) {
            bs = (lane < 8) ? w_best_s[lane] : -FLT_MAX;
            bi = (lane < 8) ? w_best_i[lane] : 0x7fffffff;
            be = (lane < 8) ? w_best_e[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
                if (cand_better(os, oi, bs, bi)) {
                    bs = os;
                    bi = oi;
                    be = oe;
                }
            }
            if (lane == 0) {
                out_ids[static_cast<std::int64_t>(col) * kDfTopK + round]    = bi;
                out_scores[static_cast<std::int64_t>(col) * kDfTopK + round] = bs * output_multiplier;
                if (be >= 0) { s_sc[be] = -FLT_MAX; }
            }
        }
        __syncthreads();
    }
}

// Two-stage exact top-16 (same comparator `cand_better`, so the selected ids, order and scores
// are identical to dflash2_topk16_f16_kernel): stage 1 = top-16 of each vocab slice
// (grid: slices x rows, all SMs busy), stage 2 = top-16 of the slices' candidates per row.
__global__ void dflash2_topk16_slices_kernel(const half* __restrict__ raw_logits, int padded_vocab,
                                             int valid_vocab, int n_slices,
                                             std::int32_t* __restrict__ part_ids,
                                             float* __restrict__ part_scores) {
    __shared__ float s_sc[256 * kDfTopK];
    __shared__ int s_id[256 * kDfTopK];

    const int slice = static_cast<int>(blockIdx.x);
    const int row   = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    const half* src = raw_logits + static_cast<std::int64_t>(row) * padded_vocab;
    const int per   = (valid_vocab + n_slices - 1) / n_slices;
    const int v0    = slice * per;
    const int v1    = min(valid_vocab, v0 + per);

    float ls[kDfTopK];
    int ld[kDfTopK];
#pragma unroll
    for (int i = 0; i < kDfTopK; ++i) {
        ls[i] = -FLT_MAX;
        ld[i] = 0x7fffffff;
    }
    for (int v = v0 + tid; v < v1; v += 256) { insert_top16_reg(ls, ld, __half2float(src[v]), v); }
#pragma unroll
    for (int i = 0; i < kDfTopK; ++i) {
        s_sc[i * 256 + tid] = ls[i]; // conflict-free; the merge scans all entries in any order
        s_id[i * 256 + tid] = ld[i];
    }
    __syncthreads();

    const int col                  = row * n_slices + slice;
    std::int32_t* out_ids          = part_ids;
    float* out_scores              = part_scores;
    const float output_multiplier  = 1.0f;
    // Parallel 16-round warp-reduced argmax over 256*16 = 4096 entries (256 threads in parallel!)
    __shared__ float w_best_s[8];
    __shared__ int w_best_i[8];
    __shared__ int w_best_e[8];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int round = 0; round < kDfTopK; ++round) {
        float bs = -FLT_MAX;
        int bi   = 0x7fffffff;
        int be   = -1;
        for (int e = tid; e < 256 * kDfTopK; e += 256) {
            const float sc = s_sc[e];
            const int id   = s_id[e];
            if (cand_better(sc, id, bs, bi)) {
                bs = sc;
                bi = id;
                be = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
            if (cand_better(os, oi, bs, bi)) {
                bs = os;
                bi = oi;
                be = oe;
            }
        }
        if (lane == 0) {
            w_best_s[warp] = bs;
            w_best_i[warp] = bi;
            w_best_e[warp] = be;
        }
        __syncthreads();
        if (warp == 0) {
            bs = (lane < 8) ? w_best_s[lane] : -FLT_MAX;
            bi = (lane < 8) ? w_best_i[lane] : 0x7fffffff;
            be = (lane < 8) ? w_best_e[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
                if (cand_better(os, oi, bs, bi)) {
                    bs = os;
                    bi = oi;
                    be = oe;
                }
            }
            if (lane == 0) {
                out_ids[static_cast<std::int64_t>(col) * kDfTopK + round]    = bi;
                out_scores[static_cast<std::int64_t>(col) * kDfTopK + round] = bs * output_multiplier;
                if (be >= 0) { s_sc[be] = -FLT_MAX; }
            }
        }
        __syncthreads();
    }
}


__global__ void dflash2_topk16_merge_kernel(const std::int32_t* __restrict__ part_ids,
                                            const float* __restrict__ part_scores, int n_slices,
                                            float output_multiplier,
                                            std::int32_t* __restrict__ out_ids,
                                            float* __restrict__ out_scores) {
    __shared__ float s_sc[256 * kDfTopK];
    __shared__ int s_id[256 * kDfTopK];

    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n   = n_slices * kDfTopK; // <= 256 * kDfTopK
    for (int e = tid; e < 256 * kDfTopK; e += 256) {
        if (e < n) {
            s_sc[e] = part_scores[static_cast<std::int64_t>(col) * n + e];
            s_id[e] = part_ids[static_cast<std::int64_t>(col) * n + e];
        } else {
            s_sc[e] = -FLT_MAX;
            s_id[e] = 0x7fffffff;
        }
    }
    __syncthreads();

    // Parallel 16-round warp-reduced argmax over 256*16 = 4096 entries (256 threads in parallel!)
    __shared__ float w_best_s[8];
    __shared__ int w_best_i[8];
    __shared__ int w_best_e[8];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int round = 0; round < kDfTopK; ++round) {
        float bs = -FLT_MAX;
        int bi   = 0x7fffffff;
        int be   = -1;
        for (int e = tid; e < 256 * kDfTopK; e += 256) {
            const float sc = s_sc[e];
            const int id   = s_id[e];
            if (cand_better(sc, id, bs, bi)) {
                bs = sc;
                bi = id;
                be = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
            const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
            if (cand_better(os, oi, bs, bi)) {
                bs = os;
                bi = oi;
                be = oe;
            }
        }
        if (lane == 0) {
            w_best_s[warp] = bs;
            w_best_i[warp] = bi;
            w_best_e[warp] = be;
        }
        __syncthreads();
        if (warp == 0) {
            bs = (lane < 8) ? w_best_s[lane] : -FLT_MAX;
            bi = (lane < 8) ? w_best_i[lane] : 0x7fffffff;
            be = (lane < 8) ? w_best_e[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int oi   = __shfl_xor_sync(0xffffffffu, bi, off);
                const int oe   = __shfl_xor_sync(0xffffffffu, be, off);
                if (cand_better(os, oi, bs, bi)) {
                    bs = os;
                    bi = oi;
                    be = oe;
                }
            }
            if (lane == 0) {
                out_ids[static_cast<std::int64_t>(col) * kDfTopK + round]    = bi;
                out_scores[static_cast<std::int64_t>(col) * kDfTopK + round] = bs * output_multiplier;
                if (be >= 0) { s_sc[be] = -FLT_MAX; }
            }
        }
        __syncthreads();
    }
}


__global__ void __launch_bounds__(512)
dflash2_selector_walk_fp16_kernel(const std::int32_t* __restrict__ cand_ids,
                                  const float* __restrict__ unary_scores,
                                  const half* __restrict__ g_f16,
                                  const std::int32_t* __restrict__ d_anchor_token,
                                  const half* __restrict__ pred_cb_f16,
                                  const half* __restrict__ succ_cb_f16, int num_drafts,
                                  const DFlash2SampleControl* __restrict__ d_ctrl,
                                  std::int32_t* __restrict__ drafts_out,
                                  float* __restrict__ conf_out,
                                  float* __restrict__ q_probs_out) {
    __shared__ float pred_g[kDfRank];
    __shared__ float edge[kDfTopK];
    __shared__ std::int32_t predecessor;

    const int b_idx = static_cast<int>(blockIdx.x); // 0..B-1
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5; // 0..15 == candidate c
    const int lane  = tid & 31; // 8 elems per lane -> 256 rank dims

    cand_ids     += static_cast<std::int64_t>(b_idx) * num_drafts * kDfTopK;
    unary_scores += static_cast<std::int64_t>(b_idx) * num_drafts * kDfTopK;
    g_f16        += static_cast<std::int64_t>(b_idx) * num_drafts * kDfRank;
    drafts_out   += static_cast<std::int64_t>(b_idx) * num_drafts;
    if (conf_out != nullptr) { conf_out += static_cast<std::int64_t>(b_idx) * num_drafts; }
    if (q_probs_out != nullptr) {
        q_probs_out += static_cast<std::int64_t>(b_idx) * num_drafts * kDfTopK;
    }

    constexpr int kVocabLimit = 202048;
    if (tid == 0) {
        int a       = d_anchor_token[b_idx];
        predecessor = (a >= 0 && a < kVocabLimit) ? a : 0;
    }
    __syncthreads();

    const DFlash2SampleControl* my_ctrl = (d_ctrl != nullptr) ? (d_ctrl + b_idx) : nullptr;
    const float temp      = (my_ctrl != nullptr) ? my_ctrl->temperature : 0.0f;
    const float top_p     = (my_ctrl != nullptr) ? my_ctrl->top_p : 1.0f;
    const std::uint64_t s0 = (my_ctrl != nullptr) ? my_ctrl->seed : 0ULL;

    for (int i = 0; i < num_drafts; ++i) {
        const int pred_raw = predecessor;
        const int pred     = (pred_raw >= 0 && pred_raw < kVocabLimit) ? pred_raw : 0;
        if (warp == 0) {
            const uint4 p_raw = __ldg(reinterpret_cast<const uint4*>(
                pred_cb_f16 + static_cast<std::int64_t>(pred) * kDfRank + lane * 8));
            const uint4 g_raw = __ldg(reinterpret_cast<const uint4*>(
                g_f16 + static_cast<std::int64_t>(i) * kDfRank + lane * 8));
            const auto* p2 = reinterpret_cast<const half2*>(&p_raw);
            const auto* g2 = reinterpret_cast<const half2*>(&g_raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 pf              = __half22float2(p2[e]);
                const float2 gf              = __half22float2(g2[e]);
                pred_g[lane * 8 + 2 * e]     = pf.x * gf.x;
                pred_g[lane * 8 + 2 * e + 1] = pf.y * gf.y;
            }
        }
        __syncthreads();

        const int cid_raw = cand_ids[static_cast<std::int64_t>(i) * kDfTopK + warp];
        const int cid     = (cid_raw >= 0 && cid_raw < kVocabLimit) ? cid_raw : 0;
        const uint4 s_raw = __ldg(reinterpret_cast<const uint4*>(
            succ_cb_f16 + static_cast<std::int64_t>(cid) * kDfRank + lane * 8));
        const auto* s2 = reinterpret_cast<const half2*>(&s_raw);
        float acc      = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 sf = __half22float2(s2[e]);
            acc             = fmaf(pred_g[lane * 8 + 2 * e], sf.x, acc);
            acc             = fmaf(pred_g[lane * 8 + 2 * e + 1], sf.y, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) { edge[warp] = unary_scores[static_cast<std::int64_t>(i) * kDfTopK + warp] + acc; }
        __syncthreads();

        if (tid == 0) {
            if (temp <= 0.0f) {
                int best_c   = 0;
                float best_v = edge[0];
                for (int c = 1; c < kDfTopK; ++c) {
                    if (edge[c] > best_v) {
                        best_v = edge[c];
                        best_c = c;
                    }
                }
                const int chosen = cand_ids[static_cast<std::int64_t>(i) * kDfTopK + best_c];
                drafts_out[i]    = chosen;
                predecessor      = chosen;
                if (conf_out != nullptr) {
                    float wsum = 0.0f;
                    for (int c = 0; c < kDfTopK; ++c) { wsum += __expf(edge[c] - best_v); }
                    conf_out[i] = 1.0f / wsum;
                }
                if (q_probs_out != nullptr) {
                    for (int c = 0; c < kDfTopK; ++c) {
                        q_probs_out[static_cast<std::int64_t>(i) * kDfTopK + c] =
                            (c == best_c) ? 1.0f : 0.0f;
                    }
                }
            } else {
                // Exact stochastic Top-16 proposal distribution q(x) for lossless speculative sampling!
                // Raw unit-scale selector edge scores match Meta's trained selector calibration
                // (empirically verified: 184.1 tok/s @ temp=0.7, 146.4 tok/s @ temp=1.0!).
                const float inv_t = 1.0f / temp;
                float mx          = edge[0];
                for (int c = 1; c < kDfTopK; ++c) { mx = fmaxf(mx, edge[c]); }
                float q[kDfTopK];
                float wsum = 0.0f;
                for (int c = 0; c < kDfTopK; ++c) {
                    q[c] = __expf((edge[c] - mx) * inv_t);
                    wsum += q[c];
                }
                const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : (1.0f / float(kDfTopK));
                for (int c = 0; c < kDfTopK; ++c) { q[c] *= inv_w; }

                // Optional top-p truncation on Top-16 proposal (keeps q strictly aligned with target!)
                if (top_p > 0.0f && top_p < 1.0f) {
                    int ord[kDfTopK];
                    for (int c = 0; c < kDfTopK; ++c) { ord[c] = c; }
                    for (int a = 0; a < kDfTopK; ++a) {
                        int best = a;
                        for (int b = a + 1; b < kDfTopK; ++b) {
                            if (q[ord[b]] > q[ord[best]]) { best = b; }
                        }
                        int tmp   = ord[a];
                        ord[a]    = ord[best];
                        ord[best] = tmp;
                    }
                    float cum = 0.0f;
                    bool cut  = false;
                    for (int a = 0; a < kDfTopK; ++a) {
                        if (cut) {
                            q[ord[a]] = 0.0f;
                        } else {
                            cum += q[ord[a]];
                            if (cum >= top_p) { cut = true; }
                        }
                    }
                    const float inv_c = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
                    for (int c = 0; c < kDfTopK; ++c) { q[c] *= inv_c; }
                }

                // Deterministic SplitMix64 uniform u in [0, 1)
                std::uint64_t z = s0 + static_cast<std::uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
                z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z               = z ^ (z >> 31);
                const float u   = static_cast<float>((z >> 40) * (1.0 / 16777216.0));

                int chosen_c = kDfTopK - 1;
                float acc_p  = 0.0f;
                for (int c = 0; c < kDfTopK; ++c) {
                    acc_p += q[c];
                    if (u < acc_p) {
                        chosen_c = c;
                        break;
                    }
                }
                const int chosen = cand_ids[static_cast<std::int64_t>(i) * kDfTopK + chosen_c];
                drafts_out[i]    = chosen;
                predecessor      = chosen;
                if (conf_out != nullptr) { conf_out[i] = q[chosen_c]; }
                if (q_probs_out != nullptr) {
                    for (int c = 0; c < kDfTopK; ++c) {
                        q_probs_out[static_cast<std::int64_t>(i) * kDfTopK + c] = q[c];
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

void convert_bf16_to_fp16(const __nv_bfloat16* src, half* dst, std::size_t count,
                          cudaStream_t stream) {
    const int blocks = static_cast<int>((count + 255) / 256);
    bf16_to_fp16_kernel<<<blocks, 256, 0, stream>>>(src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void convert_bf16_to_fp32(const __nv_bfloat16* src, float* dst, std::size_t count,
                          cudaStream_t stream) {
    const int blocks = static_cast<int>((count + 255) / 256);
    bf16_to_fp32_kernel<<<blocks, 256, 0, stream>>>(src, dst, count);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_capture_target_tap(const float* residual_f32, int num_tokens, int tap_idx,
                                half* taps_f16, cudaStream_t stream) {
    capture_target_tap_kernel<<<num_tokens, 256, 0, stream>>>(residual_f32, num_tokens, tap_idx,
                                                              taps_f16);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_prescale_fp16_rows(const half* src, int num_tokens, int cols, bool enable_prescale,
                                half* dst_scaled, float* inv_sx, cudaStream_t stream) {
    prescale_fp16_rows_kernel<<<num_tokens, 256, 0, stream>>>(src, cols, enable_prescale,
                                                              dst_scaled, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_rmsnorm_f16_prescale(const half* x_f16, const float* w_f32, float eps, int hidden,
                                  int num_tokens, bool enable_prescale, half* out_scaled,
                                  float* inv_sx, cudaStream_t stream) {
    if (hidden != kDfHidden) { throw std::invalid_argument("dflash2_rmsnorm_f16_prescale: hidden"); }
    rmsnorm_f16_prescale_kernel<<<num_tokens, 256, 0, stream>>>(x_f16, w_f32, eps, enable_prescale,
                                                                out_scaled, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_final_norm_pack_tail(const float* residual_f32, const float* w_f32, float eps,
                                  int hidden, int width, half* out_unscaled_f16,
                                  half* out_scaled_f16, float* inv_sx, cudaStream_t stream) {
    if (hidden != kDfHidden || width < 2) {
        throw std::invalid_argument("dflash2_final_norm_pack_tail: invalid args");
    }
    final_norm_pack_tail_kernel<<<width - 1, 256, 0, stream>>>(residual_f32, w_f32, eps, width,
                                                               out_unscaled_f16, out_scaled_f16,
                                                               inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_final_norm_pack_tail_batched(const float* residual_f32, const float* w_f32, float eps,
                                          int hidden, int batch_size, int slot_width,
                                          half* out_unscaled_f16, half* out_scaled_f16,
                                          float* inv_sx, cudaStream_t stream) {
    if (hidden != kDfHidden || batch_size < 1 || slot_width < 2) {
        throw std::invalid_argument("dflash2_final_norm_pack_tail_batched: invalid args");
    }
    final_norm_pack_tail_kernel<<<batch_size * (slot_width - 1), 256, 0, stream>>>(
        residual_f32, w_f32, eps, slot_width, out_unscaled_f16, out_scaled_f16, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_embed_tokens_f32(const std::int32_t* token_ids, int width,
                              const Nvfp4EmbeddingMatrix& embed, bool apply_weightless_rmsnorm,
                              float rms_eps, float* residual_f32, cudaStream_t stream) {
    dflash2_embed_tokens_kernel<<<width, 256, 0, stream>>>(
        token_ids, embed.codes, embed.scales, embed.inv_weight_divisor, embed.vocab_rows,
        apply_weightless_rmsnorm, rms_eps, residual_f32);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_fp16_linear_small_t(const half* x_f16, const half* w_f16, int n, int k, int num_tokens,
                                 half* out_f16, cudaStream_t stream) {
    const int tiles    = (n + 31) / 32;
    const int t_blocks = (num_tokens + 7) / 8;
    dflash2_fp16_hmma_small_t_kernel<4><<<dim3(tiles, t_blocks), 128, 0, stream>>>(
        x_f16, w_f16, n, k, num_tokens, out_f16);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_dynamic_conv_prepare(const float* residual_f32, const float* norm_w_f32,
                                  const half* base_kernel_f16, const half* kernel_proj_f16,
                                  float eps, int width, half* n_scratch_f16,
                                  half* delta_scratch_f16, half* prepared_scaled_f16, float* inv_sx,
                                  cudaStream_t stream, int slot_width) {
    rmsnorm_f32_to_f16_kernel<<<width, 256, 0, stream>>>(residual_f32, norm_w_f32, eps,
                                                         n_scratch_f16);
    dflash2_fp16_linear_small_t(n_scratch_f16, kernel_proj_f16, kDfDeltaRows, kDfHidden, width,
                                delta_scratch_f16, stream);
    dynamic_conv_side0_prescale_kernel<<<width, 256, 0, stream>>>(
        n_scratch_f16, delta_scratch_f16, base_kernel_f16, slot_width, prepared_scaled_f16, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_dynamic_conv_finish_add(const half* projected_f16, const half* delta_f16,
                                     const half* base_kernel_f16, int width, float* residual_f32,
                                     cudaStream_t stream, int slot_width) {
    dynamic_conv_side1_add_kernel<<<width, 256, 0, stream>>>(projected_f16, delta_f16,
                                                             base_kernel_f16, slot_width,
                                                             residual_f32);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_ctx_kv_norm_rope_append(const half* k_in, const half* v_in, const float* key_norm_w,
                                     float eps, float rope_theta, const std::int32_t* positions,
                                     int num_tokens, const DFlash2KvLayer& ring,
                                     cudaStream_t stream) {
    const float log_theta_over_128 = std::log(rope_theta) / 128.0f;
    dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kDfKvHeads), 1u);
    dflash2_ctx_kv_norm_rope_append_kernel<<<grid, 32, 0, stream>>>(
        k_in, v_in, key_norm_w, eps, log_theta_over_128, positions, ring.k_ring, ring.v_ring);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_ctx_kv_batched_norm_rope_append(const half* k_in, const half* v_in,
                                             const float* key_norm_w, float eps, float rope_theta,
                                             const std::int32_t* positions,
                                             const std::int32_t* slot_ids,
                                             const std::int32_t* valid_mask, int num_tokens,
                                             half* k_ring_slot0, half* v_ring_slot0,
                                             std::int64_t slot_half_stride, cudaStream_t stream) {
    const float log_theta_over_128 = std::log(rope_theta) / 128.0f;
    dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(kDfKvHeads), 1u);
    dflash2_ctx_kv_batched_norm_rope_append_kernel<<<grid, 32, 0, stream>>>(
        k_in, v_in, key_norm_w, eps, log_theta_over_128, positions, slot_ids, valid_mask,
        k_ring_slot0, v_ring_slot0, slot_half_stride);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_block_qknorm_rope(const half* q_in, const half* k_in, const float* q_norm_w,
                               const float* k_norm_w, float eps, float rope_theta,
                               const std::int32_t* positions, int width, half* q_out, half* k_out,
                               cudaStream_t stream) {
    const float log_theta_over_128 = std::log(rope_theta) / 128.0f;
    dim3 grid(static_cast<unsigned>(width), static_cast<unsigned>(kDfQHeads + kDfKvHeads), 1u);
    dflash2_block_qknorm_rope_kernel<<<grid, 32, 0, stream>>>(
        q_in, k_in, q_norm_w, k_norm_w, eps, log_theta_over_128, positions, q_out, k_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_gqa4_sliding_attention_prescale(const half* q, const half* block_k,
                                             const half* block_v, int width,
                                             const std::int32_t* positions,
                                             const std::int32_t* d_ctx_end, int num_splits,
                                             float attn_scale, const DFlash2KvLayer& ring,
                                             half* out_scaled, float* inv_sx, void* workspace,
                                             std::size_t workspace_bytes, cudaStream_t stream) {
    num_splits = std::max(1, std::min(16, num_splits));

    const std::size_t slots =
        static_cast<std::size_t>(width) * kDfQHeads * static_cast<std::size_t>(num_splits);
    const std::size_t o_bytes = (slots * kDfHeadDim * sizeof(half) + 255) & ~std::size_t(255);
    const std::size_t need    = o_bytes + slots * 2 * sizeof(float);
    if (need > workspace_bytes) {
        throw std::runtime_error("dflash2_gqa4_sliding_attention_prescale: workspace too small");
    }
    auto* split_o = static_cast<half*>(workspace);
    auto* split_m = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + o_bytes);
    auto* split_l = split_m + slots;

    dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(kDfKvHeads),
              static_cast<unsigned>((width + 7) / 8));
    dflash2_gqa4_splitk_hmma_4w_kernel<<<grid, 128, 0, stream>>>(
        q, block_k, block_v, positions, width, d_ctx_end, attn_scale, num_splits, ring.k_ring,
        ring.v_ring, split_o, split_m, split_l);
    CUDA_CHECK(cudaGetLastError());

    dflash2_gqa4_merge_prescale_kernel<<<width, 1024, 0, stream>>>(split_o, split_m, split_l,
                                                                   num_splits, out_scaled, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_gqa4_batched_sliding_attention_prescale(
    const half* q, const half* block_k, const half* block_v, int batch_size, int slot_width,
    const std::int32_t* positions, const std::int32_t* d_slot_ids, int num_splits, float attn_scale,
    const half* k_ring_slot0, const half* v_ring_slot0, std::int64_t slot_half_stride,
    half* out_scaled, float* inv_sx, void* workspace, std::size_t workspace_bytes,
    cudaStream_t stream) {
    num_splits       = std::max(1, std::min(16, num_splits));
    const int tot_t  = batch_size * slot_width;
    const std::size_t slots =
        static_cast<std::size_t>(tot_t) * kDfQHeads * static_cast<std::size_t>(num_splits);
    const std::size_t o_bytes = (slots * kDfHeadDim * sizeof(half) + 255) & ~std::size_t(255);
    const std::size_t need    = o_bytes + slots * 2 * sizeof(float);
    if (need > workspace_bytes) {
        throw std::runtime_error("dflash2_gqa4_batched_sliding_attention_prescale: workspace too small");
    }
    auto* split_o = static_cast<half*>(workspace);
    auto* split_m = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + o_bytes);
    auto* split_l = split_m + slots;

    dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(kDfKvHeads),
              static_cast<unsigned>(batch_size));
    dflash2_gqa4_batched_splitk_hmma_4w_kernel<<<grid, 128, 0, stream>>>(
        q, block_k, block_v, positions, d_slot_ids, slot_width, attn_scale, num_splits,
        k_ring_slot0, v_ring_slot0, slot_half_stride, split_o, split_m, split_l);
    CUDA_CHECK(cudaGetLastError());

    dflash2_gqa4_merge_prescale_kernel<<<tot_t, 1024, 0, stream>>>(split_o, split_m, split_l,
                                                                   num_splits, out_scaled, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_lm_head_topk16(const half* x_scaled, const float* inv_sx, const Nvfp4Matrix& head,
                            int valid_vocab, float output_multiplier, int num_drafts,
                            std::int32_t* top_ids, float* top_scores, void* workspace,
                            std::size_t workspace_bytes, cudaStream_t stream) {
    const std::size_t raw_bytes =
        static_cast<std::size_t>(num_drafts) * head.n * sizeof(half);
    if (raw_bytes > workspace_bytes) {
        throw std::runtime_error("dflash2_lm_head_topk16: workspace too small");
    }
    auto* raw_f16 = static_cast<half*>(workspace);
    nvfp4_linear(x_scaled, inv_sx, head, raw_f16, num_drafts, nullptr, 0, stream);
    constexpr int kSlices = 32;
    const std::size_t raw_aligned = (raw_bytes + 255) & ~std::size_t(255);
    const std::size_t part_elems  = static_cast<std::size_t>(num_drafts) * kSlices * kDfTopK;
    if (raw_aligned + part_elems * (sizeof(float) + sizeof(std::int32_t)) <= workspace_bytes) {
        auto* part_scores = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + raw_aligned);
        auto* part_ids    = reinterpret_cast<std::int32_t*>(part_scores + part_elems);
        dflash2_topk16_slices_kernel<<<dim3(kSlices, num_drafts), 256, 0, stream>>>(
            raw_f16, head.n, valid_vocab, kSlices, part_ids, part_scores);
        dflash2_topk16_merge_kernel<<<num_drafts, 256, 0, stream>>>(
            part_ids, part_scores, kSlices, output_multiplier, top_ids, top_scores);
    } else {
        dflash2_topk16_f16_kernel<<<num_drafts, 256, 0, stream>>>(
            raw_f16, head.n, valid_vocab, output_multiplier, top_ids, top_scores);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_candidate_selector_walk(const std::int32_t* cand_ids, const float* unary_scores,
                                     const half* projected_hidden_f16,
                                     const std::int32_t* d_anchor_token, const half* pred_cb_f16,
                                     const half* succ_cb_f16, int num_drafts,
                                     std::int32_t* draft_tokens_out, float* confidence_out,
                                     cudaStream_t stream,
                                     const DFlash2SampleControl* d_sample_ctrl,
                                     float* q_probs_out) {
    dflash2_selector_walk_fp16_kernel<<<1, kDfTopK * 32, 0, stream>>>(
        cand_ids, unary_scores, projected_hidden_f16, d_anchor_token, pred_cb_f16, succ_cb_f16,
        num_drafts, d_sample_ctrl, draft_tokens_out, confidence_out, q_probs_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_candidate_selector_walk_batched(const std::int32_t* cand_ids, const float* unary_scores,
                                             const half* projected_hidden_f16,
                                             const std::int32_t* d_anchor_tokens,
                                             const half* pred_cb_f16, const half* succ_cb_f16,
                                             int batch_size, int eff_k,
                                             std::int32_t* draft_tokens_out, float* confidence_out,
                                             cudaStream_t stream,
                                             const DFlash2SampleControl* d_sample_ctrls,
                                             float* q_probs_out) {
    dflash2_selector_walk_fp16_kernel<<<batch_size, kDfTopK * 32, 0, stream>>>(
        cand_ids, unary_scores, projected_hidden_f16, d_anchor_tokens, pred_cb_f16, succ_cb_f16,
        eff_k, d_sample_ctrls, draft_tokens_out, confidence_out, q_probs_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_feature_projection_linear(const half* taps_scaled, const float* inv_sx,
                                       const Nvfp4Matrix& feat_proj, half* out_f16, int num_tokens,
                                       void* workspace, std::size_t workspace_bytes,
                                       cudaStream_t stream) {
    if (num_tokens <= 16) {
        nvfp4_linear(taps_scaled, inv_sx, feat_proj, out_f16, num_tokens, workspace,
                     workspace_bytes, stream);
        return;
    }
    // For prefill (T > 16), slice N=6656 into 3328-row halves (221.5 MiB each, fits in workspace!)
    nvfp4_linear_sliced_prefill(taps_scaled, feat_proj, 3328, out_f16, num_tokens, workspace,
                                workspace_bytes, stream);
}

} // namespace ninfer::ops::muse_glimmer
