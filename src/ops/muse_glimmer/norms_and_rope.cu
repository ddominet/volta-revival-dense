#include "ninfer/ops/muse_glimmer.h"

#include "core/device.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::muse_glimmer {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

// 8-warp (256-thread) block reductions.
__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_reduce_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 8) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_reduce_max(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 8) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

// Exact power-of-two activation pre-scale S_x such that absmax * S_x in [8192, 16384).
// Ensures (w * 2^-14) * (x * S_x) sits dead-center in FP16 normal range with zero subnormal loss.
__device__ __forceinline__ void compute_pow2_prescale(float absmax, bool enable_prescale,
                                                      float& sx, float& inv_sx) {
    if (!enable_prescale || !(absmax > 1.0e-12f) || !isfinite(absmax)) {
        sx     = 1.0f;
        inv_sx = 1.0f;
        return;
    }
    int exp = ilogbf(absmax); // absmax in [2^exp, 2^(exp+1))
    int p   = 13 - exp;       // target [8192, 16384)
    if (p < -10) { p = -10; }
    if (p > 14) { p = 14; }
    sx     = ldexpf(1.0f, p);
    inv_sx = ldexpf(1.0f, -p);
}

// Decode a single E2M1 nibble (0..15) to float.
__device__ __forceinline__ float decode_e2m1_scalar(std::uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag                = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

// Decode an E4M3FN byte to float (exact).
__device__ __forceinline__ float decode_e4m3_scalar(std::uint8_t byte) {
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
// 1. Fused NVFP4 token embedding lookup + weightless RMSNorm (eps=1e-5)
//    + Layer-0 pre-norm (input_norm, eps=1e-5) + dynamic power-of-2 FP16 pre-scale.
//    1 CTA (256 threads) per token; hidden=6656 -> 26 elements/thread in registers!
// ---------------------------------------------------------------------------
template <int kHidden>
__global__ void fused_nvfp4_embed_and_prenorm_kernel(
    const std::int32_t* __restrict__ token_ids, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float inv_weight_divisor, int vocab_rows,
    const float* __restrict__ layer0_input_norm, float rms_eps, bool enable_prescale,
    float* __restrict__ residual_f32, half* __restrict__ x_scaled_f16, float* __restrict__ inv_sx) {
    static_assert(kHidden % 256 == 0);
    constexpr int kRegs = kHidden / 256; // 26 for hidden=6656
    __shared__ float smem[8];

    const int tok_idx = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    int row           = token_ids[tok_idx];
    if (row < 0 || row >= vocab_rows) { row = 0; }

    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (kHidden / 2);
    const int scales_per_m128    = kHidden / 64;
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
        const float v = decode_e2m1_scalar(nib) * decode_e4m3_scalar(sb) * inv_weight_divisor;
        vals[r]       = v;
        sum_sq        = fmaf(v, v, sum_sq);
    }

    const float inv_rms_embed = rsqrtf(block_reduce_sum_256(sum_sq, smem) / float(kHidden) + rms_eps);

    float* res_out = residual_f32 + static_cast<std::int64_t>(tok_idx) * kHidden;
    float sum_sq_res = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * 256;
        const float v = vals[r] * inv_rms_embed;
        vals[r]       = v;
        res_out[col]  = v;
        sum_sq_res    = fmaf(v, v, sum_sq_res);
    }

    const float inv_rms_pre =
        rsqrtf(block_reduce_sum_256(sum_sq_res, smem) / float(kHidden) + rms_eps);

    float absmax = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * 256;
        const float x = vals[r] * inv_rms_pre * layer0_input_norm[col];
        vals[r]       = x;
        absmax        = fmaxf(absmax, fabsf(x));
    }

    const float max_v = block_reduce_max_256(absmax, smem);
    float sx          = 1.0f;
    float isx         = 1.0f;
    compute_pow2_prescale(max_v, enable_prescale, sx, isx);
    if (tid == 0) { inv_sx[tok_idx] = isx; }

    half* x_out = x_scaled_f16 + static_cast<std::int64_t>(tok_idx) * kHidden;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * 256;
        x_out[col]    = __float2half_rn(vals[r] * sx);
    }
}

// 4-warp (128-thread) block reductions for vectorized sandwich norm.
__device__ __forceinline__ float block_reduce_sum_128(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_reduce_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 4) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_reduce_max(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    float out = (lane < 4) ? smem[lane] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) { smem[0] = out; }
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 2. Vectorized 4-warp (128-thread) Fused Sandwich Norm + Residual Add
//    + Next Pre-Norm + Power-of-2 FP16 Pre-Scale.
//    hidden=6656 = 1664 float4 = 128 threads x 13 float4 (ZERO bounds checks, 4x fewer memory ops!)
// ---------------------------------------------------------------------------
template <int kHidden, bool kEnablePrescale>
__global__ void fused_sandwich_norm_prescale_kernel(
    const half* __restrict__ sublayer_out, float* __restrict__ residual,
    const float* __restrict__ post_norm_w, float post_eps,
    const float* __restrict__ next_pre_norm_w, float pre_eps,
    half* __restrict__ x_scaled_f16, float* __restrict__ inv_sx,
    const float* __restrict__ ablate_dir, float ablate_strength) {
    static_assert(kHidden % (128 * 4) == 0);
    constexpr int kQuads = kHidden / (128 * 4); // 13 for hidden=6656
    __shared__ float smem[4];

    const int tok_idx = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x); // 0..127

    const auto* o_q   = reinterpret_cast<const uint2*>(sublayer_out + static_cast<std::int64_t>(tok_idx) * kHidden);
    auto* res_q       = reinterpret_cast<float4*>(residual + static_cast<std::int64_t>(tok_idx) * kHidden);
    const auto* pw_q  = reinterpret_cast<const float4*>(post_norm_w);
    const auto* nw_q  = reinterpret_cast<const float4*>(next_pre_norm_w);

    float4 o_vals[kQuads];
    float sum_sq_o = 0.0f;
#pragma unroll
    for (int r = 0; r < kQuads; ++r) {
        const int qi   = tid + r * 128;
        const uint2 u  = o_q[qi];
        const auto* h2 = reinterpret_cast<const half2*>(&u);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        o_vals[r]      = make_float4(a.x, a.y, b.x, b.y);
        sum_sq_o       = fmaf(a.x, a.x, sum_sq_o);
        sum_sq_o       = fmaf(a.y, a.y, sum_sq_o);
        sum_sq_o       = fmaf(b.x, b.x, sum_sq_o);
        sum_sq_o       = fmaf(b.y, b.y, sum_sq_o);
    }

    // Directional ablation (an artifact's `ablation` component): o <- o - s * v * (v . o) with a unit v,
    // in FP32 on the sublayer output before its post norm. Without a direction this is skipped entirely.
    if (ablate_dir != nullptr) {
        const auto* v_q = reinterpret_cast<const float4*>(ablate_dir);
        float dot       = 0.0f;
#pragma unroll
        for (int r = 0; r < kQuads; ++r) {
            const float4 v = v_q[tid + r * 128];
            const float4 o = o_vals[r];
            dot = fmaf(o.x, v.x, dot);
            dot = fmaf(o.y, v.y, dot);
            dot = fmaf(o.z, v.z, dot);
            dot = fmaf(o.w, v.w, dot);
        }
        __syncthreads();
        const float k = ablate_strength * block_reduce_sum_128(dot, smem);
        __syncthreads();
        sum_sq_o = 0.0f;
#pragma unroll
        for (int r = 0; r < kQuads; ++r) {
            const float4 v = v_q[tid + r * 128];
            float4 o       = o_vals[r];
            o.x = fmaf(-k, v.x, o.x);
            o.y = fmaf(-k, v.y, o.y);
            o.z = fmaf(-k, v.z, o.z);
            o.w = fmaf(-k, v.w, o.w);
            o_vals[r] = o;
            sum_sq_o = fmaf(o.x, o.x, sum_sq_o);
            sum_sq_o = fmaf(o.y, o.y, sum_sq_o);
            sum_sq_o = fmaf(o.z, o.z, sum_sq_o);
            sum_sq_o = fmaf(o.w, o.w, sum_sq_o);
        }
    }

    const float inv_rms_post =
        rsqrtf(block_reduce_sum_128(sum_sq_o, smem) / float(kHidden) + post_eps);

    float sum_sq_res = 0.0f;
#pragma unroll
    for (int r = 0; r < kQuads; ++r) {
        const int qi   = tid + r * 128;
        const float4 p = pw_q[qi];
        const float4 o = o_vals[r];
        float4 rn      = res_q[qi];
        rn.x += o.x * inv_rms_post * p.x;
        rn.y += o.y * inv_rms_post * p.y;
        rn.z += o.z * inv_rms_post * p.z;
        rn.w += o.w * inv_rms_post * p.w;
        res_q[qi] = rn;
        o_vals[r] = rn;
        sum_sq_res = fmaf(rn.x, rn.x, sum_sq_res);
        sum_sq_res = fmaf(rn.y, rn.y, sum_sq_res);
        sum_sq_res = fmaf(rn.z, rn.z, sum_sq_res);
        sum_sq_res = fmaf(rn.w, rn.w, sum_sq_res);
    }

    const float inv_rms_pre =
        rsqrtf(block_reduce_sum_128(sum_sq_res, smem) / float(kHidden) + pre_eps);

    auto* x_out_q = reinterpret_cast<uint2*>(x_scaled_f16 + static_cast<std::int64_t>(tok_idx) * kHidden);
    if constexpr (!kEnablePrescale) {
        // Prefill zero-loss fast path: skips absmax reduction, 2 CTA barriers, and 4th loop!
        if (tid == 0) { inv_sx[tok_idx] = 1.0f; }
#pragma unroll
        for (int r = 0; r < kQuads; ++r) {
            const int qi   = tid + r * 128;
            const float4 w = nw_q[qi];
            const float4 x = o_vals[r];
            uint2 out_u;
            auto* h2    = reinterpret_cast<half2*>(&out_u);
            h2[0]       = __floats2half2_rn(x.x * inv_rms_pre * w.x, x.y * inv_rms_pre * w.y);
            h2[1]       = __floats2half2_rn(x.z * inv_rms_pre * w.z, x.w * inv_rms_pre * w.w);
            x_out_q[qi] = out_u;
        }
        return;
    }

    float absmax = 0.0f;
#pragma unroll
    for (int r = 0; r < kQuads; ++r) {
        const int qi   = tid + r * 128;
        const float4 w = nw_q[qi];
        float4 x       = o_vals[r];
        x.x *= inv_rms_pre * w.x;
        x.y *= inv_rms_pre * w.y;
        x.z *= inv_rms_pre * w.z;
        x.w *= inv_rms_pre * w.w;
        o_vals[r] = x;
        absmax    = fmaxf(absmax, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    }

    const float max_v = block_reduce_max_128(absmax, smem);
    float sx          = 1.0f;
    float isx         = 1.0f;
    compute_pow2_prescale(max_v, true, sx, isx);
    if (tid == 0) { inv_sx[tok_idx] = isx; }

#pragma unroll
    for (int r = 0; r < kQuads; ++r) {
        const int qi   = tid + r * 128;
        const float4 x = o_vals[r];
        uint2 out_u;
        auto* h2 = reinterpret_cast<half2*>(&out_u);
        h2[0]    = __floats2half2_rn(x.x * sx, x.y * sx);
        h2[1]    = __floats2half2_rn(x.z * sx, x.w * sx);
        x_out_q[qi] = out_u;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused QK-Norm (weightless FP32, eps=1e-5) + NeoX RoPE (half-split, theta=500000)
//    + KV Cache Append (Sliding FP16 Ring OR Full FP16 / INT8 KV Cache).
//
//    Layout of qkvg per token (stride = 8704):
//      Q: [0 .. 4096)    (32 heads x 128)
//      K: [4096 .. 4352) (2 heads x 128)
//      V: [4352 .. 4608) (2 heads x 128)
//      G: [4608 .. 8704) (32 heads x 128, read directly by attention epilogue)
//
//    Grid: (num_tokens, 36) -> blockIdx.y:
//      0..31  : Q head h (1 warp = 32 lanes, 4 elements per lane -> 128 dim, NeoX pair = (i, i+64))
//      32..33 : K head h-32 (norm + optional RoPE + store to KV cache)
//      34..35 : V head h-34 (store directly to KV cache, quantizing to INT8 if full INT8)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int sliding_ring_slot(int pos, int cap) {
    if ((cap & (cap - 1)) == 0) { return pos & (cap - 1); }
    if (cap == 2112) {
        const unsigned blk = static_cast<unsigned>(pos) >> 6;
        const unsigned q   = __umulhi(blk, 0x7C1F07C2u) >> 4;
        return pos - static_cast<int>(q * 2112u);
    }
    return pos % cap;
}

__device__ __forceinline__ int resolve_kv_phys_pos(int logical_pos,
                                                   const std::int32_t* __restrict__ block_table) {
    if (block_table == nullptr) { return logical_pos; }
    const int phys_page = __ldg(block_table + (logical_pos >> 6));
    return (phys_page << 6) | (logical_pos & 63);
}

__device__ __forceinline__ int resolve_kv_phys_page(int logical_page,
                                                    const std::int32_t* __restrict__ block_table) {
    return (block_table == nullptr) ? logical_page : __ldg(block_table + logical_page);
}

__global__ void fused_qknorm_rope_kv_append_kernel(
    const half* __restrict__ qkvg, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_ids, bool apply_rope, float rope_theta, float rms_eps,
    half* __restrict__ q_out,
    // Sliding ring (non-null iff sliding layer)
    half* __restrict__ s_k_ring, half* __restrict__ s_v_ring, int s_cap,
    std::int64_t s_slot_stride,
    // Full KV (non-null iff full layer; full_kv_mode: 0=FP16, 1=INT8, 2=K8V4)
    int full_kv_mode, half* __restrict__ f_k_f16, half* __restrict__ f_v_f16,
    std::int8_t* __restrict__ f_k_i8, std::int8_t* __restrict__ f_v_i8,
    half* __restrict__ f_k_scale, half* __restrict__ f_v_scale,
    const std::int32_t* __restrict__ f_block_table, int f_pool_pages, int f_max_ctx) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int unit = static_cast<int>(blockIdx.y); // 0..35
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int slot = (slot_ids != nullptr) ? slot_ids[tok] : 0;
    const std::int32_t* my_bt =
        (f_block_table != nullptr && f_pool_pages > 0)
            ? (f_block_table + static_cast<std::int64_t>(slot) * f_pool_pages)
            : f_block_table;
    half* my_sk = (s_k_ring != nullptr) ? (s_k_ring + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;
    half* my_sv = (s_v_ring != nullptr) ? (s_v_ring + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;

    const half* base = qkvg + static_cast<std::int64_t>(tok) * 8704;

    // Each lane owns 2 NeoX pairs: (lane, lane+64) and (lane+32, lane+96).
    const int i0 = lane;
    const int i1 = lane + 32;
    const int j0 = lane + 64;
    const int j1 = lane + 96;

    if (unit < 34) {
        const bool is_q = (unit < 32);
        const int head  = is_q ? unit : (unit - 32);
        const half* src = is_q ? (base + head * 128) : (base + 4096 + head * 128);

        float a0 = __half2float(src[i0]);
        float a1 = __half2float(src[i1]);
        float b0 = __half2float(src[j0]);
        float b1 = __half2float(src[j1]);

        const float sq      = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
        const float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + rms_eps);
        a0 *= inv_rms;
        a1 *= inv_rms;
        b0 *= inv_rms;
        b1 *= inv_rms;

        if (apply_rope) {
            const float pos = static_cast<float>(positions[tok]);
            // NeoX RoPE: pair (idx, idx+64), inv_freq[idx] = theta^(-2*idx / 128)
            const float ang0 = pos * __expf(static_cast<float>(-2 * i0) * rope_theta);
            const float ang1 = pos * __expf(static_cast<float>(-2 * i1) * rope_theta);
            float s0, c0, s1, c1;
            __sincosf(ang0, &s0, &c0);
            __sincosf(ang1, &s1, &c1);
            const float na0 = a0 * c0 - b0 * s0;
            const float nb0 = b0 * c0 + a0 * s0;
            const float na1 = a1 * c1 - b1 * s1;
            const float nb1 = b1 * c1 + a1 * s1;
            a0              = na0;
            b0              = nb0;
            a1              = na1;
            b1              = nb1;
        }

        if (is_q) {
            half* dst = q_out + (static_cast<std::int64_t>(tok) * 32 + head) * 128;
            dst[i0]   = __float2half_rn(a0);
            dst[i1]   = __float2half_rn(a1);
            dst[j0]   = __float2half_rn(b0);
            dst[j1]   = __float2half_rn(b1);
        } else {
            const int pos = positions[tok];
            if (my_sk != nullptr) {
                const int r_slot = sliding_ring_slot(pos, s_cap);
                half* dst        = my_sk + (static_cast<std::int64_t>(r_slot) * 2 + head) * 128;
                dst[i0]          = __float2half_rn(a0);
                dst[i1]          = __float2half_rn(a1);
                dst[j0]          = __float2half_rn(b0);
                dst[j1]          = __float2half_rn(b1);
            } else if (pos >= 0 && pos < f_max_ctx) {
                const int phys_pos       = resolve_kv_phys_pos(pos, my_bt);
                const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * 2 + head;
                if (full_kv_mode == 0) {
                    half* dst = f_k_f16 + h_idx * 128;
                    dst[i0]   = __float2half_rn(a0);
                    dst[i1]   = __float2half_rn(a1);
                    dst[j0]   = __float2half_rn(b0);
                    dst[j1]   = __float2half_rn(b1);
                } else {
                    // Both INT8 (mode 1) and K8V4 (mode 2) keep Keys in full symmetric INT8!
                    const float amax =
                        warp_reduce_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1))));
                    const float scale     = (amax > 1.0e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
                    const float inv_scale = 1.0f / scale;
                    if (lane == 0) { f_k_scale[h_idx] = __float2half_rn(scale); }
                    std::int8_t* dst = f_k_i8 + h_idx * 128;
                    dst[i0] = static_cast<std::int8_t>(__float2int_rn(fminf(fmaxf(a0 * inv_scale, -127.0f), 127.0f)));
                    dst[i1] = static_cast<std::int8_t>(__float2int_rn(fminf(fmaxf(a1 * inv_scale, -127.0f), 127.0f)));
                    dst[j0] = static_cast<std::int8_t>(__float2int_rn(fminf(fmaxf(b0 * inv_scale, -127.0f), 127.0f)));
                    dst[j1] = static_cast<std::int8_t>(__float2int_rn(fminf(fmaxf(b1 * inv_scale, -127.0f), 127.0f)));
                }
            }
        }
    } else {
        // V head (unit 34..35): coalesced 4 contiguous dims per lane (lane*4 + 0..3)!
        const int head  = unit - 34;
        const int pos   = positions[tok];
        const half* src = base + 4352 + head * 128;
        const uint2 vv  = __ldg(reinterpret_cast<const uint2*>(src) + lane);
        if (my_sv != nullptr) {
            const int r_slot = sliding_ring_slot(pos, s_cap);
            half* dst        = my_sv + (static_cast<std::int64_t>(r_slot) * 2 + head) * 128;
            reinterpret_cast<uint2*>(dst)[lane] = vv;
        } else if (pos >= 0 && pos < f_max_ctx) {
            const int phys_pos       = resolve_kv_phys_pos(pos, my_bt);
            const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * 2 + head;
            if (full_kv_mode == 0) {
                half* dst = f_v_f16 + h_idx * 128;
                reinterpret_cast<uint2*>(dst)[lane] = vv;
            } else {
                const auto* vh  = reinterpret_cast<const half2*>(&vv);
                const float2 fa = __half22float2(vh[0]);
                const float2 fb = __half22float2(vh[1]);
                const float v0 = fa.x, v1 = fa.y, v2 = fb.x, v3 = fb.y;
                if (full_kv_mode == 1) {
                    const float amax = warp_reduce_max(
                        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                    const float scale     = (amax > 1.0e-8f) ? (amax / 127.0f) : (1.0f / 127.0f);
                    const float inv_scale = 1.0f / scale;
                    if (lane == 0) { f_v_scale[h_idx] = __float2half_rn(scale); }
                    auto q8 = [&](float x) -> std::uint32_t {
                        const auto s = static_cast<std::int8_t>(
                            __float2int_rn(fminf(fmaxf(x * inv_scale, -127.0f), 127.0f)));
                        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(s));
                    };
                    const std::uint32_t pack4 =
                        q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
                    reinterpret_cast<std::uint32_t*>(f_v_i8 + h_idx * 128)[lane] = pack4;
                } else {
                    // K8V4: group-64 symmetric signed INT4 [-7..+7] (lane 0..15 = grp0, 16..31 = grp1)
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    }
                    const float scale     = (amax > 1.0e-8f) ? (amax / 7.0f) : (1.0f / 7.0f);
                    const float inv_scale = 1.0f / scale;
                    if ((lane & 15) == 0) {
                        f_v_scale[h_idx * 2 + (lane >> 4)] = __float2half_rn(scale);
                    }
                    auto q4 = [&](float x) -> std::uint32_t {
                        const int s = __float2int_rn(fminf(fmaxf(x * inv_scale, -7.0f), 7.0f));
                        return static_cast<std::uint32_t>(s & 0x0f);
                    };
                    const std::uint16_t pack2 = static_cast<std::uint16_t>(
                        q4(v0) | (q4(v1) << 4) | (q4(v2) << 8) | (q4(v3) << 12));
                    reinterpret_cast<std::uint16_t*>(f_v_i8 + h_idx * 64)[lane] = pack2;
                }
            }
        }
    }
}

} // namespace

void fused_nvfp4_embed_and_prenorm(const std::int32_t* token_ids, int num_tokens,
                                   const Nvfp4EmbeddingMatrix& embed,
                                   const float* layer0_input_norm, float rms_eps,
                                   float* residual_f32, half* x_scaled_f16, float* inv_sx,
                                   cudaStream_t stream) {
    if (embed.hidden != 6656) {
        throw std::invalid_argument("fused_nvfp4_embed_and_prenorm: expected hidden=6656");
    }
    const bool prescale = (num_tokens <= 16);
    fused_nvfp4_embed_and_prenorm_kernel<6656><<<num_tokens, 256, 0, stream>>>(
        token_ids, embed.codes, embed.scales, embed.inv_weight_divisor, embed.vocab_rows,
        layer0_input_norm, rms_eps, prescale, residual_f32, x_scaled_f16, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void fused_sandwich_norm_prescale(const half* sublayer_out_f16, float* residual_f32,
                                  const float* post_norm_w, float post_eps,
                                  const float* next_pre_norm_w, float pre_eps,
                                  half* x_scaled_f16, float* inv_sx, int hidden, int num_tokens,
                                  cudaStream_t stream, bool force_prescale,
                                  const float* ablate_dir, float ablate_strength) {
    if (hidden != 6656) {
        throw std::invalid_argument("fused_sandwich_norm_prescale: expected hidden=6656");
    }
    const bool prescale = force_prescale || (num_tokens <= 16);
    if (prescale) {
        fused_sandwich_norm_prescale_kernel<6656, true><<<num_tokens, 128, 0, stream>>>(
            sublayer_out_f16, residual_f32, post_norm_w, post_eps, next_pre_norm_w, pre_eps,
            x_scaled_f16, inv_sx, ablate_dir, ablate_strength);
    } else {
        fused_sandwich_norm_prescale_kernel<6656, false><<<num_tokens, 128, 0, stream>>>(
            sublayer_out_f16, residual_f32, post_norm_w, post_eps, next_pre_norm_w, pre_eps,
            x_scaled_f16, inv_sx, ablate_dir, ablate_strength);
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_qknorm_rope_kv_append(const half* qkvg, int num_tokens, const std::int32_t* positions,
                                 bool apply_rope, float rope_theta, float rms_eps,
                                 half* q_out, const SlidingKvLayer* sliding_kv,
                                 const FullKvLayer* full_kv, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>(num_tokens), 36u, 1u);
    const float log_theta_over_128 = std::log(rope_theta) / 128.0f;
    const int kv_mode              = full_kv ? static_cast<int>(full_kv->dtype) : 0;
    fused_qknorm_rope_kv_append_kernel<<<grid, 32, 0, stream>>>(
        qkvg, positions, nullptr, apply_rope, log_theta_over_128, rms_eps, q_out,
        sliding_kv ? sliding_kv->k_ring : nullptr, sliding_kv ? sliding_kv->v_ring : nullptr,
        sliding_kv ? sliding_kv->capacity : 0, 0, kv_mode,
        full_kv ? full_kv->k_f16 : nullptr, full_kv ? full_kv->v_f16 : nullptr,
        full_kv ? full_kv->k_i8 : nullptr, full_kv ? full_kv->v_i8 : nullptr,
        full_kv ? full_kv->k_scale : nullptr, full_kv ? full_kv->v_scale : nullptr,
        full_kv ? full_kv->block_table : nullptr, 0, full_kv ? full_kv->max_context : 0);
    CUDA_CHECK(cudaGetLastError());
    if (full_kv != nullptr && full_kv->k_box_min != nullptr && full_kv->k_box_max != nullptr) {
        update_full_kv_boxes(*full_kv, positions, num_tokens, stream);
    }
}

__global__ void update_full_kv_boxes_batched_kernel(
    int full_kv_mode, const half* __restrict__ k_f16, const std::int8_t* __restrict__ k_i8,
    const half* __restrict__ k_scale, const std::int32_t* __restrict__ block_tables, int pool_pages,
    int max_ctx, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_ids, int num_tokens, half* __restrict__ k_box_min,
    half* __restrict__ k_box_max) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y); // 0..1
    const int d    = static_cast<int>(threadIdx.x); // 0..127
    if (tok >= num_tokens) { return; }

    const int pos  = positions[tok];
    const int slot = slot_ids[tok];
    if (pos < 0 || pos >= max_ctx) { return; }
    // If multiple tokens in this batch belong to the same (slot, blk), let only the highest-pos
    // token in the batch recompute the exact [k_min, k_max] for that physical page!
    const int blk = pos >> 6;
    for (int j = tok + 1; j < num_tokens; ++j) {
        if (slot_ids[j] == slot && (positions[j] >> 6) == blk) { return; }
    }

    const std::int32_t* my_bt = block_tables + static_cast<std::int64_t>(slot) * pool_pages;
    const int phys_blk        = resolve_kv_phys_page(blk, my_bt);
    const int tok_start       = blk * 64;
    const int tok_end         = min(pos + 1, min(tok_start + 64, max_ctx));

    float mn = 1.0e30f;
    float mx = -1.0e30f;
    for (int t = tok_start; t < tok_end; ++t) {
        const int phys_pos       = (phys_blk << 6) | (t & 63);
        const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * 2 + head;
        float v;
        if (full_kv_mode == 0) {
            v = __half2float(k_f16[h_idx * 128 + d]);
        } else {
            const float sc = __half2float(k_scale[h_idx]);
            v              = float(k_i8[h_idx * 128 + d]) * sc;
        }
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const std::int64_t b_idx = (static_cast<std::int64_t>(phys_blk) * 2 + head) * 128 + d;
    k_box_min[b_idx]         = __float2half_rn(mn);
    k_box_max[b_idx]         = __float2half_rn(mx);
}

void fused_qknorm_rope_batched_paged_kv_append(const half* qkvg, int num_tokens,
                                               const std::int32_t* positions,
                                               const std::int32_t* slot_ids, bool apply_rope,
                                               float rope_theta, float rms_eps, half* q_out,
                                               const SlidingKvPool* sliding_pool,
                                               const FullKvLayer* full_kv,
                                               const std::int32_t* block_tables, int pool_pages,
                                               cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>(num_tokens), 36u, 1u);
    const float log_theta_over_128 = std::log(rope_theta) / 128.0f;
    const int kv_mode              = full_kv ? static_cast<int>(full_kv->dtype) : 0;
    const std::int64_t s_stride =
        sliding_pool ? (static_cast<std::int64_t>(sliding_pool->capacity) * 256) : 0;
    fused_qknorm_rope_kv_append_kernel<<<grid, 32, 0, stream>>>(
        qkvg, positions, slot_ids, apply_rope, log_theta_over_128, rms_eps, q_out,
        sliding_pool ? sliding_pool->k_rings : nullptr,
        sliding_pool ? sliding_pool->v_rings : nullptr,
        sliding_pool ? sliding_pool->capacity : 0, s_stride, kv_mode,
        full_kv ? full_kv->k_f16 : nullptr, full_kv ? full_kv->v_f16 : nullptr,
        full_kv ? full_kv->k_i8 : nullptr, full_kv ? full_kv->v_i8 : nullptr,
        full_kv ? full_kv->k_scale : nullptr, full_kv ? full_kv->v_scale : nullptr, block_tables,
        pool_pages, full_kv ? full_kv->max_context : 0);
    CUDA_CHECK(cudaGetLastError());
    if (full_kv != nullptr && full_kv->k_box_min != nullptr && full_kv->k_box_max != nullptr) {
        dim3 bgrid(static_cast<unsigned>(num_tokens), 2u, 1u);
        update_full_kv_boxes_batched_kernel<<<bgrid, 128, 0, stream>>>(
            kv_mode, full_kv->k_f16, full_kv->k_i8, full_kv->k_scale, block_tables, pool_pages,
            full_kv->max_context, positions, slot_ids, num_tokens, full_kv->k_box_min,
            full_kv->k_box_max);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Recompute exact FP16 [k_min, k_max] for every 64-token block touched by positions[0..num_tokens-1]!
// Guaranteed exact even when speculative drafts overwrite partial blocks or KV is paged!
__global__ void update_full_kv_boxes_kernel(int full_kv_mode, const half* __restrict__ k_f16,
                                            const std::int8_t* __restrict__ k_i8,
                                            const half* __restrict__ k_scale,
                                            const std::int32_t* __restrict__ block_table,
                                            int max_ctx, const std::int32_t* __restrict__ positions,
                                            int num_tokens, half* __restrict__ k_box_min,
                                            half* __restrict__ k_box_max) {
    const int p0      = positions[0];
    const int p1      = positions[num_tokens - 1];
    const int blk0    = p0 >> 6;
    const int blk_end = (p1 >> 6) + 1;
    const int blk     = blk0 + static_cast<int>(blockIdx.x);
    if (blk >= blk_end) { return; }

    // Blocks at/after max_ctx hold no KV (the append kernel skips them): never resolve their
    // block-table entry or write a [+inf, -inf] box into whatever page it maps to.
    if (blk * 64 >= max_ctx) { return; }

    const int head     = static_cast<int>(blockIdx.y); // 0..1
    const int d        = static_cast<int>(threadIdx.x); // 0..127
    const int phys_blk = resolve_kv_phys_page(blk, block_table);

    const int tok_start = blk * 64;
    const int tok_end   = min(p1 + 1, min(tok_start + 64, max_ctx));

    float mn = 1.0e30f;
    float mx = -1.0e30f;
    for (int t = tok_start; t < tok_end; ++t) {
        const int phys_pos       = (phys_blk << 6) | (t & 63);
        const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * 2 + head;
        float v;
        if (full_kv_mode == 0) {
            v = __half2float(k_f16[h_idx * 128 + d]);
        } else {
            const float sc = __half2float(k_scale[h_idx]);
            v              = float(k_i8[h_idx * 128 + d]) * sc;
        }
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const std::int64_t b_idx   = (static_cast<std::int64_t>(phys_blk) * 2 + head) * 128 + d;
    k_box_min[b_idx]           = __float2half_rn(mn);
    k_box_max[b_idx]           = __float2half_rn(mx);
}

void update_full_kv_boxes(const FullKvLayer& full_kv, const std::int32_t* positions, int num_tokens,
                          cudaStream_t stream) {
    // At most (num_tokens + 63) / 64 + 1 distinct 64-token blocks can be touched!
    const int max_blocks = (num_tokens + 63) / 64 + 1;
    dim3 grid(static_cast<unsigned>(max_blocks), 2u, 1u);
    update_full_kv_boxes_kernel<<<grid, 128, 0, stream>>>(
        static_cast<int>(full_kv.dtype), full_kv.k_f16, full_kv.k_i8, full_kv.k_scale,
        full_kv.block_table, full_kv.max_context, positions, num_tokens, full_kv.k_box_min,
        full_kv.k_box_max);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::muse_glimmer
