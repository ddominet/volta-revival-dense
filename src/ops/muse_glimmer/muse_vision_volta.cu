#include "ninfer/ops/muse_vision.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::muse_glimmer {
namespace {

using namespace nvcuda;

#define VIS_CUDA_CHECK(call)                                                                      \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            (void)cudaGetLastError();                                                             \
            throw std::runtime_error(std::string("MuseVision CUDA error: ") +                     \
                                     cudaGetErrorString(err__));                                  \
        }                                                                                         \
    } while (0)

#define VIS_CUBLAS_CHECK(call)                                                                    \
    do {                                                                                          \
        cublasStatus_t st__ = (call);                                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("MuseVision cuBLAS error: " + std::to_string(int(st__)));    \
        }                                                                                         \
    } while (0)

struct VisionAttnTile {
    int seg_start;
    int seg_end;
    int q_start;
};

__device__ __forceinline__ float decode_e4m3fn(std::uint8_t u) {
    const std::uint32_t sign = static_cast<std::uint32_t>(u & 0x80u) << 24;
    const std::uint32_t exp  = (u >> 3) & 0x0Fu;
    const std::uint32_t mant = u & 0x07u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) { return 0.0f; }
    const std::uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue8m0(std::uint8_t e) {
    if (e == 0u) { return 5.877471754e-39f; }
    if (e == 255u) { return 0.0f; }
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

__global__ void convert_bf16_to_fp16_kernel(const std::uint16_t* __restrict__ src,
                                            half* __restrict__ dst, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[idx]) << 16;
        dst[idx]                 = __float2half(__uint_as_float(bits));
    }
}

__global__ void convert_bf16_to_fp32_kernel(const std::uint16_t* __restrict__ src,
                                            float* __restrict__ dst, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[idx]) << 16;
        dst[idx]                 = __uint_as_float(bits);
    }
}

// Vectorized coalesced MXFP8 (row_split_k128_v1) -> FP16 dequantizer.
// Each thread reads 4 contiguous E4M3FN bytes + 1 UE8M0 scale byte and writes 4 FP16 values (8B).
__global__ void dequant_mxfp8_to_fp16_kernel(const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales,
                                             half* __restrict__ out, int rows, int cols) {
    const int cols4    = cols >> 2;
    const int groups   = cols >> 5;
    const int total4   = rows * cols4;
    const int idx4     = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= total4) { return; }

    const int row   = idx4 / cols4;
    const int c4    = idx4 - row * cols4;
    const int grp   = c4 >> 3; // 8 groups of 4 = 32 elements per UE8M0 scale
    const float sc  = decode_ue8m0(scales[row * groups + grp]);
    const std::uint32_t packed = reinterpret_cast<const std::uint32_t*>(codes)[idx4];

    const float v0 = decode_e4m3fn(static_cast<std::uint8_t>(packed & 0xFFu)) * sc;
    const float v1 = decode_e4m3fn(static_cast<std::uint8_t>((packed >> 8) & 0xFFu)) * sc;
    const float v2 = decode_e4m3fn(static_cast<std::uint8_t>((packed >> 16) & 0xFFu)) * sc;
    const float v3 = decode_e4m3fn(static_cast<std::uint8_t>((packed >> 24) & 0xFFu)) * sc;

    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 out_pack;
    out_pack.x = *reinterpret_cast<const unsigned int*>(&h01);
    out_pack.y = *reinterpret_cast<const unsigned int*>(&h23);
    reinterpret_cast<uint2*>(out)[idx4] = out_pack;
}

// Exact bilinear position table addition reproducing HF's:
//   get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], 32,
//       mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")
__global__ void vision_add_pos_embed_kernel(half* __restrict__ x,
                                            const float* __restrict__ pos_table, int grid_h,
                                            int grid_w, int D) {
    const int patch = blockIdx.x;
    const int N     = grid_h * grid_w;
    if (patch >= N) { return; }

    constexpr int kSide = 32;
    // Swapped grid_thw[:, [0, 2, 1]] => heights = grid_w, widths = grid_h
    const int heights = grid_w;
    const int widths  = grid_h;
    const int row     = patch / widths;
    const int col     = patch % widths;

    const float src_h = (static_cast<float>(row) + 0.5f) * static_cast<float>(kSide) /
                            static_cast<float>(heights) -
                        0.5f;
    const float src_w = (static_cast<float>(col) + 0.5f) * static_cast<float>(kSide) /
                            static_cast<float>(widths) -
                        0.5f;

    const int fh = static_cast<int>(floorf(src_h));
    const int fw = static_cast<int>(floorf(src_w));
    const int h0 = fh, h1 = fh + 1;
    const int w0 = fw, w1 = fw + 1;

    const float wh0 = (h0 >= 0 && h0 < kSide) ? fmaxf(0.0f, 1.0f - fabsf(src_h - float(h0))) : 0.0f;
    const float wh1 = (h1 >= 0 && h1 < kSide) ? fmaxf(0.0f, 1.0f - fabsf(src_h - float(h1))) : 0.0f;
    const float ww0 = (w0 >= 0 && w0 < kSide) ? fmaxf(0.0f, 1.0f - fabsf(src_w - float(w0))) : 0.0f;
    const float ww1 = (w1 >= 0 && w1 < kSide) ? fmaxf(0.0f, 1.0f - fabsf(src_w - float(w1))) : 0.0f;

    const int ch0 = max(0, min(kSide - 1, h0));
    const int ch1 = max(0, min(kSide - 1, h1));
    const int cw0 = max(0, min(kSide - 1, w0));
    const int cw1 = max(0, min(kSide - 1, w1));

    const int i00   = ch0 * kSide + cw0;
    const int i01   = ch0 * kSide + cw1;
    const int i10   = ch1 * kSide + cw0;
    const int i11   = ch1 * kSide + cw1;
    const float t00 = wh0 * ww0;
    const float t01 = wh0 * ww1;
    const float t10 = wh1 * ww0;
    const float t11 = wh1 * ww1;

    half* x_row = x + static_cast<std::size_t>(patch) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float pe = t00 * pos_table[i00 * D + d] + t01 * pos_table[i01 * D + d] +
                         t10 * pos_table[i10 * D + d] + t11 * pos_table[i11 * D + d];
        x_row[d] = __float2half(__half2float(x_row[d]) + pe);
    }
}

// Exact two-pass FP32 LayerNorm (D=1536, 256 threads => 6 registers/thread, zero second HBM load!).
// Template supports reading FP32 residual stream (immune to 50-layer FP16 overflow!) or FP16!
template <typename InT, typename OutT>
__global__ void vision_layernorm_1536_kernel(const InT* __restrict__ x,
                                             const float* __restrict__ w,
                                             const float* __restrict__ b, OutT* __restrict__ out,
                                             int N, float eps) {
    const int row = blockIdx.x;
    if (row >= N) { return; }
    constexpr int D = 1536;
    const InT* xr   = x + static_cast<std::size_t>(row) * D;
    OutT* orow      = out + static_cast<std::size_t>(row) * D;

    float vals[6];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int d   = threadIdx.x + i * 256;
        const float v = std::is_same_v<InT, half> ? __half2float(xr[d]) : static_cast<float>(xr[d]);
        vals[i]       = v;
        sum += v;
    }

    // Block reduction for mean
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sum += __shfl_down_sync(0xffffffffu, sum, off); }
    if (lane == 0) { smem[warp] = sum; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
        if (lane == 0) { smem[0] = v / static_cast<float>(D); }
    }
    __syncthreads();
    const float mean = smem[0];

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const float diff = vals[i] - mean;
        vals[i]          = diff;
        vsum += diff * diff;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { vsum += __shfl_down_sync(0xffffffffu, vsum, off); }
    if (lane == 0) { smem[warp] = vsum; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
        if (lane == 0) { smem[0] = rsqrtf(v / static_cast<float>(D) + eps); }
    }
    __syncthreads();
    const float inv_std = smem[0];

#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int d   = threadIdx.x + i * 256;
        const float y = vals[i] * inv_std * w[d] + b[d];
        if constexpr (std::is_same_v<OutT, half>) {
            orow[d] = __float2half(y);
        } else {
            orow[d] = y;
        }
    }
}

template <typename T>
__global__ void vision_permute_rows_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                           const std::int32_t* __restrict__ indices, int N, int D) {
    const int dst_row = blockIdx.x;
    if (dst_row >= N) { return; }
    const int src_row = indices[dst_row];
    const T* s        = src + static_cast<std::size_t>(src_row) * D;
    T* d              = dst + static_cast<std::size_t>(dst_row) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { d[i] = s[i]; }
}

// Fused QKV bias add + split [N, 4608] -> Q, K, V [N, 16, 96] + exact axial 2D RoPE on Q, K!
// pos_ids[2*t + 0] = w + 1, pos_ids[2*t + 1] = h + 1 (exact match to HF position_ids.flip(-1) + 1).
__global__ void vision_qkv_bias_rope_split_kernel(const half* __restrict__ qkv,
                                                  const float* __restrict__ qkv_bias,
                                                  const std::int32_t* __restrict__ pos_ids,
                                                  half* __restrict__ Q, half* __restrict__ K,
                                                  half* __restrict__ V, int N, float rope_theta) {
    const int t = blockIdx.x;
    if (t >= N) { return; }
    constexpr int kHeads   = 16;
    constexpr int kHeadDim = 96;
    constexpr int kHalfDim = 48; // 24 for col0 (w+1), 24 for col1 (h+1)
    constexpr int kDim     = 1536;

    const float pos0 = static_cast<float>(pos_ids[2 * t + 0]);
    const float pos1 = static_cast<float>(pos_ids[2 * t + 1]);

    // Precompute cos/sin[48] in shared memory for this token
    __shared__ float s_cos[kHalfDim];
    __shared__ float s_sin[kHalfDim];
    if (threadIdx.x < kHalfDim) {
        const int j       = threadIdx.x;
        const float p     = (j < 24) ? pos0 : pos1;
        const int k       = (j < 24) ? j : (j - 24);
        const float inv_f = powf(rope_theta, -2.0f * static_cast<float>(k) / 48.0f);
        const float ang   = p * inv_f;
        s_cos[j]          = cosf(ang);
        s_sin[j]          = sinf(ang);
    }
    __syncthreads();

    const half* row_q = qkv + static_cast<std::size_t>(t) * 3 * kDim;
    const half* row_k = row_q + kDim;
    const half* row_v = row_k + kDim;
    const float* b_q  = qkv_bias;
    const float* b_k  = qkv_bias + kDim;
    const float* b_v  = qkv_bias + 2 * kDim;

    half* out_q = Q + static_cast<std::size_t>(t) * kDim;
    half* out_k = K + static_cast<std::size_t>(t) * kDim;
    half* out_v = V + static_cast<std::size_t>(t) * kDim;

    // 16 heads * 48 pairs = 768 pairs total per token
    for (int idx = threadIdx.x; idx < kHeads * kHalfDim; idx += blockDim.x) {
        const int h  = idx / kHalfDim;
        const int j  = idx - h * kHalfDim;
        const int d0 = h * kHeadDim + j;
        const int d1 = d0 + kHalfDim;
        const float c = s_cos[j];
        const float s = s_sin[j];

        const float q0 = __half2float(row_q[d0]) + b_q[d0];
        const float q1 = __half2float(row_q[d1]) + b_q[d1];
        out_q[d0]      = __float2half(q0 * c - q1 * s);
        out_q[d1]      = __float2half(q1 * c + q0 * s);

        const float k0 = __half2float(row_k[d0]) + b_k[d0];
        const float k1 = __half2float(row_k[d1]) + b_k[d1];
        out_k[d0]      = __float2half(k0 * c - k1 * s);
        out_k[d1]      = __float2half(k1 * c + k0 * s);

        out_v[d0] = __float2half(__half2float(row_v[d0]) + b_v[d0]);
        out_v[d1] = __float2half(__half2float(row_v[d1]) + b_v[d1]);
    }
}

// Breakthrough Bidirectional Variable-Length FlashAttention-2 on Volta Tensor Cores (HMMA 16x16x16)!
// Exact FP32 softmax & accumulator, O(N) memory, head_dim=96, 16 heads, Br=64 (4 warps), Bc=32.
// Static shared memory = 39.25 KiB (< 48 KiB), zero spills, zero WMMA fragment-layout hacks!
__global__ void __launch_bounds__(128, 2)
vision_flash_attn_hmma_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                              const half* __restrict__ V, half* __restrict__ O,
                              const VisionAttnTile* __restrict__ tiles, int num_tiles, float scale) {
    const int tile_idx = blockIdx.x;
    const int h        = blockIdx.y;
    if (tile_idx >= num_tiles) { return; }

    const VisionAttnTile tile = tiles[tile_idx];
    const int warp_id         = threadIdx.x >> 5;
    const int lane_id         = threadIdx.x & 31;
    const int warp_q_start    = tile.q_start + warp_id * 16;

    constexpr int kDim    = 1536; // 16 * 96
    constexpr int kHeadD  = 96;
    constexpr int kPadD   = 104;  // +8 half padding for conflict-free WMMA loads
    constexpr int kBc     = 32;

    __shared__ half kv_smem[kBc][kPadD];        // 6,656 B (holds K, then V; also used initially for Q load)
    __shared__ float s_smem[4][16][kBc];        // 8,192 B (holds S FP32, then P FP16 in first half)
    __shared__ float o_smem[4][16][kHeadD];     // 24,576 B (exact FP32 output accumulator)
    __shared__ float m_smem[4][16];             // 256 B
    __shared__ float l_smem[4][16];             // 256 B
    __shared__ float a_smem[4][16];             // 256 B
    // Total static smem = 40,192 B (39.25 KiB)

    // 1. Load each warp's 16x96 Q tile into 6 WMMA matrix_a fragments (staging via o_smem as half!)
    half* q_stage = reinterpret_cast<half*>(&o_smem[warp_id][0][0]); // 16*96*2 = 3072 B fits in 6144 B
    for (int idx = lane_id; idx < 16 * kHeadD; idx += 32) {
        const int r   = idx / kHeadD;
        const int d   = idx - r * kHeadD;
        const int qr  = warp_q_start + r;
        q_stage[idx]  = (qr < tile.seg_end)
                            ? Q[static_cast<std::size_t>(qr) * kDim + h * kHeadD + d]
                            : __float2half(0.0f);
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[6];
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        wmma::load_matrix_sync(q_frag[ks], q_stage + ks * 16, kHeadD);
    }
    __syncwarp();

    // Zero-initialize o_smem, m_smem, l_smem
    for (int idx = lane_id; idx < 16 * kHeadD; idx += 32) {
        o_smem[warp_id][idx / kHeadD][idx % kHeadD] = 0.0f;
    }
    if (lane_id < 16) {
        m_smem[warp_id][lane_id] = -1.0e30f;
        l_smem[warp_id][lane_id] = 0.0f;
    }
    __syncthreads();

    // 2. FlashAttention-2 outer loop over KV blocks [seg_start, seg_end) in steps of Bc=32
    for (int kv_start = tile.seg_start; kv_start < tile.seg_end; kv_start += kBc) {
        // 2a. Cooperatively load K[kv_start..kv_start+31, h, 0..95] -> kv_smem
        for (int idx = threadIdx.x; idx < kBc * (kHeadD / 4); idx += blockDim.x) {
            const int r  = idx / (kHeadD / 4);
            const int c4 = idx - r * (kHeadD / 4);
            const int kr = kv_start + r;
            uint2 v      = make_uint2(0, 0);
            if (kr < tile.seg_end) {
                v = *reinterpret_cast<const uint2*>(
                    K + static_cast<std::size_t>(kr) * kDim + h * kHeadD + c4 * 4);
            }
            *reinterpret_cast<uint2*>(&kv_smem[r][c4 * 4]) = v;
        }
        __syncthreads();

        // 2b. Compute S = Q_warp [16x96] @ K_smem^T [96x32] using Volta HMMA
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc0, s_acc1;
        wmma::fill_fragment(s_acc0, 0.0f);
        wmma::fill_fragment(s_acc1, 0.0f);
#pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb0, kb1;
            wmma::load_matrix_sync(kb0, &kv_smem[0][ks * 16], kPadD);
            wmma::load_matrix_sync(kb1, &kv_smem[16][ks * 16], kPadD);
            wmma::mma_sync(s_acc0, q_frag[ks], kb0, s_acc0);
            wmma::mma_sync(s_acc1, q_frag[ks], kb1, s_acc1);
        }
        wmma::store_matrix_sync(&s_smem[warp_id][0][0], s_acc0, kBc, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_smem[warp_id][0][16], s_acc1, kBc, wmma::mem_row_major);
        __syncwarp();

        // 2c. Exact FP32 online softmax over each warp's 16 rows (2 lanes per row => 16 cols/lane)
        const int r    = lane_id >> 1;      // 0..15
        const int half_c = (lane_id & 1) * 16; // 0 or 16
        float sv[16];
        float local_max = -1.0e30f;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int kc = kv_start + half_c + c;
            const float val =
                (kc < tile.seg_end) ? (s_smem[warp_id][r][half_c + c] * scale) : -1.0e30f;
            sv[c]     = val;
            local_max = fmaxf(local_max, val);
        }
        const float other_max = __shfl_xor_sync(0xffffffffu, local_max, 1);
        const float row_max   = fmaxf(local_max, other_max);

        const float m_prev = m_smem[warp_id][r];
        const float m_new  = fmaxf(m_prev, row_max);
        const float alpha  = (m_prev > -1.0e20f) ? expf(m_prev - m_new) : 0.0f;

        float local_sum = 0.0f;
        half pv[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int kc = kv_start + half_c + c;
            const float p = (kc < tile.seg_end) ? expf(sv[c] - m_new) : 0.0f;
            local_sum += p;
            pv[c] = __float2half(p);
        }
        const float row_sum = local_sum + __shfl_xor_sync(0xffffffffu, local_sum, 1);

        // Write P (FP16) into first half of s_smem[warp_id] (safe after all threads read sv!)
        __syncwarp();
        half* p_smem = reinterpret_cast<half*>(&s_smem[warp_id][0][0]);
#pragma unroll
        for (int c = 0; c < 16; ++c) { p_smem[r * kBc + half_c + c] = pv[c]; }
        if ((lane_id & 1) == 0) {
            m_smem[warp_id][r] = m_new;
            l_smem[warp_id][r] = l_smem[warp_id][r] * alpha + row_sum;
            a_smem[warp_id][r] = alpha;
        }

        // Wait for all warps to finish reading K from kv_smem before loading V
        __syncthreads();

        // 2d. Cooperatively load V[kv_start..kv_start+31, h, 0..95] -> kv_smem
        for (int idx = threadIdx.x; idx < kBc * (kHeadD / 4); idx += blockDim.x) {
            const int r2 = idx / (kHeadD / 4);
            const int c4 = idx - r2 * (kHeadD / 4);
            const int vr = kv_start + r2;
            uint2 v      = make_uint2(0, 0);
            if (vr < tile.seg_end) {
                v = *reinterpret_cast<const uint2*>(
                    V + static_cast<std::size_t>(vr) * kDim + h * kHeadD + c4 * 4);
            }
            *reinterpret_cast<uint2*>(&kv_smem[r2][c4 * 4]) = v;
        }
        // Rescale o_smem[warp_id] by alpha while waiting / before sync
        for (int idx = lane_id; idx < 16 * kHeadD; idx += 32) {
            const int orow = idx / kHeadD;
            const int ocol = idx - orow * kHeadD;
            o_smem[warp_id][orow][ocol] *= a_smem[warp_id][orow];
        }
        __syncthreads();

        // 2e. Accumulate O += P [16x32] @ V [32x96] via Volta HMMA (6 tiles of 16x16 across D=96)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p0, p1;
        wmma::load_matrix_sync(p0, p_smem, kBc);
        wmma::load_matrix_sync(p1, p_smem + 16, kBc);
#pragma unroll
        for (int ds = 0; ds < 6; ++ds) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
            wmma::load_matrix_sync(o_acc, &o_smem[warp_id][0][ds * 16], kHeadD,
                                   wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb0, vb1;
            wmma::load_matrix_sync(vb0, &kv_smem[0][ds * 16], kPadD);
            wmma::load_matrix_sync(vb1, &kv_smem[16][ds * 16], kPadD);
            wmma::mma_sync(o_acc, p0, vb0, o_acc);
            wmma::mma_sync(o_acc, p1, vb1, o_acc);
            wmma::store_matrix_sync(&o_smem[warp_id][0][ds * 16], o_acc, kHeadD,
                                    wmma::mem_row_major);
        }
        __syncthreads();
    }

    // 3. Finalize O = o_smem / l_smem and store FP16 directly to global O[qr, h, d]
    for (int idx = lane_id; idx < 16 * kHeadD; idx += 32) {
        const int r  = idx / kHeadD;
        const int d  = idx - r * kHeadD;
        const int qr = warp_q_start + r;
        if (qr < tile.seg_end) {
            const float inv_l = (l_smem[warp_id][r] > 0.0f) ? (1.0f / l_smem[warp_id][r]) : 0.0f;
            O[static_cast<std::size_t>(qr) * kDim + h * kHeadD + d] =
                __float2half(o_smem[warp_id][r][d] * inv_l);
        }
    }
}

// Exact FP32 delta + FP32 bias -> FP32 residual (with optional per-row pow2 unscale `row_unscale`)!
__global__ void vision_bias_residual_f32_kernel(float* __restrict__ residual,
                                                const float* __restrict__ delta,
                                                const float* __restrict__ bias,
                                                const float* __restrict__ row_unscale,
                                                int total_elems, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const int r   = idx / cols;
        const int c   = idx - r * cols;
        const float s = (row_unscale != nullptr) ? row_unscale[r] : 1.0f;
        residual[idx] += delta[idx] * s + bias[c];
    }
}

// Exact FP32 -> GELU -> per-row power-of-2 scaled FP16 (gives full 3.4e38 BF16 dynamic range on Volta FP16 HMMA!).
__global__ void vision_fc1_bias_gelu_pow2_f32_to_f16_kernel(const float* __restrict__ in_f32,
                                                            const float* __restrict__ bias,
                                                            half* __restrict__ out_f16,
                                                            float* __restrict__ row_unscale,
                                                            int N, int cols) {
    const int row = blockIdx.x;
    if (row >= N) { return; }
    const float* src = in_f32 + static_cast<std::size_t>(row) * cols;
    half* dst        = out_f16 + static_cast<std::size_t>(row) * cols;

    // Pass 1: find absmax of gelu(src + bias)
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = src[c] + bias[c];
        const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        local_max     = fmaxf(local_max, fabsf(g));
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) { smem[warp] = local_max; }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) { m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off)); }
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();

    const float amax = smem[0];
    float sc = 1.0f, unsc = 1.0f;
    if (amax > 16384.0f && isfinite(amax)) {
        const int shift = ilogbf(amax) - 13; // scale down into [8192, 16384)
        sc   = ldexpf(1.0f, -shift);
        unsc = ldexpf(1.0f, shift);
    }
    if (threadIdx.x == 0) { row_unscale[row] = unsc; }

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = src[c] + bias[c];
        const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        dst[c]        = __float2half(g * sc);
    }
}

__global__ void vision_bias_gelu_kernel(half* __restrict__ x, const float* __restrict__ bias,
                                        int total_elems, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        float v = __half2float(x[idx]);
        if (bias != nullptr) { v += bias[idx % cols]; }
        // Exact Gaussian GELU: 0.5 * v * (1 + erf(v / sqrt(2)))
        const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        x[idx]        = __float2half(g);
    }
}

// Exact 2x2 pixel shuffle matching HF MuseGlimmerVisionModel.pixel_shuffle:
//   hidden_states = hidden_states[shuffle_index]  (each 2x2 spatial block grouped consecutively)
//   return hidden_states.view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)
// So out[m, d * 4 + k] = x[patch_k, d]!
__global__ void vision_pixel_shuffle_2x2_kernel(const half* __restrict__ x, half* __restrict__ out,
                                                int grid_h, int grid_w, int D) {
    const int merged_h = grid_h >> 1;
    const int merged_w = grid_w >> 1;
    const int m        = blockIdx.x;
    if (m >= merged_h * merged_w) { return; }

    const int mh = m / merged_w;
    const int mw = m - mh * merged_w;
    const int p0 = (2 * mh) * grid_w + (2 * mw);
    const int p1 = p0 + 1;
    const int p2 = p0 + grid_w;
    const int p3 = p2 + 1;

    const half* x0 = x + static_cast<std::size_t>(p0) * D;
    const half* x1 = x + static_cast<std::size_t>(p1) * D;
    const half* x2 = x + static_cast<std::size_t>(p2) * D;
    const half* x3 = x + static_cast<std::size_t>(p3) * D;
    half* dst      = out + static_cast<std::size_t>(m) * (D * 4);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d * 4 + 0] = x0[d];
        dst[d * 4 + 1] = x1[d];
        dst[d * 4 + 2] = x2[d];
        dst[d * 4 + 3] = x3[d];
    }
}

// Exact scaleless RMSNorm (`perception_emb_norm`, eps=1e-5) on [N_merged, 6656] FP16.
__global__ void vision_scaleless_rmsnorm_kernel(half* __restrict__ x, int N, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= N) { return; }
    half* xr = x + static_cast<std::size_t>(row) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __half2float(xr[d]);
        sq += v * v;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_down_sync(0xffffffffu, sq, off); }
    if (lane == 0) { smem[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
        if (lane == 0) { smem[0] = rsqrtf(v / static_cast<float>(D) + eps); }
    }
    __syncthreads();
    const float inv_rms = smem[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        xr[d] = __float2half(__half2float(xr[d]) * inv_rms);
    }
}

// Scatter encoded vision embeddings into residual_f32 and recompute layer-0 pre-norm
// with optional exact pow2 activation pre-scale (matching fused_nvfp4_embed_and_prenorm!).
__global__ void scatter_vision_and_prenorm_kernel(const half* __restrict__ vis_embeds,
                                                  const std::int32_t* __restrict__ vis_pos,
                                                  int num_vis, const float* __restrict__ norm_w,
                                                  float eps, bool enable_prescale,
                                                  float* __restrict__ residual_f32,
                                                  half* __restrict__ x_scaled_f16,
                                                  float* __restrict__ inv_sx, int D) {
    const int vi = blockIdx.x;
    if (vi >= num_vis) { return; }
    const int pos    = vis_pos[vi];
    const half* src  = vis_embeds + static_cast<std::size_t>(vi) * D;
    float* res_row   = residual_f32 + static_cast<std::size_t>(pos) * D;
    half* x_row      = x_scaled_f16 + static_cast<std::size_t>(pos) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __half2float(src[d]);
        res_row[d]    = v;
        sq += v * v;
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_down_sync(0xffffffffu, sq, off); }
    if (lane == 0) { smem[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
        if (lane == 0) { smem[0] = rsqrtf(v / static_cast<float>(D) + eps); }
    }
    __syncthreads();
    const float inv_rms = smem[0];

    float sx_val    = 1.0f;
    float inv_sx_v  = 1.0f;
    if (enable_prescale) {
        float local_max = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(res_row[d] * inv_rms * norm_w[d]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0) { smem[warp] = local_max; }
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
            }
            if (lane == 0) { smem[0] = m; }
        }
        __syncthreads();
        const float absmax = smem[0];
        if (absmax > 1.0e-12f && isfinite(absmax)) {
            int p = 13 - ilogbf(absmax);
            if (p < -10) { p = -10; }
            if (p > 14) { p = 14; }
            sx_val   = ldexpf(1.0f, p);
            inv_sx_v = ldexpf(1.0f, -p);
        }
    }

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        x_row[d] = __float2half(res_row[d] * inv_rms * norm_w[d] * sx_val);
    }
    if (threadIdx.x == 0) { inv_sx[pos] = inv_sx_v; }
}

// Helper: Row-major C[M, N] = A[M, K] @ B[N, K]^T via cuBLAS Volta Tensor Cores (FP32 accumulate!)
void gemm_fp16_nt_f32acc(cublasHandle_t cublas, const half* A, const half* B, half* C, int M,
                         int N, int K, cudaStream_t stream) {
    VIS_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    VIS_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F,
                                  K, A, CUDA_R_16F, K, &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// BF16-dynamic-range Volta Tensor Core GEMM: FP16 inputs -> FP32 output (zero FP16 overflow up to 3.4e38!)
void gemm_fp16_nt_f32out(cublasHandle_t cublas, const half* A, const half* B, float* C, int M,
                         int N, int K, cudaStream_t stream) {
    VIS_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    VIS_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F,
                                  K, A, CUDA_R_16F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Build exact HF window_index, reverse_index, cu_window_seqlens, and flipped+1 position_ids.
void build_vision_window_schedule(int grid_h, int grid_w, std::vector<std::int32_t>& window_index,
                                  std::vector<std::int32_t>& reverse_index,
                                  std::vector<std::int32_t>& pos_ids_windowed,
                                  std::vector<VisionAttnTile>& window_tiles,
                                  std::vector<VisionAttnTile>& full_tiles) {
    const int N       = grid_h * grid_w;
    constexpr int kW  = 32; // window_size / patch_size = 448 / 14 = 32
    const int num_wh  = (grid_h + kW - 1) / kW;
    const int num_ww  = (grid_w + kW - 1) / kW;

    window_index.clear();
    window_index.reserve(N);
    std::vector<int> cu_win;
    cu_win.push_back(0);
    for (int wh = 0; wh < num_wh; ++wh) {
        const int h0 = wh * kW;
        const int h1 = std::min(grid_h, h0 + kW);
        for (int ww = 0; ww < num_ww; ++ww) {
            const int w0 = ww * kW;
            const int w1 = std::min(grid_w, w0 + kW);
            for (int h = h0; h < h1; ++h) {
                for (int w = w0; w < w1; ++w) { window_index.push_back(h * grid_w + w); }
            }
            cu_win.push_back(static_cast<int>(window_index.size()));
        }
    }

    reverse_index.assign(N, 0);
    pos_ids_windowed.resize(static_cast<std::size_t>(N) * 2);
    for (int i = 0; i < N; ++i) {
        const int orig         = window_index[i];
        reverse_index[orig]    = i;
        const int h            = orig / grid_w;
        const int w            = orig - h * grid_w;
        // Exact match to HF: position_ids = position_ids.flip(-1) + 1 => (w + 1, h + 1)
        pos_ids_windowed[2 * i + 0] = w + 1;
        pos_ids_windowed[2 * i + 1] = h + 1;
    }

    auto make_tiles = [](const std::vector<int>& cu, std::vector<VisionAttnTile>& out) {
        out.clear();
        for (std::size_t s = 0; s + 1 < cu.size(); ++s) {
            const int a = cu[s];
            const int b = cu[s + 1];
            for (int q = a; q < b; q += 64) { out.push_back(VisionAttnTile{a, b, q}); }
        }
    };
    make_tiles(cu_win, window_tiles);
    make_tiles(std::vector<int>{0, N}, full_tiles);
}

} // namespace

void convert_bf16_to_fp16(const std::uint16_t* src, half* dst, std::size_t n, cudaStream_t stream) {
    if (n == 0) { return; }
    const int blocks = static_cast<int>((n + 255) / 256);
    convert_bf16_to_fp16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
    VIS_CUDA_CHECK(cudaGetLastError());
}

void convert_bf16_to_fp32(const std::uint16_t* src, float* dst, std::size_t n,
                          cudaStream_t stream) {
    if (n == 0) { return; }
    const int blocks = static_cast<int>((n + 255) / 256);
    convert_bf16_to_fp32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
    VIS_CUDA_CHECK(cudaGetLastError());
}

void dequant_mxfp8_to_fp16(const MxFp8Weight& w, half* out_fp16, cudaStream_t stream) {
    const int total4 = w.rows * (w.cols >> 2);
    const int blocks = (total4 + 255) / 256;
    dequant_mxfp8_to_fp16_kernel<<<blocks, 256, 0, stream>>>(w.codes, w.scales, out_fp16, w.rows,
                                                             w.cols);
    VIS_CUDA_CHECK(cudaGetLastError());
}

void run_muse_vision_tower(cublasHandle_t cublas, const VisionTowerWeights& weights,
                           const half* pixel_values_fp16_dev, int grid_h, int grid_w,
                           half* w_fp16_stage, half* out_text_embeds_dev, cudaStream_t stream) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) {
        throw std::invalid_argument("MuseVision requires positive even grid_h and grid_w");
    }

    constexpr int D      = VisionTowerWeights::kHidden;       // 1536
    constexpr int Inter  = VisionTowerWeights::kIntermediate; // 8960
    constexpr int PatchD = VisionTowerWeights::kPatchDim;     // 1176
    constexpr int OutH   = VisionTowerWeights::kOutHidden;    // 6144
    constexpr int ProjH  = VisionTowerWeights::kProjHidden;   // 4096
    constexpr int TextH  = VisionTowerWeights::kTextHidden;   // 6656

    const int N        = grid_h * grid_w;
    const int N_merged = N / 4;

    // Build window permutation & FlashAttention tile schedules on host (microseconds)
    std::vector<std::int32_t> h_win_idx, h_rev_idx, h_pos_ids;
    std::vector<VisionAttnTile> h_win_tiles, h_full_tiles;
    build_vision_window_schedule(grid_h, grid_w, h_win_idx, h_rev_idx, h_pos_ids, h_win_tiles,
                                 h_full_tiles);

    // Ephemeral activation buffers for this image (freed immediately on return; ~42 MiB for 448x448)
    // Keep the 50-layer residual stream d_x and d_x_tmp in FP32 so deep ViT residuals NEVER overflow FP16!
    const std::size_t sz_x_f32   = static_cast<std::size_t>(N) * D * sizeof(float);
    const std::size_t sz_h       = static_cast<std::size_t>(N) * D * sizeof(half);
    const std::size_t sz_qkv     = static_cast<std::size_t>(N) * (3 * D) * sizeof(half);
    const std::size_t sz_q       = sz_h;
    const std::size_t sz_k       = sz_h;
    const std::size_t sz_v       = sz_h;
    // The MLP runs in chunks of at most kMlpRows patches: its FP32/FP16 intermediates were two
    // thirds of the workspace (about 0.9 GiB for a 4,096-token image). Rows are independent, so
    // chunking is exact; images of up to kMlpRows patches run the same GEMM shapes as before.
    constexpr int kMlpRows       = 2048;
    const int mlp_rows           = std::min(N, kMlpRows);
    const bool mlp_chunked       = N > kMlpRows;
    const std::size_t sz_mlp_f32 = static_cast<std::size_t>(mlp_rows) * Inter * sizeof(float);
    const std::size_t sz_mlp_f16 = static_cast<std::size_t>(mlp_rows) * Inter * sizeof(half);
    // Chunked MLP keeps fc2's dequantized weights next to fc1's for the whole layer.
    const std::size_t sz_w2      = mlp_chunked ? static_cast<std::size_t>(D) * Inter * sizeof(half) : 0;
    const std::size_t sz_unsc    = static_cast<std::size_t>(N) * sizeof(float);
    const std::size_t sz_merg    = static_cast<std::size_t>(N_merged) * OutH * sizeof(half);
    const std::size_t sz_a1      = static_cast<std::size_t>(N_merged) * ProjH * sizeof(half);
    const std::size_t sz_a2      = sz_a1;
    const std::size_t sz_idx     = static_cast<std::size_t>(N) * sizeof(std::int32_t);
    const std::size_t sz_pos     = static_cast<std::size_t>(N) * 2 * sizeof(std::int32_t);
    const std::size_t sz_wtile   = h_win_tiles.size() * sizeof(VisionAttnTile);
    const std::size_t sz_ftile   = h_full_tiles.size() * sizeof(VisionAttnTile);

    auto align256 = [](std::size_t x) { return (x + 255ULL) & ~255ULL; };
    const std::size_t off_x     = 0;
    const std::size_t off_xtmp  = align256(off_x + sz_x_f32);
    const std::size_t off_h     = align256(off_xtmp + sz_x_f32);
    const std::size_t off_qkv   = align256(off_h + sz_h);
    const std::size_t off_q     = align256(off_qkv + sz_qkv);
    const std::size_t off_k     = align256(off_q + sz_q);
    const std::size_t off_v     = align256(off_k + sz_k);
    const std::size_t end_attn  = align256(off_v + sz_v);
    const std::size_t off_mlph  = align256(off_qkv + sz_mlp_f32);
    const std::size_t end_mlp   = align256(off_mlph + sz_mlp_f16);
    const std::size_t end_adap  = align256(off_qkv + sz_merg + align256(sz_a1) + sz_a2 + 512);
    const std::size_t off_unsc  = std::max({end_attn, end_mlp, end_adap});
    const std::size_t off_win   = align256(off_unsc + sz_unsc);
    const std::size_t off_rev   = align256(off_win + sz_idx);
    const std::size_t off_pos   = align256(off_rev + sz_idx);
    const std::size_t off_wtile = align256(off_pos + sz_pos);
    const std::size_t off_ftile = align256(off_wtile + sz_wtile);
    const std::size_t off_w2    = align256(off_ftile + sz_ftile);
    const std::size_t total_ws  = align256(off_w2 + sz_w2);

    std::uint8_t* ws = nullptr;
    VIS_CUDA_CHECK(cudaMalloc(&ws, total_ws));
    struct WsGuard {
        std::uint8_t* ptr;
        ~WsGuard() {
            if (ptr) cudaFree(ptr);
        }
    } guard{ws};

    float* d_x       = reinterpret_cast<float*>(ws + off_x);
    float* d_xtmp    = reinterpret_cast<float*>(ws + off_xtmp);
    half* d_h        = reinterpret_cast<half*>(ws + off_h);
    half* d_qkv      = reinterpret_cast<half*>(ws + off_qkv);
    half* d_q        = reinterpret_cast<half*>(ws + off_q);
    half* d_k        = reinterpret_cast<half*>(ws + off_k);
    half* d_v        = reinterpret_cast<half*>(ws + off_v);
    float* d_mlp_f32 = reinterpret_cast<float*>(ws + off_qkv); // aliased!
    half* d_mlp      = reinterpret_cast<half*>(ws + off_mlph); // aliased!
    float* d_unsc    = reinterpret_cast<float*>(ws + off_unsc);
    half* d_merg     = reinterpret_cast<half*>(ws + off_qkv); // aliased!
    half* d_a1       = reinterpret_cast<half*>(ws + align256(off_qkv + sz_merg));
    half* d_a2       = reinterpret_cast<half*>(ws + align256(off_qkv + sz_merg + align256(sz_a1)));

    std::int32_t* d_win_idx    = reinterpret_cast<std::int32_t*>(ws + off_win);
    std::int32_t* d_rev_idx    = reinterpret_cast<std::int32_t*>(ws + off_rev);
    std::int32_t* d_pos_ids    = reinterpret_cast<std::int32_t*>(ws + off_pos);
    VisionAttnTile* d_win_tile = reinterpret_cast<VisionAttnTile*>(ws + off_wtile);
    VisionAttnTile* d_ful_tile = reinterpret_cast<VisionAttnTile*>(ws + off_ftile);

    VIS_CUDA_CHECK(cudaMemcpyAsync(d_win_idx, h_win_idx.data(), sz_idx, cudaMemcpyHostToDevice, stream));
    VIS_CUDA_CHECK(cudaMemcpyAsync(d_rev_idx, h_rev_idx.data(), sz_idx, cudaMemcpyHostToDevice, stream));
    VIS_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids, h_pos_ids.data(), sz_pos, cudaMemcpyHostToDevice, stream));
    VIS_CUDA_CHECK(
        cudaMemcpyAsync(d_win_tile, h_win_tiles.data(), sz_wtile, cudaMemcpyHostToDevice, stream));
    VIS_CUDA_CHECK(
        cudaMemcpyAsync(d_ful_tile, h_full_tiles.data(), sz_ftile, cudaMemcpyHostToDevice, stream));

    const bool dbg = (std::getenv("MUSE_VISION_DEBUG") != nullptr);
    auto dbg_f16 = [&](const char* tag, const half* ptr, std::size_t n) {
        if (!dbg) return;
        VIS_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<half> hbuf(std::min<std::size_t>(n, 65536));
        VIS_CUDA_CHECK(cudaMemcpy(hbuf.data(), ptr, hbuf.size() * sizeof(half), cudaMemcpyDeviceToHost));
        double sq = 0.0; float amax = 0.0f; int nans = 0, infs = 0;
        for (half hv : hbuf) {
            float v = __half2float(hv);
            if (std::isnan(v)) ++nans;
            else if (std::isinf(v)) ++infs;
            else { sq += double(v) * v; amax = std::max(amax, std::fabs(v)); }
        }
        std::fprintf(stderr, "[VISDBG] %-14s rms=%.4f max=%.4f nan=%d inf=%d\n",
                     tag, std::sqrt(sq / std::max<std::size_t>(1, hbuf.size())), amax, nans, infs);
    };
    auto dbg_f32 = [&](const char* tag, const float* ptr, std::size_t n) {
        if (!dbg) return;
        VIS_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> hbuf(std::min<std::size_t>(n, 65536));
        VIS_CUDA_CHECK(cudaMemcpy(hbuf.data(), ptr, hbuf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double sq = 0.0; float amax = 0.0f; int nans = 0, infs = 0;
        for (float v : hbuf) {
            if (std::isnan(v)) ++nans;
            else if (std::isinf(v)) ++infs;
            else { sq += double(v) * v; amax = std::max(amax, std::fabs(v)); }
        }
        std::fprintf(stderr, "[VISDBG] %-14s rms=%.4f max=%.4f nan=%d inf=%d\n",
                     tag, std::sqrt(sq / std::max<std::size_t>(1, hbuf.size())), amax, nans, infs);
    };

    // 1. Patch embedding: d_h = pixel_values[N, 1176] @ patch_embed[1536, 1176]^T
    gemm_fp16_nt_f32acc(cublas, pixel_values_fp16_dev, weights.patch_embed, d_h, N, D, PatchD,
                        stream);
    dbg_f16("patch_embed", d_h, static_cast<std::size_t>(N) * D);

    // 2. Bilinear position table interpolation add
    vision_add_pos_embed_kernel<<<N, 256, 0, stream>>>(d_h, weights.position_table, grid_h, grid_w,
                                                       D);
    VIS_CUDA_CHECK(cudaGetLastError());
    dbg_f16("pos_embed", d_h, static_cast<std::size_t>(N) * D);

    // 3. ln_pre -> FP32 d_xtmp, then window-permute d_xtmp -> FP32 d_x
    vision_layernorm_1536_kernel<half, float><<<N, 256, 0, stream>>>(
        d_h, weights.ln_pre_w, weights.ln_pre_b, d_xtmp, N, VisionTowerWeights::kLnEps);
    vision_permute_rows_kernel<float><<<N, 256, 0, stream>>>(d_xtmp, d_x, d_win_idx, N, D);
    VIS_CUDA_CHECK(cudaGetLastError());
    dbg_f32("ln_pre_f32", d_x, static_cast<std::size_t>(N) * D);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(VisionTowerWeights::kHeadDim));

    // 4. 50 Vision Encoder Layers on Volta Tensor Cores (FP32 residual stream + FP32 GEMM acc)!
    for (int l = 0; l < VisionTowerWeights::kLayers; ++l) {
        const auto& lw = weights.layers[l];

        // 4a. norm1(x_f32) -> FP16 d_h
        vision_layernorm_1536_kernel<float, half><<<N, 256, 0, stream>>>(
            d_x, lw.norm1_w, lw.norm1_b, d_h, N, VisionTowerWeights::kLnEps);

        // 4b. MXFP8 QKV projection: [N, 1536] @ [4608, 1536]^T -> d_qkv
        dequant_mxfp8_to_fp16(lw.qkv, w_fp16_stage, stream);
        gemm_fp16_nt_f32acc(cublas, d_h, w_fp16_stage, d_qkv, N, 3 * D, D, stream);
        if (l == 0) { dbg_f16("L0_qkv", d_qkv, static_cast<std::size_t>(N) * 3 * D); }

        // 4c. Fused QKV bias + split + 2D axial RoPE
        vision_qkv_bias_rope_split_kernel<<<N, 256, 0, stream>>>(
            d_qkv, lw.qkv_bias, d_pos_ids, d_q, d_k, d_v, N, VisionTowerWeights::kRopeTheta);

        // 4d. Bidirectional FlashAttention-2 (window or full) -> d_h
        const VisionAttnTile* tiles_ptr = lw.is_full_attention ? d_ful_tile : d_win_tile;
        const int num_tiles = static_cast<int>(lw.is_full_attention ? h_full_tiles.size()
                                                                    : h_win_tiles.size());
        dim3 attn_grid(num_tiles, VisionTowerWeights::kHeads);
        vision_flash_attn_hmma_kernel<<<attn_grid, 128, 0, stream>>>(d_q, d_k, d_v, d_h, tiles_ptr,
                                                                     num_tiles, attn_scale);
        if (l == 0) { dbg_f16("L0_attn", d_h, static_cast<std::size_t>(N) * D); }

        // 4e. MXFP8 Output projection: [N, 1536] @ [1536, 1536]^T -> FP32 d_xtmp, then + bias + FP32 residual!
        dequant_mxfp8_to_fp16(lw.out_proj, w_fp16_stage, stream);
        gemm_fp16_nt_f32out(cublas, d_h, w_fp16_stage, d_xtmp, N, D, D, stream);
        {
            const int tot = N * D;
            vision_bias_residual_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                d_x, d_xtmp, lw.out_bias, nullptr, tot, D);
        }

        // 4f. norm2(x_f32) -> FP16 d_h
        vision_layernorm_1536_kernel<float, half><<<N, 256, 0, stream>>>(
            d_x, lw.norm2_w, lw.norm2_b, d_h, N, VisionTowerWeights::kLnEps);

        // 4g. NVFP4 MLP fc1: [N, 1536] @ [8960, 1536]^T -> FP32 d_mlp_f32 + bias + exact GELU + pow2 FP16 scale!
        nvfp4_dequant_qpn64_to_fp16(lw.fc1, w_fp16_stage, /*row_step=*/1, /*tile_begin=*/0, Inter,
                                    stream);
        if (!mlp_chunked) {
            gemm_fp16_nt_f32out(cublas, d_h, w_fp16_stage, d_mlp_f32, N, Inter, D, stream);
            vision_fc1_bias_gelu_pow2_f32_to_f16_kernel<<<N, 256, 0, stream>>>(
                d_mlp_f32, lw.fc1_bias, d_mlp, d_unsc, N, Inter);
            if (l == 0) { dbg_f16("L0_mlp_h", d_mlp, static_cast<std::size_t>(N) * Inter); }

            // 4h. MXFP8 MLP fc2: [N, 8960] @ [1536, 8960]^T -> FP32 d_xtmp + unscale + bias + FP32 residual!
            dequant_mxfp8_to_fp16(lw.fc2, w_fp16_stage, stream);
            gemm_fp16_nt_f32out(cublas, d_mlp, w_fp16_stage, d_xtmp, N, D, Inter, stream);
        } else {
            half* w2 = reinterpret_cast<half*>(ws + off_w2);
            dequant_mxfp8_to_fp16(lw.fc2, w2, stream);
            for (int r0 = 0; r0 < N; r0 += kMlpRows) {
                const int rn = std::min(kMlpRows, N - r0);
                gemm_fp16_nt_f32out(cublas, d_h + static_cast<std::size_t>(r0) * D, w_fp16_stage,
                                    d_mlp_f32, rn, Inter, D, stream);
                vision_fc1_bias_gelu_pow2_f32_to_f16_kernel<<<rn, 256, 0, stream>>>(
                    d_mlp_f32, lw.fc1_bias, d_mlp, d_unsc + r0, rn, Inter);
                gemm_fp16_nt_f32out(cublas, d_mlp, w2, d_xtmp + static_cast<std::size_t>(r0) * D, rn, D,
                                    Inter, stream);
            }
        }
        {
            const int tot = N * D;
            vision_bias_residual_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                d_x, d_xtmp, lw.fc2_bias, d_unsc, tot, D);
        }
        if (l == 0 || l == 10 || l == 25 || l == 49) {
            char tag[32];
            std::snprintf(tag, sizeof(tag), "L%d_res_f32", l);
            dbg_f32(tag, d_x, static_cast<std::size_t>(N) * D);
        }
    }

    // 5. Un-permute window order: FP32 d_x -> FP32 d_xtmp
    vision_permute_rows_kernel<float><<<N, 256, 0, stream>>>(d_x, d_xtmp, d_rev_idx, N, D);

    // 6. ln_post: FP32 d_xtmp -> FP16 d_h
    vision_layernorm_1536_kernel<float, half><<<N, 256, 0, stream>>>(
        d_xtmp, weights.ln_post_w, weights.ln_post_b, d_h, N, VisionTowerWeights::kLnEps);
    dbg_f16("ln_post", d_h, static_cast<std::size_t>(N) * D);

    // 7. 2x2 Pixel Shuffle (with exact HF permute(0, 2, 1)): d_h [N, 1536] -> d_merg [N/4, 6144]
    vision_pixel_shuffle_2x2_kernel<<<N_merged, 256, 0, stream>>>(d_h, d_merg, grid_h, grid_w, D);

    // 8. Vision Adapter: gelu(fc2(gelu(fc1(d_merg))))
    gemm_fp16_nt_f32acc(cublas, d_merg, weights.adapter_fc1, d_a1, N_merged, ProjH, OutH, stream);
    {
        const int tot = N_merged * ProjH;
        vision_bias_gelu_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_a1, nullptr, tot, ProjH);
    }
    gemm_fp16_nt_f32acc(cublas, d_a1, weights.adapter_fc2, d_a2, N_merged, ProjH, ProjH, stream);
    {
        const int tot = N_merged * ProjH;
        vision_bias_gelu_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_a2, nullptr, tot, ProjH);
    }
    dbg_f16("adapter_out", d_a2, static_cast<std::size_t>(N_merged) * ProjH);

    // 9. Vision Projection [N/4, 4096] -> [N/4, 6656] + perception_emb_norm (scaleless RMSNorm)
    gemm_fp16_nt_f32acc(cublas, d_a2, weights.projection, out_text_embeds_dev, N_merged, TextH,
                        ProjH, stream);
    vision_scaleless_rmsnorm_kernel<<<N_merged, 256, 0, stream>>>(
        out_text_embeds_dev, N_merged, TextH, VisionTowerWeights::kLnEps);
    VIS_CUDA_CHECK(cudaGetLastError());
    dbg_f16("final_vis", out_text_embeds_dev, static_cast<std::size_t>(N_merged) * TextH);

    // Synchronize before freeing ephemeral workspace `ws`
    VIS_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void scatter_vision_embeddings_and_prenorm(const half* vis_embeds_dev,
                                           const std::int32_t* vis_pos_dev, int num_vis,
                                           const float* layer0_input_norm, float rms_eps,
                                           bool enable_prescale, float* residual_f32,
                                           half* x_scaled_f16, float* inv_sx, int hidden,
                                           cudaStream_t stream) {
    if (num_vis <= 0) { return; }
    scatter_vision_and_prenorm_kernel<<<num_vis, 256, 0, stream>>>(
        vis_embeds_dev, vis_pos_dev, num_vis, layer0_input_norm, rms_eps, enable_prescale,
        residual_f32, x_scaled_f16, inv_sx, hidden);
    VIS_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::muse_glimmer
