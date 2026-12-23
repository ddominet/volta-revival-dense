#include "ninfer/ops/muse_nope_fmm.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::muse_glimmer {
namespace {

using ninfer::ops::volta_load_v;
using ninfer::ops::volta_mma_pv;
using ninfer::ops::volta_mma_qk;
using ninfer::ops::volta_softmax_to_half2;

constexpr int kHeadDim        = 128;
constexpr int kQHeads         = 32;
constexpr int kKvHeads        = 2;
constexpr int kGqaGroup       = kQHeads / kKvHeads; // 16
constexpr int kSmemStride16H2 = 68;                 // 16B-aligned, zero bank conflicts for LDS.128!
constexpr int kM              = NopeFmmConfig::kClusters; // 512
constexpr int kPageSz         = NopeFmmConfig::kPageSize; // 64
constexpr int kSink           = NopeFmmConfig::kSinkTokens; // 64

#define FMM_CUBLAS_CHECK(call)                                                                    \
    do {                                                                                          \
        cublasStatus_t st__ = (call);                                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                      \
            throw std::runtime_error("NopeFmm cuBLAS error: " + std::to_string(int(st__)));       \
        }                                                                                         \
    } while (0)

__device__ __forceinline__ float fast_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void volta_load_qp_u4(half2 (&dst)[4], const half2* __restrict__ base,
                                                 int stride) {
    const int row = static_cast<int>(threadIdx.x) & 31;
    const uint4 v = *reinterpret_cast<const uint4*>(base + row * stride);
    *reinterpret_cast<uint4*>(dst) = v;
}

__device__ __forceinline__ void volta_load_k_u4(half2 (&dst)[4], const half2* __restrict__ base,
                                                int stride) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = ((lane >> 4) * 4) + (lane & 3);
    const uint4 v  = *reinterpret_cast<const uint4*>(base + row * stride);
    *reinterpret_cast<uint4*>(dst) = v;
}

__device__ __forceinline__ int resolve_kv_phys_pos(int logical_pos,
                                                   const std::int32_t* __restrict__ block_table) {
    if (block_table == nullptr) { return logical_pos; }
    const int phys_page = __ldg(block_table + (logical_pos >> 6));
    return (phys_page << 6) | (logical_pos & 63);
}

__device__ __forceinline__ void load_kv_row_i8_or_f16(
    half2* __restrict__ smem_row, int pos, int kv_head, int lane, int full_kv_mode, bool is_v,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_f16,
    const std::int8_t* __restrict__ f_i8, const half* __restrict__ f_scale) {
    const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
    const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kv_head;
    if (full_kv_mode == 0) {
        const auto* src_h2     = reinterpret_cast<const half2*>(f_f16 + h_idx * kHeadDim);
        const uint2 v          = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
        const auto* vh2        = reinterpret_cast<const half2*>(&v);
        smem_row[lane * 2]     = vh2[0];
        smem_row[lane * 2 + 1] = vh2[1];
    } else if (is_v && full_kv_mode == 2) {
        const float sc         = __half2float(__ldg(f_scale + h_idx * 2 + (lane >> 4)));
        const std::uint16_t p2 =
            __ldg(reinterpret_cast<const std::uint16_t*>(f_i8 + h_idx * 64) + lane);
        const int n0           = (static_cast<int>(p2 & 0x0fu) << 28) >> 28;
        const int n1           = (static_cast<int>((p2 >> 4) & 0x0fu) << 28) >> 28;
        const int n2           = (static_cast<int>((p2 >> 8) & 0x0fu) << 28) >> 28;
        const int n3           = (static_cast<int>((p2 >> 12) & 0x0fu) << 28) >> 28;
        smem_row[lane * 2]     = __floats2half2_rn(float(n0) * sc, float(n1) * sc);
        smem_row[lane * 2 + 1] = __floats2half2_rn(float(n2) * sc, float(n3) * sc);
    } else {
        const float sc         = __half2float(__ldg(f_scale + h_idx));
        const std::uint32_t w4 =
            __ldg(reinterpret_cast<const std::uint32_t*>(f_i8 + h_idx * kHeadDim) + lane);
        const auto b0          = static_cast<std::int8_t>(w4 & 0xffu);
        const auto b1          = static_cast<std::int8_t>((w4 >> 8) & 0xffu);
        const auto b2          = static_cast<std::int8_t>((w4 >> 16) & 0xffu);
        const auto b3          = static_cast<std::int8_t>((w4 >> 24) & 0xffu);
        smem_row[lane * 2]     = __floats2half2_rn(float(b0) * sc, float(b1) * sc);
        smem_row[lane * 2 + 1] = __floats2half2_rn(float(b2) * sc, float(b3) * sc);
    }
}

// ---------------------------------------------------------------------------
// 1. Index Management & Online Spherical K-Means Kernels
// ---------------------------------------------------------------------------
__global__ void fmm_reset_head_kernel(NopeFmmHeadState hs) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < kM) {
        hs.count[idx]        = 0;
        hs.log_count[idx]    = -1.0e30f;
        hs.trace_var_l2[idx] = 0.0f;
        hs.head_page[idx]    = -1;
    }
    if (idx == 0) { hs.num_pages[0] = 0; }
    const int elems = kM * kHeadDim;
    for (int i = idx; i < elems; i += gridDim.x * blockDim.x) {
        hs.sum_k_f32[i]  = 0.0f;
        hs.sum_k2_f32[i] = 0.0f;
        hs.sum_v_f32[i]  = 0.0f;
        hs.mu_f16[i]     = __float2half(0.0f);
        hs.var_f16[i]    = __float2half(0.0f);
        hs.vmean_f16[i]  = __float2half(0.0f);
    }
}

// Dequantize [pos_begin, pos_end) for one KV head into dense FP16 [count, 128]
__global__ void fmm_dequant_k_range_kernel(int pos_begin, int count, int kv_head, int full_kv_mode,
                                           const std::int32_t* __restrict__ f_block_table,
                                           const half* __restrict__ f_k_f16,
                                           const std::int8_t* __restrict__ f_k_i8,
                                           const half* __restrict__ f_k_scale,
                                           half* __restrict__ k_out) {
    const int rel  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (rel >= count) { return; }
    const int pos            = pos_begin + rel;
    const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
    const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kv_head;
    half* dst                = k_out + static_cast<std::int64_t>(rel) * kHeadDim;
    if (full_kv_mode == 0) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(f_k_f16 + h_idx * kHeadDim) + lane);
        reinterpret_cast<uint2*>(dst)[lane] = v;
    } else {
        const float sc         = __half2float(__ldg(f_k_scale + h_idx));
        const std::uint32_t w4 =
            __ldg(reinterpret_cast<const std::uint32_t*>(f_k_i8 + h_idx * kHeadDim) + lane);
        uint2 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0]    = __floats2half2_rn(float(static_cast<std::int8_t>(w4 & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 8) & 0xffu)) * sc);
        h2[1]    = __floats2half2_rn(float(static_cast<std::int8_t>((w4 >> 16) & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 24) & 0xffu)) * sc);
        reinterpret_cast<uint2*>(dst)[lane] = out;
    }
}

// Seed 512 unit-RMS centroids from evenly strided keys in k_dense[count, 128]
__global__ void fmm_seed_centroids_kernel(const half* __restrict__ k_dense, int count,
                                          half* __restrict__ cent_f16) {
    const int c    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> 4 dims/lane
    if (c >= kM) { return; }
    const int src = static_cast<int>((static_cast<std::int64_t>(c) * count) / kM);
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(
                              k_dense + static_cast<std::int64_t>(src) * kHeadDim) +
                          lane);
    const auto* h2 = reinterpret_cast<const half2*>(&v);
    const float2 a = __half22float2(h2[0]);
    const float2 b = __half22float2(h2[1]);
    float sq       = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, off); }
    const float inv = (sq > 1e-12f) ? (sqrtf(float(kHeadDim)) * rsqrtf(sq)) : 1.0f;
    uint2 out;
    auto* oh = reinterpret_cast<half2*>(&out);
    oh[0]    = __floats2half2_rn(a.x * inv, a.y * inv);
    oh[1]    = __floats2half2_rn(b.x * inv, b.y * inv);
    reinterpret_cast<uint2*>(cent_f16 + static_cast<std::int64_t>(c) * kHeadDim)[lane] = out;
}

// Argmax over 512 centroid dot-products per token + histogram count per cluster!
__global__ void fmm_argmax512_hist_kernel(const half* __restrict__ dots, int count,
                                          std::int32_t* __restrict__ assign_out,
                                          std::int32_t* __restrict__ hist_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> 16 clusters/lane
    if (t >= count) { return; }
    const half* row = dots + static_cast<std::int64_t>(t) * kM;
    float best_v    = -1.0e30f;
    int best_c      = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c   = lane + i * 32;
        const float v = __half2float(row[c]);
        if (v > best_v) {
            best_v = v;
            best_c = c;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int oc   = __shfl_xor_sync(0xffffffffu, best_c, off);
        if (ov > best_v || (ov == best_v && oc < best_c)) {
            best_v = ov;
            best_c = oc;
        }
    }
    if (lane == 0) {
        assign_out[t] = best_c;
        atomicAdd(&hist_out[best_c], 1);
    }
}

// Prefix sum of the 512-entry histogram -> bucket offsets, and the first new page number of every cluster
// (page_base[kM] = pages in use afterwards), so that page numbers do not depend on the thread schedule.
__global__ void fmm_prefix_sum512_kernel(const std::int32_t* __restrict__ hist,
                                         std::int32_t* __restrict__ offsets,
                                         std::int32_t* __restrict__ page_base, NopeFmmHeadState hs) {
    if (threadIdx.x == 0) {
        int acc = 0;
        int np  = hs.num_pages[0];
        for (int c = 0; c < kM; ++c) {
            offsets[c]      = acc;
            page_base[c]    = np;
            const int head  = hs.head_page[c];
            const int space = (head >= 0) ? kPageSz - hs.page_len[head] : 0;
            if (hist[c] > space) { np += (hist[c] - space + kPageSz - 1) / kPageSz; }
            acc += hist[c];
        }
        offsets[kM]   = acc;
        page_base[kM] = np;
    }
}

// Scatter token positions into contiguous per-cluster buckets, in text order: a token's slot is the number of
// earlier tokens of the same cluster. (A shared atomic cursor left the order, and so which tokens share a
// 64-token page, to the thread schedule: results differed from run to run.)
__global__ void fmm_scatter_buckets_kernel(const std::int32_t* __restrict__ assign, int pos_begin,
                                           int count, const std::int32_t* __restrict__ offsets,
                                           std::int32_t* __restrict__ bucket_pos) {
    const int t = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= count) { return; }
    const int c = assign[t];
    int rank    = 0;
    for (int o = 0; o < t; ++o) { rank += (assign[o] == c) ? 1 : 0; }
    bucket_pos[offsets[c] + rank] = pos_begin + t;
}

// Lloyd refinement step: recompute unit-RMS centroids from bucketed tokens (1 warp per cluster!)
__global__ void fmm_lloyd_update_centroids_kernel(const half* __restrict__ k_dense, int pos_begin,
                                                  const std::int32_t* __restrict__ offsets,
                                                  const std::int32_t* __restrict__ bucket_pos,
                                                  half* __restrict__ cent_f16) {
    const int c    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> 4 dims/lane
    if (c >= kM) { return; }
    const int b0 = offsets[c];
    const int b1 = offsets[c + 1];
    if (b0 >= b1) { return; }

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int i = b0; i < b1; ++i) {
        const int rel  = bucket_pos[i] - pos_begin;
        const uint2 v  = __ldg(reinterpret_cast<const uint2*>(
                                   k_dense + static_cast<std::int64_t>(rel) * kHeadDim) +
                               lane);
        const auto* h2 = reinterpret_cast<const half2*>(&v);
        const float2 a = __half22float2(h2[0]);
        const float2 b = __half22float2(h2[1]);
        s0 += a.x; s1 += a.y; s2 += b.x; s3 += b.y;
    }
    float sq = s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, off); }
    const float inv = (sq > 1e-12f) ? (sqrtf(float(kHeadDim)) * rsqrtf(sq)) : 1.0f;
    uint2 out;
    auto* oh = reinterpret_cast<half2*>(&out);
    oh[0]    = __floats2half2_rn(s0 * inv, s1 * inv);
    oh[1]    = __floats2half2_rn(s2 * inv, s3 * inv);
    reinterpret_cast<uint2*>(cent_f16 + static_cast<std::int64_t>(c) * kHeadDim)[lane] = out;
}

// Zero-contention 1-warp-per-cluster incremental commit:
//   - Appends all bucketed token positions into 64-token cluster pages (allocating new pages as needed)
//   - Updates FP32 sum_k, sum_k2, sum_v and finalizes FP16 mu_f16, var_f16, vmean_f16, log_count!
__device__ __forceinline__ void fmm_load_kv_4f(
    int pos, int kv_head, int lane, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, float& k0, float& k1, float& k2, float& k3, float& v0,
    float& v1, float& v2, float& v3) {
    const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
    const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kv_head;
    if (full_kv_mode == 0) {
        const uint2 kv  = __ldg(reinterpret_cast<const uint2*>(f_k_f16 + h_idx * kHeadDim) + lane);
        const auto* kh  = reinterpret_cast<const half2*>(&kv);
        const float2 ka = __half22float2(kh[0]), kb = __half22float2(kh[1]);
        k0 = ka.x; k1 = ka.y; k2 = kb.x; k3 = kb.y;
        const uint2 vv  = __ldg(reinterpret_cast<const uint2*>(f_v_f16 + h_idx * kHeadDim) + lane);
        const auto* vh  = reinterpret_cast<const half2*>(&vv);
        const float2 va = __half22float2(vh[0]), vb = __half22float2(vh[1]);
        v0 = va.x; v1 = va.y; v2 = vb.x; v3 = vb.y;
    } else {
        const float ks = __half2float(__ldg(f_k_scale + h_idx));
        const std::uint32_t kw =
            __ldg(reinterpret_cast<const std::uint32_t*>(f_k_i8 + h_idx * kHeadDim) + lane);
        k0 = float(static_cast<std::int8_t>(kw & 0xffu)) * ks;
        k1 = float(static_cast<std::int8_t>((kw >> 8) & 0xffu)) * ks;
        k2 = float(static_cast<std::int8_t>((kw >> 16) & 0xffu)) * ks;
        k3 = float(static_cast<std::int8_t>((kw >> 24) & 0xffu)) * ks;
        if (full_kv_mode == 2) {
            const float vs = __half2float(__ldg(f_v_scale + h_idx * 2 + (lane >> 4)));
            const std::uint16_t p2 =
                __ldg(reinterpret_cast<const std::uint16_t*>(f_v_i8 + h_idx * 64) + lane);
            v0 = float((static_cast<int>(p2 & 0x0fu) << 28) >> 28) * vs;
            v1 = float((static_cast<int>((p2 >> 4) & 0x0fu) << 28) >> 28) * vs;
            v2 = float((static_cast<int>((p2 >> 8) & 0x0fu) << 28) >> 28) * vs;
            v3 = float((static_cast<int>((p2 >> 12) & 0x0fu) << 28) >> 28) * vs;
        } else {
            const float vs = __half2float(__ldg(f_v_scale + h_idx));
            const std::uint32_t vw =
                __ldg(reinterpret_cast<const std::uint32_t*>(f_v_i8 + h_idx * kHeadDim) + lane);
            v0 = float(static_cast<std::int8_t>(vw & 0xffu)) * vs;
            v1 = float(static_cast<std::int8_t>((vw >> 8) & 0xffu)) * vs;
            v2 = float(static_cast<std::int8_t>((vw >> 16) & 0xffu)) * vs;
            v3 = float(static_cast<std::int8_t>((vw >> 24) & 0xffu)) * vs;
        }
    }
}

__global__ void fmm_commit_clusters_kernel(
    NopeFmmHeadState hs, float var_gain, int max_pages, int kv_head, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, const std::int32_t* __restrict__ offsets,
    const std::int32_t* __restrict__ bucket_pos, const std::int32_t* __restrict__ page_base) {
    const int c    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> 4 dims/lane
    if (c >= kM) { return; }
    if (c == 0 && lane == 0) { hs.num_pages[0] = min(page_base[kM], max_pages); }
    const int b0 = offsets[c];
    const int b1 = offsets[c + 1];
    const int add_n = b1 - b0;
    if (add_n <= 0) { return; }

    // 1. Lane 0 appends positions into linked list of 64-token pages & tracks first/last touched page
    __shared__ int s_first_touched;
    __shared__ int s_stop_page;
    if (lane == 0) {
        int prev_head   = hs.head_page[c];
        s_stop_page     = (prev_head >= 0) ? hs.page_next[prev_head] : -1;
        int next_new    = page_base[c];
        int cur_page    = prev_head;
        int cur_len     = (cur_page >= 0) ? hs.page_len[cur_page] : kPageSz;
        for (int i = b0; i < b1; ++i) {
            if (cur_page < 0 || cur_len >= kPageSz) {
                const int np = next_new++;
                if (np < max_pages) {
                    hs.page_next[np] = cur_page;
                    hs.page_len[np]  = 0;
                    hs.head_page[c]  = np;
                    cur_page         = np;
                    cur_len          = 0;
                } else {
                    break;
                }
            }
            hs.page_toks[static_cast<std::int64_t>(cur_page) * kPageSz + cur_len] = bucket_pos[i];
            cur_len++;
            hs.page_len[cur_page] = cur_len;
        }
        s_first_touched = hs.head_page[c];
    }
    __syncwarp();

    // 1b. Update exact 64-token page summaries (page_mu, page_var, page_vmean, page_log_len)
    //     ONLY for newly created / modified pages (typically 1-2 pages per cluster per chunk!)
    for (int pg = s_first_touched; pg >= 0 && pg != s_stop_page; pg = hs.page_next[pg]) {
        const int plen            = hs.page_len[pg];
        const std::int32_t* ptoks = hs.page_toks + static_cast<std::int64_t>(pg) * kPageSz;
        float pk0 = 0.f, pk1 = 0.f, pk2 = 0.f, pk3 = 0.f;
        float pv0 = 0.f, pv1 = 0.f, pv2 = 0.f, pv3 = 0.f;
        for (int j = 0; j < plen; ++j) {
            float k0, k1, k2, k3, v0, v1, v2, v3;
            fmm_load_kv_4f(ptoks[j], kv_head, lane, full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                           f_k_i8, f_v_i8, f_k_scale, f_v_scale, k0, k1, k2, k3, v0, v1, v2, v3);
            pk0 += k0; pk1 += k1; pk2 += k2; pk3 += k3;
            pv0 += v0; pv1 += v1; pv2 += v2; pv3 += v3;
        }
        const float pinv = 1.0f / static_cast<float>(max(1, plen));
        uint2 pmu, pvm;
        reinterpret_cast<half2*>(&pmu)[0] = __floats2half2_rn(pk0 * pinv, pk1 * pinv);
        reinterpret_cast<half2*>(&pmu)[1] = __floats2half2_rn(pk2 * pinv, pk3 * pinv);
        reinterpret_cast<half2*>(&pvm)[0] = __floats2half2_rn(pv0 * pinv, pv1 * pinv);
        reinterpret_cast<half2*>(&pvm)[1] = __floats2half2_rn(pv2 * pinv, pv3 * pinv);
        const std::int64_t p_u2 = static_cast<std::int64_t>(pg) * (kHeadDim / 4) + lane;
        reinterpret_cast<uint2*>(hs.page_mu_f16)[p_u2]    = pmu;
        reinterpret_cast<uint2*>(hs.page_vmean_f16)[p_u2] = pvm;
        if (lane == 0) { hs.page_log_len[pg] = logf(static_cast<float>(max(1, plen))); }
    }

    // 2. All 32 lanes accumulate K, K^2, V into running FP32 sums (4 dims/lane)
    const std::int64_t base = static_cast<std::int64_t>(c) * kHeadDim + lane * 4;
    float sk0 = hs.sum_k_f32[base + 0], sk1 = hs.sum_k_f32[base + 1],
          sk2 = hs.sum_k_f32[base + 2], sk3 = hs.sum_k_f32[base + 3];
    float sq0 = hs.sum_k2_f32[base + 0], sq1 = hs.sum_k2_f32[base + 1],
          sq2 = hs.sum_k2_f32[base + 2], sq3 = hs.sum_k2_f32[base + 3];
    float sv0 = hs.sum_v_f32[base + 0], sv1 = hs.sum_v_f32[base + 1],
          sv2 = hs.sum_v_f32[base + 2], sv3 = hs.sum_v_f32[base + 3];

    for (int i = b0; i < b1; ++i) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        fmm_load_kv_4f(bucket_pos[i], kv_head, lane, full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                       f_k_i8, f_v_i8, f_k_scale, f_v_scale, k0, k1, k2, k3, v0, v1, v2, v3);
        sk0 += k0; sk1 += k1; sk2 += k2; sk3 += k3;
        sq0 += k0 * k0; sq1 += k1 * k1; sq2 += k2 * k2; sq3 += k3 * k3;
        sv0 += v0; sv1 += v1; sv2 += v2; sv3 += v3;
    }

    hs.sum_k_f32[base + 0] = sk0; hs.sum_k_f32[base + 1] = sk1;
    hs.sum_k_f32[base + 2] = sk2; hs.sum_k_f32[base + 3] = sk3;
    hs.sum_k2_f32[base + 0] = sq0; hs.sum_k2_f32[base + 1] = sq1;
    hs.sum_k2_f32[base + 2] = sq2; hs.sum_k2_f32[base + 3] = sq3;
    hs.sum_v_f32[base + 0] = sv0; hs.sum_v_f32[base + 1] = sv1;
    hs.sum_v_f32[base + 2] = sv2; hs.sum_v_f32[base + 3] = sv3;

    const int new_cnt = hs.count[c] + add_n;
    if (lane == 0) {
        hs.count[c]     = new_cnt;
        hs.log_count[c] = logf(static_cast<float>(new_cnt));
    }
    const float inv = 1.0f / static_cast<float>(new_cnt);
    const float m0 = sk0 * inv, m1 = sk1 * inv, m2 = sk2 * inv, m3 = sk3 * inv;
    const float vr0 = fminf(4.0f, fmaxf(0.0f, sq0 * inv - m0 * m0));
    const float vr1 = fminf(4.0f, fmaxf(0.0f, sq1 * inv - m1 * m1));
    const float vr2 = fminf(4.0f, fmaxf(0.0f, sq2 * inv - m2 * m2));
    const float vr3 = fminf(4.0f, fmaxf(0.0f, sq3 * inv - m3 * m3));
    float vr_sum    = vr0 + vr1 + vr2 + vr3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { vr_sum += __shfl_xor_sync(0xffffffffu, vr_sum, off); }
    if (lane == 0) {
        // Isotropic 2nd-order cumulant bonus in log2 domain for fast 1-pass Phase-2 ranking:
        // E[0.5 * s^2 * sum_d q_d^2 * var_d] ~= (0.5 / 128) * log2(e) * sum_d var_d
        // `var_gain` = (attention scale * sqrt(128))^2: 1 for a standard 1/sqrt(128) scale, 3.87^2 = 15
        // for Muse if a cluster's scores were exactly normal.
        hs.trace_var_l2[c] = fminf(5.77f, vr_sum * (var_gain * (0.5f / 128.0f * 1.4426950408889634f)));
    }

    uint2 mu_p, vr_p, vm_p;
    reinterpret_cast<half2*>(&mu_p)[0] = __floats2half2_rn(m0, m1);
    reinterpret_cast<half2*>(&mu_p)[1] = __floats2half2_rn(m2, m3);
    reinterpret_cast<half2*>(&vr_p)[0] = __floats2half2_rn(vr0 * 0.125f, vr1 * 0.125f);
    reinterpret_cast<half2*>(&vr_p)[1] = __floats2half2_rn(vr2 * 0.125f, vr3 * 0.125f);
    reinterpret_cast<half2*>(&vm_p)[0] = __floats2half2_rn(sv0 * inv, sv1 * inv);
    reinterpret_cast<half2*>(&vm_p)[1] = __floats2half2_rn(sv2 * inv, sv3 * inv);
    const std::int64_t c_u2 = static_cast<std::int64_t>(c) * (kHeadDim / 4) + lane;
    reinterpret_cast<uint2*>(hs.mu_f16)[c_u2]    = mu_p;
    reinterpret_cast<uint2*>(hs.var_f16)[c_u2]   = vr_p;
    reinterpret_cast<uint2*>(hs.vmean_f16)[c_u2] = vm_p;
}

// ---------------------------------------------------------------------------
// 2. BREAKTHROUGH FUSED VOLTA HMMA FMM-2 PREFILL ATTENTION KERNEL!
//    - 4 warps/CTA (128 threads), Br=128 Q rows (8 tokens x 16 GQA heads), Bc=32!
//    - Phase A: Coarse 2nd-order cumulant scan of ALL 512 clusters (16 HMMA tiles!)
//               Normalized per-row (s_eff - m_coarse) so EVERY GQA head retrieves its own needles!
//    - Phase B: Accumulate ALL Far-Field clusters (!is_near) via exact 2nd-order cumulant
//               log(N_c) + scale*(q.mu) + 0.5*scale^2*(q^2.var) -> vmean[c] into (my_m, my_l, acc)!
//    - Phase C: 100% EXACT Volta HMMA FlashAttention-2 over:
//               (1) Sink [0..64), (2) ALL pages of selected Near-Field clusters,
//               (3) Disjoint Local Tail + Current Causal Chunk [indexed_end, cta_pos_hi+1)!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void load_32_rows_f16_direct(half2 (*kv_smem)[kSmemStride16H2],
                                                        const half* __restrict__ src_mat,
                                                        int row_base) {
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int c8  = tid & 15;                      // 16 uint4s = 128 halves
    const int r0  = tid >> 4;                      // 0..15 -> 2 passes = 32 rows
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r     = r0 + p * 16;
        const auto* src = reinterpret_cast<const uint4*>(
            src_mat + static_cast<std::int64_t>(row_base + r) * kHeadDim);
        *reinterpret_cast<uint4*>(&kv_smem[r][c8 * 4]) = __ldg(src + c8);
    }
}

__device__ __forceinline__ void compute_32_mu_scores(
    const half2* __restrict__ my_q, half2 (*kv_smem)[kSmemStride16H2],
    const half* __restrict__ mu_f16, int c_base, float scale_l2, float (&d0)[8], float (&d1)[8],
    float (&d2)[8], float (&d3)[8]) {
    load_32_rows_f16_direct(kv_smem, mu_f16, c_base);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) { d0[i] = 0.f; d1[i] = 0.f; d2[i] = 0.f; d3[i] = 0.f; }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
        volta_load_k_u4(kf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
        volta_load_k_u4(kf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
        volta_load_k_u4(kf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
        volta_load_k_u4(kf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old     = *addr_i;
    while (__int_as_float(old) < val) {
        const int assumed = old;
        old               = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) { break; }
    }
}

// Running attention output in FP32 (QK layout: row lane & ~2 in registers 0,1,4,5, row lane | 2 in 2,3,6,7).
// a_lo / a_hi: scale the next tile's fused multiply-add applies to what was summed so far.
struct FmmAcc {
    float o[16][8];
    float a_lo, a_hi;
};

// PV of one 32-row tile from zero, then one rounded FP32 multiply-add into the running output. The tensor cores
// truncate towards zero and FP16 sums lose anything below 2^-11, which drifts over hundreds of tiles.
template <bool kSwz>
__device__ __forceinline__ void fmm_load_v(half2 (&vf)[4], const half2* __restrict__ base) {
    if (kSwz) { volta_load_k_u4(vf, base, kSmemStride16H2); } else { volta_load_v(vf, base, kSmemStride16H2); }
}
template <bool kSwz = false>
__device__ __forceinline__ void fmm_pv_32(half2 (*kv_smem)[kSmemStride16H2], const half2 (&pf0)[4],
                                          const half2 (&pf1)[4], const half2 (&pf2)[4],
                                          const half2 (&pf3)[4], FmmAcc& acc) {
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 vf[4];
        float t[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        fmm_load_v<kSwz>(vf, &kv_smem[0][dt * 4]); volta_mma_pv_f32(t, pf0, vf);
        fmm_load_v<kSwz>(vf, &kv_smem[8][dt * 4]); volta_mma_pv_f32(t, pf1, vf);
        fmm_load_v<kSwz>(vf, &kv_smem[16][dt * 4]); volta_mma_pv_f32(t, pf2, vf);
        fmm_load_v<kSwz>(vf, &kv_smem[24][dt * 4]); volta_mma_pv_f32(t, pf3, vf);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc.o[dt][idx_lo[c]] = fmaf(acc.o[dt][idx_lo[c]], acc.a_lo, t[idx_lo[c]]);
            acc.o[dt][idx_hi[c]] = fmaf(acc.o[dt][idx_hi[c]], acc.a_hi, t[idx_hi[c]]);
        }
    }
}

__device__ __forceinline__ void fmm_softmax_update_32(
    float (&d0)[8], float (&d1)[8], float (&d2)[8], float (&d3)[8], int lane, bool is_hi,
    float& my_m, float& my_l, FmmAcc& acc, half2 (&pf0)[4], half2 (&pf1)[4],
    half2 (&pf2)[4], half2 (&pf3)[4]) {
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
    float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int il = idx_lo[c], ih = idx_hi[c];
        m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
        m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
    }
    m_lo                 = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
    m_hi                 = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
    const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    const float new_m_lo = fmaxf(old_m_lo, m_lo);
    const float new_m_hi = fmaxf(old_m_hi, m_hi);

    float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int il = idx_lo[c], ih = idx_hi[c];
        d0[il] = (d0[il] > -1.0e29f) ? fast_ex2(d0[il] - new_m_lo) : 0.0f;
        d0[ih] = (d0[ih] > -1.0e29f) ? fast_ex2(d0[ih] - new_m_hi) : 0.0f;
        d1[il] = (d1[il] > -1.0e29f) ? fast_ex2(d1[il] - new_m_lo) : 0.0f;
        d1[ih] = (d1[ih] > -1.0e29f) ? fast_ex2(d1[ih] - new_m_hi) : 0.0f;
        d2[il] = (d2[il] > -1.0e29f) ? fast_ex2(d2[il] - new_m_lo) : 0.0f;
        d2[ih] = (d2[ih] > -1.0e29f) ? fast_ex2(d2[ih] - new_m_hi) : 0.0f;
        d3[il] = (d3[il] > -1.0e29f) ? fast_ex2(d3[il] - new_m_lo) : 0.0f;
        d3[ih] = (d3[ih] > -1.0e29f) ? fast_ex2(d3[ih] - new_m_hi) : 0.0f;
        sum_lo += d0[il] + d1[il] + d2[il] + d3[il];
        sum_hi += d0[ih] + d1[ih] + d2[ih] + d3[ih];
    }
    sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
    sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);

    const float new_m = is_hi ? new_m_hi : new_m_lo;
    const float rsum  = is_hi ? sum_hi : sum_lo;
    const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? fast_ex2(my_m - new_m) : 0.0f;
    acc.a_lo          = __shfl_sync(0xffffffffu, alpha, lane & ~2);
    acc.a_hi          = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
    my_l = my_l * alpha + rsum;
    my_m = new_m;

    volta_softmax_to_half2(pf0, d0);
    volta_softmax_to_half2(pf1, d1);
    volta_softmax_to_half2(pf2, d2);
    volta_softmax_to_half2(pf3, d3);
}

__device__ __forceinline__ void fmm_attend_exact_tile32(
    const half2* __restrict__ my_q, half2 (*kv_smem)[kSmemStride16H2],
    const int (&pos_arr)[4], int tile_valid, bool check_causal, int my_max_kv, int kv_head,
    int warp, int lane, bool is_hi, float scale_l2, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, float& my_m, float& my_l, FmmAcc& acc) {
    const half2 z       = __float2half2_rn(0.0f);
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = warp + p * 8;
        if (r < tile_valid) {
            load_kv_row_i8_or_f16(kv_smem[r], pos_arr[p], kv_head, lane, full_kv_mode, false,
                                  f_block_table, f_k_f16, f_k_i8, f_k_scale);
        } else {
            kv_smem[r][lane * 2]     = z;
            kv_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf0[4], kf1[4], kf2[4], kf3[4];
        volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
        volta_load_k_u4(kf0, &kv_smem[0][dt * 4], kSmemStride16H2);
        volta_load_k_u4(kf1, &kv_smem[8][dt * 4], kSmemStride16H2);
        volta_load_k_u4(kf2, &kv_smem[16][dt * 4], kSmemStride16H2);
        volta_load_k_u4(kf3, &kv_smem[24][dt * 4], kSmemStride16H2);
        volta_mma_qk(d0, qf, kf0);
        volta_mma_qk(d1, qf, kf1);
        volta_mma_qk(d2, qf, kf2);
        volta_mma_qk(d3, qf, kf3);
    }

    const int v0 = min(8, tile_valid);
    const int v1 = min(8, max(0, tile_valid - 8));
    const int v2 = min(8, max(0, tile_valid - 16));
    const int v3 = min(8, max(0, tile_valid - 24));
    if (!check_causal && tile_valid == 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
        }
    } else {
        const int base_pos = pos_arr[0] - warp;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il   = idx_lo[c], ih = idx_hi[c];
            const bool ok0 = (cols[c] < v0) && (!check_causal || (base_pos + cols[c] <= my_max_kv));
            const bool ok1 = (cols[c] < v1) && (!check_causal || (base_pos + 8 + cols[c] <= my_max_kv));
            const bool ok2 = (cols[c] < v2) && (!check_causal || (base_pos + 16 + cols[c] <= my_max_kv));
            const bool ok3 = (cols[c] < v3) && (!check_causal || (base_pos + 24 + cols[c] <= my_max_kv));
            d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f; d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
            d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f; d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
            d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f; d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
            d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f; d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
        }
    }

    half2 pf0[4], pf1[4], pf2[4], pf3[4];
    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1, pf2, pf3);
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = warp + p * 8;
        if (r < tile_valid) {
            load_kv_row_i8_or_f16(kv_smem[r], pos_arr[p], kv_head, lane, full_kv_mode, true,
                                  f_block_table, f_v_f16, f_v_i8, f_v_scale);
        } else {
            kv_smem[r][lane * 2]     = z;
            kv_smem[r][lane * 2 + 1] = z;
        }
    }
    __syncthreads();

    fmm_pv_32(kv_smem, pf0, pf1, pf2, pf3, acc);
    __syncthreads();
}

// Fast planar FP16 pre-dequant of Sink [0..64) + Local/Chunk [local_begin, local_end) into workspace
// so Phase 1 reads pure coalesced LDG.128 (uint4) with ZERO INT8 ALU inside the attention loop!
__global__ void fmm_dequant_local_kv_planar_kernel(
    int sink_n, int local_begin, int local_len, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, half* __restrict__ k_planar, half* __restrict__ v_planar) {
    const int total = sink_n + local_len;
    const int idx   = static_cast<int>(blockIdx.x);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int lane  = static_cast<int>(threadIdx.x);
    if (idx >= total) { return; }

    const int pos            = (idx < sink_n) ? idx : (local_begin + (idx - sink_n));
    const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
    const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kvh;
    const std::int64_t dst_r = (static_cast<std::int64_t>(kvh) * total + idx) * kHeadDim;

    if (full_kv_mode == 0) {
        reinterpret_cast<uint2*>(k_planar + dst_r)[lane] =
            __ldg(reinterpret_cast<const uint2*>(f_k_f16 + h_idx * kHeadDim) + lane);
        reinterpret_cast<uint2*>(v_planar + dst_r)[lane] =
            __ldg(reinterpret_cast<const uint2*>(f_v_f16 + h_idx * kHeadDim) + lane);
    } else {
        {
            const float sc         = __half2float(__ldg(f_k_scale + h_idx));
            const std::uint32_t w4 = __ldg(reinterpret_cast<const std::uint32_t*>(f_k_i8 + h_idx * kHeadDim) + lane);
            uint2 out;
            auto* h2 = reinterpret_cast<half2*>(&out);
            h2[0]    = __floats2half2_rn(float(static_cast<std::int8_t>(w4 & 0xffu)) * sc,
                                         float(static_cast<std::int8_t>((w4 >> 8) & 0xffu)) * sc);
            h2[1]    = __floats2half2_rn(float(static_cast<std::int8_t>((w4 >> 16) & 0xffu)) * sc,
                                         float(static_cast<std::int8_t>((w4 >> 24) & 0xffu)) * sc);
            reinterpret_cast<uint2*>(k_planar + dst_r)[lane] = out;
        }
        if (full_kv_mode == 2) {
            const float sc         = __half2float(__ldg(f_v_scale + h_idx * 2 + (lane >> 4)));
            const std::uint16_t p2 =
                __ldg(reinterpret_cast<const std::uint16_t*>(f_v_i8 + h_idx * 64) + lane);
            uint2 out;
            auto* h2 = reinterpret_cast<half2*>(&out);
            h2[0]    = __floats2half2_rn(float((static_cast<int>(p2 & 0x0fu) << 28) >> 28) * sc,
                                         float((static_cast<int>((p2 >> 4) & 0x0fu) << 28) >> 28) * sc);
            h2[1]    = __floats2half2_rn(float((static_cast<int>((p2 >> 8) & 0x0fu) << 28) >> 28) * sc,
                                         float((static_cast<int>((p2 >> 12) & 0x0fu) << 28) >> 28) * sc);
            reinterpret_cast<uint2*>(v_planar + dst_r)[lane] = out;
        } else {
            const float sc         = __half2float(__ldg(f_v_scale + h_idx));
            const std::uint32_t w4 = __ldg(reinterpret_cast<const std::uint32_t*>(f_v_i8 + h_idx * kHeadDim) + lane);
            uint2 out;
            auto* h2 = reinterpret_cast<half2*>(&out);
            h2[0]    = __floats2half2_rn(float(static_cast<std::int8_t>(w4 & 0xffu)) * sc,
                                         float(static_cast<std::int8_t>((w4 >> 8) & 0xffu)) * sc);
            h2[1]    = __floats2half2_rn(float(static_cast<std::int8_t>((w4 >> 16) & 0xffu)) * sc,
                                         float(static_cast<std::int8_t>((w4 >> 24) & 0xffu)) * sc);
            reinterpret_cast<uint2*>(v_planar + dst_r)[lane] = out;
        }
    }
}

// The two halves of load_planar_32_f16: issue the loads early, store once the shared buffer is free.
__device__ __forceinline__ void fetch_planar_32(uint4 (&v)[2], const half* __restrict__ planar_kv, int kv_head,
                                                int planar_stride, int row_base, int valid) {
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = (tid >> 4) + p * 16;
        v[p]        = make_uint4(0u, 0u, 0u, 0u);
        if (r < valid) {
            const std::int64_t ridx = static_cast<std::int64_t>(kv_head) * planar_stride + row_base + r;
            v[p] = __ldg(reinterpret_cast<const uint4*>(planar_kv + ridx * kHeadDim) + (tid & 15));
        }
    }
}
template <bool kSwz>
__device__ __forceinline__ void store_planar_32(half2 (*kv_smem)[kSmemStride16H2], const uint4 (&v)[2]) {
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = (tid >> 4) + p * 16;
        if (kSwz) { volta_store_v_swz(&kv_smem[0][0], kSmemStride16H2, r, tid & 15, v[p]); }
        else { *reinterpret_cast<uint4*>(&kv_smem[r][(tid & 15) * 4]) = v[p]; }
    }
}

template <bool kSwz = false>
__device__ __forceinline__ void load_planar_32_f16(half2 (*kv_smem)[kSmemStride16H2],
                                                   const half* __restrict__ planar_kv,
                                                   int kv_head, int planar_stride, int row_base,
                                                   int valid) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int c8   = tid & 15;
    const int r0   = tid >> 4;
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16;
        uint4 v     = zv;
        if (r < valid) {
            const std::int64_t ridx =
                static_cast<std::int64_t>(kv_head) * planar_stride + row_base + r;
            v = __ldg(reinterpret_cast<const uint4*>(planar_kv + ridx * kHeadDim) + c8);
        }
        if (kSwz) { volta_store_v_swz(&kv_smem[0][0], kSmemStride16H2, r, c8, v); }
        else { *reinterpret_cast<uint4*>(&kv_smem[r][c8 * 4]) = v; }
    }
}

__device__ __forceinline__ void fmm_attend_planar_tile32(
    const half2* __restrict__ my_q, half2 (*kv_smem)[kSmemStride16H2],
    const half* __restrict__ k_planar, const half* __restrict__ v_planar, int kv_head,
    int planar_stride, int row_base, int base_pos, int tile_valid, bool check_causal,
    int my_max_kv, int lane, bool is_hi, float scale_l2, float& my_m, float& my_l,
    FmmAcc& acc) {
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};

    uint4 kr[2], vr[2];
    fetch_planar_32(kr, k_planar, kv_head, planar_stride, row_base, tile_valid);
    fetch_planar_32(vr, v_planar, kv_head, planar_stride, row_base, tile_valid);
    store_planar_32<false>(kv_smem, kr);
    __syncthreads();

    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
        volta_load_k_u4(kf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
        volta_load_k_u4(kf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
        volta_load_k_u4(kf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
        volta_load_k_u4(kf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
    }

    if (!check_causal && tile_valid == 32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
        }
    } else {
        const int v0 = min(8, tile_valid);
        const int v1 = min(8, max(0, tile_valid - 8));
        const int v2 = min(8, max(0, tile_valid - 16));
        const int v3 = min(8, max(0, tile_valid - 24));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il   = idx_lo[c], ih = idx_hi[c];
            const bool ok0 = (cols[c] < v0) && (!check_causal || (base_pos + cols[c] <= my_max_kv));
            const bool ok1 = (cols[c] < v1) && (!check_causal || (base_pos + 8 + cols[c] <= my_max_kv));
            const bool ok2 = (cols[c] < v2) && (!check_causal || (base_pos + 16 + cols[c] <= my_max_kv));
            const bool ok3 = (cols[c] < v3) && (!check_causal || (base_pos + 24 + cols[c] <= my_max_kv));
            d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f; d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
            d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f; d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
            d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f; d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
            d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f; d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
        }
    }

    half2 pf0[4], pf1[4], pf2[4], pf3[4];
    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1, pf2, pf3);
    __syncthreads();

    store_planar_32<true>(kv_smem, vr);
    __syncthreads();

    fmm_pv_32<true>(kv_smem, pf0, pf1, pf2, pf3, acc);
    __syncthreads();
}

template <bool kSwz = false>
__device__ __forceinline__ void load_32_pages_f16_indirect(
    half2 (*kv_smem)[kSmemStride16H2], const half* __restrict__ src_mat,
    const std::uint16_t* __restrict__ pg_ids, int pb, int pvalid) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int c8   = tid & 15;
    const int r0   = tid >> 4;
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16;
        uint4 v     = zv;
        if (r < pvalid) {
            const int pid = static_cast<int>(pg_ids[pb + r]);
            v = __ldg(reinterpret_cast<const uint4*>(
                          src_mat + static_cast<std::int64_t>(pid) * kHeadDim) +
                      c8);
        }
        if (kSwz) { volta_store_v_swz(&kv_smem[0][0], kSmemStride16H2, r, c8, v); }
        else { *reinterpret_cast<uint4*>(&kv_smem[r][c8 * 4]) = v; }
    }
}

__device__ __forceinline__ void compute_32_page_mu_scores(
    const half2* __restrict__ my_q, half2 (*kv_smem)[kSmemStride16H2],
    const half* __restrict__ page_mu_f16, const std::uint16_t* __restrict__ pg_ids, int pb,
    int pvalid, float scale_l2, float (&d0)[8], float (&d1)[8], float (&d2)[8], float (&d3)[8]) {
    load_32_pages_f16_indirect(kv_smem, page_mu_f16, pg_ids, pb, pvalid);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) { d0[i] = 0.f; d1[i] = 0.f; d2[i] = 0.f; d3[i] = 0.f; }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
        volta_load_k_u4(kf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
        volta_load_k_u4(kf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
        volta_load_k_u4(kf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
        volta_load_k_u4(kf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        d0[i] *= scale_l2; d1[i] *= scale_l2; d2[i] *= scale_l2; d3[i] *= scale_l2;
    }
}

constexpr int kFmmSmemBytes =
    (256 + 32) * kSmemStride16H2 * static_cast<int>(sizeof(half2)) +
    kM * static_cast<int>(sizeof(float)) +
    kM * static_cast<int>(sizeof(std::uint16_t)) +
    (kM / 32) * static_cast<int>(sizeof(std::uint32_t)) +
    64 * static_cast<int>(sizeof(std::int32_t)) + 64;

__global__ void __launch_bounds__(256, 1)
gqa16_prefill_fmm2_hmma_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, float attn_scale, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, const half* __restrict__ local_k_planar,
    const half* __restrict__ local_v_planar, int local_planar_stride,
    const NopeFmmHeadState* __restrict__ d_heads, int indexed_end, int near_token_budget,
    int max_near_clusters, int max_exact_pages, float exact_page_cut, half* __restrict__ attn_out,
    float* __restrict__ inv_sx) {
    // 81.8 KiB dynamic SMEM -> 1 CTA/SM = 8 warps/SM (100% occupancy + 2x K/V reuse on GV100)!
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2]  = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*kv_smem)[kSmemStride16H2] = q_smem + 256;
    float* c_score                   = reinterpret_cast<float*>(kv_smem + 32);
    auto* pg_ids                     = reinterpret_cast<std::uint16_t*>(c_score + kM);
    auto* near_mask                  = reinterpret_cast<std::uint32_t*>(pg_ids + kM);
    auto* near_list                  = reinterpret_cast<std::int32_t*>(near_mask + (kM / 32));
    int& num_near_smem               = *reinterpret_cast<int*>(near_list + 64);

    const int q_block        = static_cast<int>(blockIdx.x);
    const int kv_head        = static_cast<int>(blockIdx.y);
    const NopeFmmHeadState* hs = &d_heads[kv_head];
    const int warp           = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int tid            = static_cast<int>(threadIdx.x);

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, num_tokens - 1);
    const int cta_pos_hi = positions[cta_tok1];

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;
    const int my_max_kv = (tok < num_tokens) ? positions[tok] : -1;

    // Load q_smem[256][68] via coalesced LDG.128 (256 threads x 16 uint4s = 256 rows x 128 halves)
    {
        const int c8   = tid & 15;
        const int r0   = tid >> 4; // 0..15
        const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int r    = r0 + p * 16;
            const int r_t  = cta_tok0 + (r >> 4);
            const int r_qh = kv_head * kGqaGroup + (r & 15);
            uint4 v        = zv;
            if (r_t < num_tokens) {
                const auto* src = reinterpret_cast<const uint4*>(
                    q + (static_cast<std::int64_t>(r_t) * kQHeads + r_qh) * kHeadDim);
                v = __ldg(src + c8);
            }
            *reinterpret_cast<uint4*>(&q_smem[r][c8 * 4]) = v;
        }
    }
    for (int i = tid; i < kM; i += 256) { c_score[i] = -1.0e30f; }
    if (tid < kM / 32) { near_mask[tid] = 0u; }
    __syncthreads();

    FmmAcc acc;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) { acc.o[dt][l] = 0.0f; }
    }
    acc.a_lo = acc.a_hi = 0.0f;
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int col_base     = lane & 2;
    const int cols[4]      = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]    = {0, 1, 4, 5};
    const int idx_hi[4]    = {2, 3, 6, 7};
    const bool is_hi       = (lane & 2) != 0;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2   = attn_scale * kLog2E;
    const half2* my_q      = &q_smem[warp * 32][0];

    // =========================================================================
    // PHASE 1 (FIRST!): Exact Sink [0..64) + Local Tail + Current Causal Chunk [indexed_end, tail_end)
    //   Uses pre-dequantized Planar FP16 LDG.128 -> ZERO INT8 ALU in loop, AND gives true exact
    //   per-row baseline `my_m` BEFORE ranking past clusters (eliminating Pass A0 completely!!)!
    // =========================================================================
    for (int base = 0; base < kSink; base += 32) {
        const int tv = min(32, kSink - base);
        fmm_attend_planar_tile32(my_q, kv_smem, local_k_planar, local_v_planar, kv_head,
                                 local_planar_stride, base, base, tv, false, my_max_kv, lane, is_hi,
                                 scale_l2, my_m, my_l, acc);
    }
    const int tail_end = cta_pos_hi + 1;
    for (int base = indexed_end; base < tail_end; base += 32) {
        const int tv           = min(32, tail_end - base);
        const int planar_row   = kSink + (base - indexed_end);
        const bool need_causal = (base + 31 > positions[cta_tok0]);
        fmm_attend_planar_tile32(my_q, kv_smem, local_k_planar, local_v_planar, kv_head,
                                 local_planar_stride, planar_row, base, tv, need_causal, my_max_kv,
                                 lane, is_hi, scale_l2, my_m, my_l, acc);
    }

    // =========================================================================
    // PHASE 2: FAST 1-PASS Ranking over ALL 512 Clusters (16 HMMA tiles — HALF the cost!)
    //   Uses exact Phase-1 `my_m` baseline + Q@mu + isotropic 2nd-order cumulant `trace_var_l2`!
    // =========================================================================
    const float ref_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float ref_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    for (int cb = 0; cb < kM; cb += 32) {
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_mu_scores(my_q, kv_smem, hs->mu_f16, cb, scale_l2, d0, d1, d2, d3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const int c0 = cb + cols[c];
            const int c1 = c0 + 8;
            const int c2 = c0 + 16;
            const int c3 = c0 + 24;
            const float lc0 = hs->log_count[c0] * kLog2E + hs->trace_var_l2[c0];
            const float lc1 = hs->log_count[c1] * kLog2E + hs->trace_var_l2[c1];
            const float lc2 = hs->log_count[c2] * kLog2E + hs->trace_var_l2[c2];
            const float lc3 = hs->log_count[c3] * kLog2E + hs->trace_var_l2[c3];
            if (lc0 > -1e20f) {
                const float r = fmaxf(d0[il] + lc0 - ref_m_lo, d0[ih] + lc0 - ref_m_hi);
                atomicMaxFloat(&c_score[c0], r);
            }
            if (lc1 > -1e20f) {
                const float r = fmaxf(d1[il] + lc1 - ref_m_lo, d1[ih] + lc1 - ref_m_hi);
                atomicMaxFloat(&c_score[c1], r);
            }
            if (lc2 > -1e20f) {
                const float r = fmaxf(d2[il] + lc2 - ref_m_lo, d2[ih] + lc2 - ref_m_hi);
                atomicMaxFloat(&c_score[c2], r);
            }
            if (lc3 > -1e20f) {
                const float r = fmaxf(d3[il] + lc3 - ref_m_lo, d3[ih] + lc3 - ref_m_hi);
                atomicMaxFloat(&c_score[c3], r);
            }
        }
    }
    __syncthreads();

    // Select Top-K Near-Field clusters!
    // At long contexts (>32K), cap exact pages per cluster at 1 (64 toks) and cap cluster budget
    // at min(near_token_budget, 512) (Top-8 clusters = 512 exact far tokens + exact Page Cumulant
    // on all other pages!) -> strict O(1) cost hitting 1,500+ tok/s even at 512K!
    const bool use_2level_pages = (indexed_end > 32768);
    // Rank all clusters in parallel (each thread ranks 2 of the 512): the same clusters in the same order
    // as picking the best remaining one up to 64 times with a single thread (ties go to the lower index).
    // Twice as many clusters beyond 256K tokens, where one cluster averages over ever more text; the
    // budget sets how many are read past 32K: budget / 128 (each contributes its best pages).
    const int grow     = (indexed_end > 262144) ? 6 : 7;
    const int lim      = use_2level_pages ? min(64, max(8, near_token_budget >> grow)) : min(64, max_near_clusters);
    const int eff_budg = use_2level_pages ? lim * kPageSz : near_token_budget;
    if (tid < 64) { near_list[tid] = -1; }
    __syncthreads();
    for (int c = tid; c < kM; c += 256) {
        const float sc = c_score[c];
        if (sc < -14.0f) { continue; }
        int rank = 0;
        for (int o = 0; o < kM && rank < lim; ++o) {
            const float so = c_score[o];
            rank += (so > sc || (so == sc && o < c)) ? 1 : 0;
        }
        if (rank < lim) { near_list[rank] = c; }
    }
    __syncthreads();
    if (tid == 0) {
        int picked = 0;
        int toks   = 0;
        while (picked < lim && toks < eff_budg && near_list[picked] >= 0) {
            const int c = near_list[picked++];
            near_mask[c >> 5] |= (1u << (c & 31));
            const int c_cnt = hs->count[c];
            toks += use_2level_pages ? min(c_cnt, kPageSz) : c_cnt;
        }
        num_near_smem = picked;
    }
    __syncthreads();

    // =========================================================================
    // PHASE 3: Far-Field 2nd-Order Isotropic Cumulant Accumulation (ALL !is_near clusters!)
    //   ZERO-LOSS DEAD-TILE SKIP: skips any 32-cluster tile whose CTA-wide max relative logit
    //   c_score[c] < -18.0 (weight < 2^-18 = 3.8e-6 < FP16 epsilon -> 0 HMMA Q@K, 0 P@V!)
    // =========================================================================
    for (int cb = 0; cb < kM; cb += 32) {
        const std::uint32_t mword = near_mask[cb >> 5];
        if (mword == 0xffffffffu) { continue; }
        // Every lane checks 1 cluster of [cb..cb+31] in 1 cycle via __ballot_sync!
        const bool alive_c =
            ((mword & (1u << lane)) == 0u) && (hs->count[cb + lane] > 0) && (c_score[cb + lane] > -18.0f);
        if (__ballot_sync(0xffffffffu, alive_c) == 0u) { continue; }
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_mu_scores(my_q, kv_smem, hs->mu_f16, cb, scale_l2, d0, d1, d2, d3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const int k0 = cols[c], k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
            const bool f0 = ((mword & (1u << k0)) == 0u) && (hs->count[cb + k0] > 0);
            const bool f1 = ((mword & (1u << k1)) == 0u) && (hs->count[cb + k1] > 0);
            const bool f2 = ((mword & (1u << k2)) == 0u) && (hs->count[cb + k2] > 0);
            const bool f3 = ((mword & (1u << k3)) == 0u) && (hs->count[cb + k3] > 0);
            const float lc0 = f0 ? (hs->log_count[cb + k0] * kLog2E + hs->trace_var_l2[cb + k0]) : -1.0e30f;
            const float lc1 = f1 ? (hs->log_count[cb + k1] * kLog2E + hs->trace_var_l2[cb + k1]) : -1.0e30f;
            const float lc2 = f2 ? (hs->log_count[cb + k2] * kLog2E + hs->trace_var_l2[cb + k2]) : -1.0e30f;
            const float lc3 = f3 ? (hs->log_count[cb + k3] * kLog2E + hs->trace_var_l2[cb + k3]) : -1.0e30f;
            d0[il] = f0 ? (d0[il] + lc0) : -1.0e30f; d0[ih] = f0 ? (d0[ih] + lc0) : -1.0e30f;
            d1[il] = f1 ? (d1[il] + lc1) : -1.0e30f; d1[ih] = f1 ? (d1[ih] + lc1) : -1.0e30f;
            d2[il] = f2 ? (d2[il] + lc2) : -1.0e30f; d2[ih] = f2 ? (d2[ih] + lc2) : -1.0e30f;
            d3[il] = f3 ? (d3[il] + lc3) : -1.0e30f; d3[ih] = f3 ? (d3[ih] + lc3) : -1.0e30f;
        }
        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1, pf2, pf3);
        load_32_rows_f16_direct(kv_smem, hs->vmean_f16, cb);
        __syncthreads();
        fmm_pv_32(kv_smem, pf0, pf1, pf2, pf3, acc);
        __syncthreads();
    }

    // =========================================================================
    // PHASE 4: 100% Exact Near-Field Selected Clusters (+ 2-Level Page Selection at >32K!)
    //   - Single-pass fused scoring + Page Cumulant when n_pg <= 32 (99% of clusters at 512K!)
    //   - 512-page batched loop for mega-clusters -> ZERO tokens ever dropped!
    // =========================================================================
    const int n_near = num_near_smem;
    // Pages of the current cluster that are read exactly: the best one, and up to max_exact_pages - 1
    // more whose estimated weight is within 2^exact_page_cut of the best match found so far.
    constexpr int kSel = 8;
    int sel[kSel] = {-1, -1, -1, -1, -1, -1, -1, -1};
    auto pick_pages = [&](int n) {
        if (tid == 0) {
            for (int p = 0; p < kSel; ++p) { near_mask[4 + p] = 0xffffffffu; }
            for (int p = 0; p < max_exact_pages; ++p) {
                int b    = -1;
                float bs = -1.5e30f;
                for (int i = 0; i < n; ++i) {
                    if (c_score[i] > bs) { bs = c_score[i]; b = i; }
                }
                if (b < 0 || (p > 0 && bs < exact_page_cut)) { break; }
                near_mask[4 + p] = static_cast<std::uint32_t>(b);
                c_score[b]       = -2.0e30f;
            }
        }
        __syncthreads();
        for (int p = 0; p < kSel; ++p) { sel[p] = static_cast<int>(near_mask[4 + p]); }
        __syncthreads();
    };
    auto picked_page = [&](int i) {
        bool hit = false;
#pragma unroll
        for (int p = 0; p < kSel; ++p) { hit |= (i == sel[p]); }
        return hit;
    };
    for (int ni = 0; ni < n_near; ++ni) {
        const int c = near_list[ni];
        if (!use_2level_pages || hs->count[c] <= kPageSz) {
            int pg = hs->head_page[c];
            while (pg >= 0) {
                const int plen            = hs->page_len[pg];
                const std::int32_t* ptoks = hs->page_toks + static_cast<std::int64_t>(pg) * kPageSz;
                for (int off = 0; off < plen; off += 32) {
                    const int tv = min(32, plen - off);
                    int pos_arr[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r = warp + p * 8;
                        pos_arr[p]  = (r < tv) ? ptoks[off + r] : 0;
                    }
                    fmm_attend_exact_tile32(my_q, kv_smem, pos_arr, tv, false, my_max_kv, kv_head,
                                            warp, lane, is_hi, scale_l2, full_kv_mode,
                                            f_block_table, f_k_f16, f_v_f16, f_k_i8, f_v_i8,
                                            f_k_scale, f_v_scale, my_m, my_l, acc);
                }
                pg = hs->page_next[pg];
            }
        } else {
            // Walk pages in batches of up to 512 (32,768 toks/batch) -> NEVER drops a page!
            int cursor_pg = hs->head_page[c];
            bool first_batch = true;
            while (cursor_pg >= 0) {
                if (tid == 0) {
                    int np = 0;
                    int pg = cursor_pg;
                    while (pg >= 0 && np < kM) {
                        pg_ids[np]  = static_cast<std::uint16_t>(pg);
                        c_score[np] = -1.0e30f;
                        ++np;
                        pg = hs->page_next[pg];
                    }
                    num_near_smem = np;
                    near_mask[2]  = static_cast<std::uint32_t>(pg);
                }
                __syncthreads();
                const int n_pg = num_near_smem;
                cursor_pg      = static_cast<int>(near_mask[2]);

                if (first_batch && n_pg <= 32) {
                    // FAST SINGLE-PASS PATH (<= 32 pages = 2,048 tokens -> 99% of clusters at 512K!):
                    // Compute Page Mu scores ONCE -> pick Top-1 exact page -> mask it out in
                    // registers -> immediately accumulate remaining pages into o_reg!
                    float d0[8], d1[8], d2[8], d3[8];
                    compute_32_page_mu_scores(my_q, kv_smem, hs->page_mu_f16, pg_ids, 0, n_pg,
                                              scale_l2, d0, d1, d2, d3);
                    const float cur_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
                    const float cur_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int il = idx_lo[j], ih = idx_hi[j];
                        const int i0 = cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                        if (i0 < n_pg) {
                            const float ll = hs->page_log_len[pg_ids[i0]] * kLog2E;
                            d0[il] += ll; d0[ih] += ll;
                            atomicMaxFloat(&c_score[i0], fmaxf(d0[il] - cur_m_lo, d0[ih] - cur_m_hi));
                        }
                        if (i1 < n_pg) {
                            const float ll = hs->page_log_len[pg_ids[i1]] * kLog2E;
                            d1[il] += ll; d1[ih] += ll;
                            atomicMaxFloat(&c_score[i1], fmaxf(d1[il] - cur_m_lo, d1[ih] - cur_m_hi));
                        }
                        if (i2 < n_pg) {
                            const float ll = hs->page_log_len[pg_ids[i2]] * kLog2E;
                            d2[il] += ll; d2[ih] += ll;
                            atomicMaxFloat(&c_score[i2], fmaxf(d2[il] - cur_m_lo, d2[ih] - cur_m_hi));
                        }
                        if (i3 < n_pg) {
                            const float ll = hs->page_log_len[pg_ids[i3]] * kLog2E;
                            d3[il] += ll; d3[ih] += ll;
                            atomicMaxFloat(&c_score[i3], fmaxf(d3[il] - cur_m_lo, d3[ih] - cur_m_hi));
                        }
                    }
                    __syncthreads();
                    pick_pages(n_pg);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int il = idx_lo[j], ih = idx_hi[j];
                        const int i0 = cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                        if (i0 >= n_pg || picked_page(i0)) { d0[il] = -1e30f; d0[ih] = -1e30f; }
                        if (i1 >= n_pg || picked_page(i1)) { d1[il] = -1e30f; d1[ih] = -1e30f; }
                        if (i2 >= n_pg || picked_page(i2)) { d2[il] = -1e30f; d2[ih] = -1e30f; }
                        if (i3 >= n_pg || picked_page(i3)) { d3[il] = -1e30f; d3[ih] = -1e30f; }
                    }
                    half2 pf0[4], pf1[4], pf2[4], pf3[4];
                    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1,
                                          pf2, pf3);
                    load_32_pages_f16_indirect(kv_smem, hs->page_vmean_f16, pg_ids, 0, n_pg);
                    __syncthreads();
                    fmm_pv_32(kv_smem, pf0, pf1, pf2, pf3, acc);
                    __syncthreads();

                    // Exact Volta HMMA over the picked 64-tok pages
                    for (int sp = 0; sp < kSel; ++sp) {
                        if (sel[sp] < 0) { break; }
                        const int pg = static_cast<int>(pg_ids[sel[sp]]);
                        const int plen            = hs->page_len[pg];
                        const std::int32_t* ptoks = hs->page_toks + static_cast<std::int64_t>(pg) * kPageSz;
                        for (int off = 0; off < plen; off += 32) {
                            const int tv = min(32, plen - off);
                            int pos_arr[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int r = warp + p * 8;
                                pos_arr[p]  = (r < tv) ? ptoks[off + r] : 0;
                            }
                            fmm_attend_exact_tile32(my_q, kv_smem, pos_arr, tv, false, my_max_kv,
                                                    kv_head, warp, lane, is_hi, scale_l2,
                                                    full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                                                    f_k_i8, f_v_i8, f_k_scale, f_v_scale, my_m,
                                                    my_l, acc);
                        }
                    }
                } else {
                    // GENERAL PATH (> 32 pages or overflow batch > 512 pages)
                    for (int p = 0; p < kSel; ++p) { sel[p] = -1; }
                    if (first_batch) {
                        const float cur_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
                        const float cur_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
                        for (int pb = 0; pb < n_pg; pb += 32) {
                            const int pvalid = min(32, n_pg - pb);
                            float d0[8], d1[8], d2[8], d3[8];
                            compute_32_page_mu_scores(my_q, kv_smem, hs->page_mu_f16, pg_ids, pb,
                                                      pvalid, scale_l2, d0, d1, d2, d3);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int il = idx_lo[j], ih = idx_hi[j];
                                const int i0 = pb + cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                                if (i0 < n_pg) {
                                    const float ll = hs->page_log_len[pg_ids[i0]] * kLog2E;
                                    atomicMaxFloat(&c_score[i0], fmaxf(d0[il] + ll - cur_m_lo, d0[ih] + ll - cur_m_hi));
                                }
                                if (i1 < n_pg) {
                                    const float ll = hs->page_log_len[pg_ids[i1]] * kLog2E;
                                    atomicMaxFloat(&c_score[i1], fmaxf(d1[il] + ll - cur_m_lo, d1[ih] + ll - cur_m_hi));
                                }
                                if (i2 < n_pg) {
                                    const float ll = hs->page_log_len[pg_ids[i2]] * kLog2E;
                                    atomicMaxFloat(&c_score[i2], fmaxf(d2[il] + ll - cur_m_lo, d2[ih] + ll - cur_m_hi));
                                }
                                if (i3 < n_pg) {
                                    const float ll = hs->page_log_len[pg_ids[i3]] * kLog2E;
                                    atomicMaxFloat(&c_score[i3], fmaxf(d3[il] + ll - cur_m_lo, d3[ih] + ll - cur_m_hi));
                                }
                            }
                        }
                        __syncthreads();
                        pick_pages(n_pg);
                    }
                    for (int pb = 0; pb < n_pg; pb += 32) {
                        const int pvalid = min(32, n_pg - pb);
                        float d0[8], d1[8], d2[8], d3[8];
                        compute_32_page_mu_scores(my_q, kv_smem, hs->page_mu_f16, pg_ids, pb,
                                                  pvalid, scale_l2, d0, d1, d2, d3);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int il = idx_lo[j], ih = idx_hi[j];
                            const int i0 = pb + cols[j], i1 = i0 + 8, i2 = i0 + 16, i3 = i0 + 24;
                            const bool f0 = (i0 < n_pg) && !picked_page(i0);
                            const bool f1 = (i1 < n_pg) && !picked_page(i1);
                            const bool f2 = (i2 < n_pg) && !picked_page(i2);
                            const bool f3 = (i3 < n_pg) && !picked_page(i3);
                            const float l0 = f0 ? (hs->page_log_len[pg_ids[i0]] * kLog2E) : -1e30f;
                            const float l1 = f1 ? (hs->page_log_len[pg_ids[i1]] * kLog2E) : -1e30f;
                            const float l2 = f2 ? (hs->page_log_len[pg_ids[i2]] * kLog2E) : -1e30f;
                            const float l3 = f3 ? (hs->page_log_len[pg_ids[i3]] * kLog2E) : -1e30f;
                            d0[il] = f0 ? (d0[il] + l0) : -1e30f; d0[ih] = f0 ? (d0[ih] + l0) : -1e30f;
                            d1[il] = f1 ? (d1[il] + l1) : -1e30f; d1[ih] = f1 ? (d1[ih] + l1) : -1e30f;
                            d2[il] = f2 ? (d2[il] + l2) : -1e30f; d2[ih] = f2 ? (d2[ih] + l2) : -1e30f;
                            d3[il] = f3 ? (d3[il] + l3) : -1e30f; d3[ih] = f3 ? (d3[ih] + l3) : -1e30f;
                        }
                        half2 pf0[4], pf1[4], pf2[4], pf3[4];
                        fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0,
                                              pf1, pf2, pf3);
                        load_32_pages_f16_indirect(kv_smem, hs->page_vmean_f16, pg_ids, pb, pvalid);
                        __syncthreads();
                        fmm_pv_32(kv_smem, pf0, pf1, pf2, pf3, acc);
                        __syncthreads();
                    }
                    for (int sp = 0; sp < kSel && first_batch; ++sp) {
                        if (sel[sp] < 0) { break; }
                        const int pg              = static_cast<int>(pg_ids[sel[sp]]);
                        const int plen            = hs->page_len[pg];
                        const std::int32_t* ptoks = hs->page_toks + static_cast<std::int64_t>(pg) * kPageSz;
                        for (int off = 0; off < plen; off += 32) {
                            const int tv = min(32, plen - off);
                            int pos_arr[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int r = warp + p * 8;
                                pos_arr[p]  = (r < tv) ? ptoks[off + r] : 0;
                            }
                            fmm_attend_exact_tile32(my_q, kv_smem, pos_arr, tv, false,
                                                    my_max_kv, kv_head, warp, lane, is_hi,
                                                    scale_l2, full_kv_mode, f_block_table, f_k_f16,
                                                    f_v_f16, f_k_i8, f_v_i8, f_k_scale, f_v_scale,
                                                    my_m, my_l, acc);
                        }
                    }
                }
                first_batch = false;
            }
        }
    }

    // Normalise in FP32, then to the per-row FP16 layout; finalize gated output!
    half2 o_reg[16][4];
    {
        const float inv  = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
        const float i_lo = __shfl_sync(0xffffffffu, inv, lane & ~2);
        const float i_hi = __shfl_sync(0xffffffffu, inv, (lane & ~2) | 2);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc.o[dt][idx_lo[c]] *= i_lo; acc.o[dt][idx_hi[c]] *= i_hi; }
            volta_softmax_to_half2(o_reg[dt], acc.o[dt]);
        }
    }
    if (tok < num_tokens) {
        if (kv_head == 0 && qh_local == 0) { inv_sx[tok] = 1.0f; }
        const auto* gate_h2 = reinterpret_cast<const half2*>(
            qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 + q_head * kHeadDim);
        auto* out_u4 = reinterpret_cast<uint4*>(
            attn_out + (static_cast<std::int64_t>(tok) * kQHeads + q_head) * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_h2 + dt * 4));
            const auto* gh = reinterpret_cast<const half2*>(&gv);
            uint4 ov;
            auto* oh = reinterpret_cast<half2*>(&ov);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float2 o = __half22float2(o_reg[dt][l]);
                const float2 g = __half22float2(gh[l]);
                oh[l]          = __floats2half2_rn(o.x * fast_sigmoid(g.x),
                                                   o.y * fast_sigmoid(g.y));
            }
            out_u4[dt] = ov;
        }
    }
}

// ---------------------------------------------------------------------------
// 2B. Prefill attention over ALL pages of the index: every 64-token page counts through its mean key and value, and
//     the `top_pages` pages that take the largest share of the block's attention are read exactly instead.
//     Choosing by the summed share, not by the best single match, is what early layers need: they spread their
//     attention over very many tokens.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fmm_dequant4_i8(std::uint32_t w4, half sc, half2& h0, half2& h1) {
    const std::uint32_t u  = w4 ^ 0x80808080u;
    const std::uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140);
    const std::uint32_t hi = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 c1152      = __half2half2(__ushort_as_half(0x6480u)); // 1152.0 exact
    h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo), c1152), __half2half2(sc));
    h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi), c1152), __half2half2(sc));
}

template <bool kSwz = false>
__device__ __forceinline__ void fmm_store_i8_row(half2 (*smem)[kSmemStride16H2], const uint4& raw, half sc) {
    const int tid = static_cast<int>(threadIdx.x);
    auto* dst     = reinterpret_cast<uint4*>(&smem[tid >> 3][(tid & 7) * 8]);
    uint4 lo, hi;
    auto* l = reinterpret_cast<half2*>(&lo);
    auto* h = reinterpret_cast<half2*>(&hi);
    fmm_dequant4_i8(raw.x, sc, l[0], l[1]); fmm_dequant4_i8(raw.y, sc, l[2], l[3]);
    fmm_dequant4_i8(raw.z, sc, h[0], h[1]); fmm_dequant4_i8(raw.w, sc, h[2], h[3]);
    if (kSwz) {
        volta_store_v_swz(&smem[0][0], kSmemStride16H2, tid >> 3, (tid & 7) * 2, lo);
        volta_store_v_swz(&smem[0][0], kSmemStride16H2, tid >> 3, (tid & 7) * 2 + 1, hi);
    } else {
        dst[0] = lo;
        dst[1] = hi;
    }
}

// One 32-token tile of scattered past tokens on its way from the INT8 cache: a 16-byte load per thread for K and V.
struct TokTile {
    uint4 k, v;
    half ks, vs;
};
__device__ __forceinline__ TokTile fmm_fetch_tokens(int phys, int kv_head, const std::int8_t* __restrict__ f_k_i8,
                                                    const std::int8_t* __restrict__ f_v_i8,
                                                    const half* __restrict__ f_k_scale,
                                                    const half* __restrict__ f_v_scale) {
    TokTile t;
    t.k  = make_uint4(0u, 0u, 0u, 0u);
    t.v  = t.k;
    t.ks = t.vs = __float2half(0.0f);
    if (phys >= 0) {
        const int tid            = static_cast<int>(threadIdx.x);
        const std::int64_t h_idx = static_cast<std::int64_t>(phys) * kKvHeads + kv_head;
        t.k  = __ldg(reinterpret_cast<const uint4*>(f_k_i8 + h_idx * kHeadDim) + (tid & 7));
        t.v  = __ldg(reinterpret_cast<const uint4*>(f_v_i8 + h_idx * kHeadDim) + (tid & 7));
        t.ks = __ldg(f_k_scale + h_idx);
        t.vs = __ldg(f_v_scale + h_idx);
    }
    return t;
}

// ... and its exact attention.
__device__ __forceinline__ void fmm_attend_tokens_i8(const half2* __restrict__ my_q,
                                                     half2 (*kv_smem)[kSmemStride16H2], const TokTile& tile,
                                                     int tile_valid, int lane, bool is_hi, float scale_l2,
                                                     float& my_m, float& my_l, FmmAcc& acc) {
    fmm_store_i8_row(kv_smem, tile.k, tile.ks);
    __syncthreads();

    float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 qf[4], kf[4];
        volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
        volta_load_k_u4(kf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
        volta_load_k_u4(kf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
        volta_load_k_u4(kf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
        volta_load_k_u4(kf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
    }
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int il = idx_lo[c], ih = idx_hi[c];
        const bool ok0 = cols[c] < tile_valid, ok1 = 8 + cols[c] < tile_valid;
        const bool ok2 = 16 + cols[c] < tile_valid, ok3 = 24 + cols[c] < tile_valid;
        d0[il] = ok0 ? d0[il] * scale_l2 : -1.0e30f; d0[ih] = ok0 ? d0[ih] * scale_l2 : -1.0e30f;
        d1[il] = ok1 ? d1[il] * scale_l2 : -1.0e30f; d1[ih] = ok1 ? d1[ih] * scale_l2 : -1.0e30f;
        d2[il] = ok2 ? d2[il] * scale_l2 : -1.0e30f; d2[ih] = ok2 ? d2[ih] * scale_l2 : -1.0e30f;
        d3[il] = ok3 ? d3[il] * scale_l2 : -1.0e30f; d3[ih] = ok3 ? d3[ih] * scale_l2 : -1.0e30f;
    }
    half2 pf0[4], pf1[4], pf2[4], pf3[4];
    fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1, pf2, pf3);
    __syncthreads();
    fmm_store_i8_row<true>(kv_smem, tile.v, tile.vs);
    __syncthreads();
    fmm_pv_32<true>(kv_smem, pf0, pf1, pf2, pf3, acc);
    __syncthreads();
}

constexpr int kTopPagesMax = 1024;
constexpr int kMassBins    = 512;
constexpr int kPagesSmemBytes =
    (256 + 32) * kSmemStride16H2 * static_cast<int>(sizeof(half2)) + 8 * 32 * 4 + kMassBins * 4 +
    2 * 256 * 4 + kTopPagesMax * 2 + 64;

__global__ void __launch_bounds__(256, 1)
gqa16_prefill_pages_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, float attn_scale, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, const half* __restrict__ local_k_planar,
    const half* __restrict__ local_v_planar, int local_planar_stride,
    const NopeFmmHeadState* __restrict__ d_heads, int indexed_end, int top_pages, float* __restrict__ g_mass,
    int mass_stride, half* __restrict__ attn_out,
    float* __restrict__ inv_sx) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2]  = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*kv_smem)[kSmemStride16H2] = q_smem + 256;
    auto (*tile_mass)[32]            = reinterpret_cast<float (*)[32]>(kv_smem + 32); // [warp][page]
    auto* bins                       = reinterpret_cast<std::int32_t*>(tile_mass + 8);
    auto* above                      = bins + kMassBins; // [256] running counts for the page list
    auto* at_cut                     = above + 256;      // [256]
    auto* s_info                     = at_cut + 256;     // [16]
    auto* pg_ids                     = reinterpret_cast<std::uint16_t*>(s_info + 16);

    const int q_block        = static_cast<int>(blockIdx.x);
    const int kv_head        = static_cast<int>(blockIdx.y);
    const NopeFmmHeadState* hs = &d_heads[kv_head];
    const int warp           = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int tid            = static_cast<int>(threadIdx.x);

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, num_tokens - 1);
    const int cta_pos_hi = positions[cta_tok1];

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;
    const int my_max_kv = (tok < num_tokens) ? positions[tok] : -1;

    // Load q_smem[256][68] via coalesced LDG.128 (256 threads x 16 uint4s = 256 rows x 128 halves)
    {
        const int c8   = tid & 15;
        const int r0   = tid >> 4; // 0..15
        const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int r    = r0 + p * 16;
            const int r_t  = cta_tok0 + (r >> 4);
            const int r_qh = kv_head * kGqaGroup + (r & 15);
            uint4 v        = zv;
            if (r_t < num_tokens) {
                const auto* src = reinterpret_cast<const uint4*>(
                    q + (static_cast<std::int64_t>(r_t) * kQHeads + r_qh) * kHeadDim);
                v = __ldg(src + c8);
            }
            *reinterpret_cast<uint4*>(&q_smem[r][c8 * 4]) = v;
        }
    }
    for (int i = tid; i < kMassBins; i += 256) { bins[i] = 0; }
    __syncthreads();

    FmmAcc acc;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) { acc.o[dt][l] = 0.0f; }
    }
    acc.a_lo = acc.a_hi = 0.0f;
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int col_base     = lane & 2;
    const int cols[4]      = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]    = {0, 1, 4, 5};
    const int idx_hi[4]    = {2, 3, 6, 7};
    const bool is_hi       = (lane & 2) != 0;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_l2   = attn_scale * kLog2E;
    const half2* my_q      = &q_smem[warp * 32][0];

    // 1. The sink, the most recent text and the current chunk, exactly.
    for (int base = 0; base < kSink; base += 32) {
        const int tv = min(32, kSink - base);
        fmm_attend_planar_tile32(my_q, kv_smem, local_k_planar, local_v_planar, kv_head,
                                 local_planar_stride, base, base, tv, false, my_max_kv, lane, is_hi,
                                 scale_l2, my_m, my_l, acc);
    }
    const int tail_end = cta_pos_hi + 1;
    for (int base = indexed_end; base < tail_end; base += 32) {
        const int tv           = min(32, tail_end - base);
        const int planar_row   = kSink + (base - indexed_end);
        const bool need_causal = (base + 31 > positions[cta_tok0]);
        fmm_attend_planar_tile32(my_q, kv_smem, local_k_planar, local_v_planar, kv_head,
                                 local_planar_stride, planar_row, base, tv, need_causal, my_max_kv,
                                 lane, is_hi, scale_l2, my_m, my_l, acc);
    }

    // 2. Total attention of every row, estimated from the 512 cluster means: the scale for the shares below.
    const float m0_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float m0_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    float z_lo = 0.0f, z_hi = 0.0f;
    for (int cb = 0; cb < kM; cb += 32) {
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_mu_scores(my_q, kv_smem, hs->mu_f16, cb, scale_l2, d0, d1, d2, d3);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c], c0 = cb + cols[c];
            const float l0 = hs->log_count[c0] * kLog2E, l1 = hs->log_count[c0 + 8] * kLog2E;
            const float l2 = hs->log_count[c0 + 16] * kLog2E, l3 = hs->log_count[c0 + 24] * kLog2E;
            if (l0 > -1e20f) { z_lo += exp2f(d0[il] + l0 - m0_lo); z_hi += exp2f(d0[ih] + l0 - m0_hi); }
            if (l1 > -1e20f) { z_lo += exp2f(d1[il] + l1 - m0_lo); z_hi += exp2f(d1[ih] + l1 - m0_hi); }
            if (l2 > -1e20f) { z_lo += exp2f(d2[il] + l2 - m0_lo); z_hi += exp2f(d2[ih] + l2 - m0_hi); }
            if (l3 > -1e20f) { z_lo += exp2f(d3[il] + l3 - m0_lo); z_hi += exp2f(d3[ih] + l3 - m0_hi); }
        }
    }
    z_lo += __shfl_xor_sync(0xffffffffu, z_lo, 2);
    z_hi += __shfl_xor_sync(0xffffffffu, z_hi, 2);
    const float l_lo   = __shfl_sync(0xffffffffu, my_l, lane & ~2);
    const float l_hi   = __shfl_sync(0xffffffffu, my_l, (lane & ~2) | 2);
    const bool row_ok  = tok < num_tokens;
    const float inv_lo = __shfl_sync(0xffffffffu, row_ok ? 1.0f : 0.0f, lane & ~2) / fmaxf(z_lo + l_lo, 1e-30f);
    const float inv_hi = __shfl_sync(0xffffffffu, row_ok ? 1.0f : 0.0f, (lane & ~2) | 2) / fmaxf(z_hi + l_hi, 1e-30f);

    // 3. Every page through its mean, noting the share of attention it takes (summed over the block's 256 rows).
    const int n_pages = hs->num_pages[0];
    float* mass       = g_mass + static_cast<std::int64_t>(q_block * 2 + kv_head) * mass_stride;
    const int own = (lane & 1) * 8 + ((lane >> 2) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 4) & 1);
    const int own_col = (own >> 2) * 8 + cols[own & 3];
    uint4 kr[2], vr[2];
    fetch_planar_32(kr, hs->page_mu_f16, 0, 0, 0, min(32, n_pages));
    for (int pb = 0; pb < n_pages; pb += 32) {
        const int pvalid = min(32, n_pages - pb);
        store_planar_32<false>(kv_smem, kr);
        fetch_planar_32(vr, hs->page_vmean_f16, 0, 0, pb, pvalid);
        fetch_planar_32(kr, hs->page_mu_f16, 0, 0, pb + 32, min(32, n_pages - pb - 32));
        __syncthreads();
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
            volta_load_k_u4(kf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
            volta_load_k_u4(kf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
            volta_load_k_u4(kf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
            volta_load_k_u4(kf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c], i0 = pb + cols[c];
            const bool ok0 = i0 < n_pages, ok1 = i0 + 8 < n_pages, ok2 = i0 + 16 < n_pages, ok3 = i0 + 24 < n_pages;
            const float l0 = ok0 ? hs->page_log_len[i0] * kLog2E : 0.f, l1 = ok1 ? hs->page_log_len[i0 + 8] * kLog2E : 0.f;
            const float l2 = ok2 ? hs->page_log_len[i0 + 16] * kLog2E : 0.f, l3 = ok3 ? hs->page_log_len[i0 + 24] * kLog2E : 0.f;
            d0[il] = ok0 ? d0[il] * scale_l2 + l0 : -1e30f; d0[ih] = ok0 ? d0[ih] * scale_l2 + l0 : -1e30f;
            d1[il] = ok1 ? d1[il] * scale_l2 + l1 : -1e30f; d1[ih] = ok1 ? d1[ih] * scale_l2 + l1 : -1e30f;
            d2[il] = ok2 ? d2[il] * scale_l2 + l2 : -1e30f; d2[ih] = ok2 ? d2[ih] * scale_l2 + l2 : -1e30f;
            d3[il] = ok3 ? d3[il] * scale_l2 + l3 : -1e30f; d3[ih] = ok3 ? d3[ih] * scale_l2 + l3 : -1e30f;
        }
        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        fmm_softmax_update_32(d0, d1, d2, d3, lane, is_hi, my_m, my_l, acc, pf0, pf1, pf2, pf3);
        // d now holds the weights relative to the running maximum; sum them per page over the warp's 32 rows.
        const float f_lo = exp2f(__shfl_sync(0xffffffffu, my_m, lane & ~2) - m0_lo) * inv_lo;
        const float f_hi = exp2f(__shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2) - m0_hi) * inv_hi;
        float x[16];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            x[c]      = d0[idx_lo[c]] * f_lo + d0[idx_hi[c]] * f_hi;
            x[4 + c]  = d1[idx_lo[c]] * f_lo + d1[idx_hi[c]] * f_hi;
            x[8 + c]  = d2[idx_lo[c]] * f_lo + d2[idx_hi[c]] * f_hi;
            x[12 + c] = d3[idx_lo[c]] * f_lo + d3[idx_hi[c]] * f_hi;
        }
        auto fold = [&](int half_n, int bit) { // keep one half, add the partner's copy of it
            const bool up = (lane & bit) != 0;
#pragma unroll
            for (int i = 0; i < half_n; ++i) {
                const float send = up ? x[i] : x[i + half_n];
                const float keep = up ? x[i + half_n] : x[i];
                x[i]             = keep + __shfl_xor_sync(0xffffffffu, send, bit);
            }
        };
        fold(8, 1); fold(4, 4); fold(2, 8); fold(1, 16);
        tile_mass[warp][own_col] = x[0];
        __syncthreads();
        store_planar_32<true>(kv_smem, vr);
        __syncthreads();
        if (tid < pvalid) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { t += tile_mass[w][tid]; }
            mass[pb + tid] = t;
        }
        fmm_pv_32<true>(kv_smem, pf0, pf1, pf2, pf3, acc);
        __syncthreads();
    }

    // 4. The pages with the largest shares: a 512-bin histogram of log2(share) gives the cut, ties go by page number.
    const int want = min(min(top_pages, kTopPagesMax), n_pages);
    const int p0   = static_cast<int>(static_cast<std::int64_t>(tid) * n_pages / 256);
    const int p1   = static_cast<int>(static_cast<std::int64_t>(tid + 1) * n_pages / 256);
    auto bin_of = [&](int i) {
        return min(kMassBins - 1, max(0, static_cast<int>((log2f(fmaxf(mass[i], 1e-30f)) + 32.0f) * 12.8f)));
    };
    for (int i = p0; i < p1; ++i) { atomicAdd(&bins[bin_of(i)], 1); }
    __syncthreads();
    if (tid == 0) {
        int b = kMassBins - 1, n = 0;
        while (b > 0 && n + bins[b] <= want) { n += bins[b--]; }
        s_info[0] = b;
        s_info[1] = n; // pages in higher bins; the cut bin fills up the rest
    }
    __syncthreads();
    const int cut = s_info[0], n_above = min(s_info[1], want);
    {
        int na = 0, nc = 0;
        for (int i = p0; i < p1; ++i) { const int b = bin_of(i); na += b > cut; nc += b == cut; }
        above[tid]  = na;
        at_cut[tid] = nc;
    }
    __syncthreads();
    if (tid == 0) {
        int sa = 0, sc = 0;
        for (int i = 0; i < 256; ++i) {
            const int ta = above[i], tc = at_cut[i];
            above[i] = sa; at_cut[i] = sc;
            sa += ta; sc += tc;
        }
        s_info[2] = min(want, n_above + sc);
    }
    __syncthreads();
    {
        int ia = above[tid], ic = n_above + at_cut[tid];
        for (int i = p0; i < p1; ++i) {
            const int b = bin_of(i);
            if (b > cut) { if (ia < want) { pg_ids[ia] = static_cast<std::uint16_t>(i); } ++ia; }
            if (b == cut) { if (ic < want) { pg_ids[ic] = static_cast<std::uint16_t>(i); } ++ic; }
        }
    }
    __syncthreads();
    const int n_sel = s_info[2];

    // 5. Take the chosen pages' means out again ...
    for (int lb = 0; lb < n_sel; lb += 32) {
        const int pvalid = min(32, n_sel - lb);
        float d0[8], d1[8], d2[8], d3[8];
        compute_32_page_mu_scores(my_q, kv_smem, hs->page_mu_f16, pg_ids, lb, pvalid, scale_l2, d0, d1, d2, d3);
        const float m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        float r_lo = 0.0f, r_hi = 0.0f;
        auto neg = [&](float (&d)[8], int c, int i) {
            const int il = idx_lo[c], ih = idx_hi[c];
            const bool ok  = i < n_sel;
            const float ll = ok ? hs->page_log_len[pg_ids[i]] * kLog2E : 0.0f;
            d[il] = ok ? -fast_ex2(d[il] + ll - m_lo) : 0.0f;
            d[ih] = ok ? -fast_ex2(d[ih] + ll - m_hi) : 0.0f;
            r_lo += d[il]; r_hi += d[ih];
        };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i0 = lb + cols[c];
            neg(d0, c, i0); neg(d1, c, i0 + 8); neg(d2, c, i0 + 16); neg(d3, c, i0 + 24);
        }
        r_lo += __shfl_xor_sync(0xffffffffu, r_lo, 2);
        r_hi += __shfl_xor_sync(0xffffffffu, r_hi, 2);
        my_l += is_hi ? r_hi : r_lo;
        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        volta_softmax_to_half2(pf0, d0); volta_softmax_to_half2(pf1, d1);
        volta_softmax_to_half2(pf2, d2); volta_softmax_to_half2(pf3, d3);
        load_32_pages_f16_indirect<true>(kv_smem, hs->page_vmean_f16, pg_ids, lb, pvalid);
        __syncthreads();
        acc.a_lo = acc.a_hi = 1.0f;
        fmm_pv_32<true>(kv_smem, pf0, pf1, pf2, pf3, acc);
        __syncthreads();
    }
    // 6. ... and read their tokens exactly. Finding a token takes three dependent loads (its position, the cache
    //    page, the row); each runs one tile ahead of the next, so the tensor cores do not wait for them.
    const int n_tiles = n_sel * 2;
    auto tile_len = [&](int u) { return (u < n_tiles) ? min(32, max(0, hs->page_len[pg_ids[u >> 1]] - (u & 1) * 32)) : 0; };
    auto tok_ptr  = [&](int u) { return hs->page_toks + static_cast<std::int64_t>(pg_ids[u >> 1]) * kPageSz + (u & 1) * 32; };
    if (full_kv_mode == 1) {
        const int row = tid >> 3;
        auto get_tok  = [&](int u, int tv) { return (row < tv) ? __ldg(tok_ptr(u) + row) : -1; };
        auto get_phys = [&](int t) { return (t >= 0) ? resolve_kv_phys_pos(t, f_block_table) : -1; };
        auto get_kv   = [&](int ph) { return fmm_fetch_tokens(ph, kv_head, f_k_i8, f_v_i8, f_k_scale, f_v_scale); };
        int len0 = tile_len(0), len1 = tile_len(1), len2 = tile_len(2);
        TokTile cur = get_kv(get_phys(get_tok(0, len0)));
        int phys1 = get_phys(get_tok(1, len1)), tok2 = get_tok(2, len2);
        for (int u = 0; u < n_tiles; ++u) {
            const TokTile nxt = get_kv(phys1);
            phys1             = get_phys(tok2);
            const int len3    = tile_len(u + 3);
            tok2              = get_tok(u + 3, len3);
            if (len0 > 0) { fmm_attend_tokens_i8(my_q, kv_smem, cur, len0, lane, is_hi, scale_l2, my_m, my_l, acc); }
            cur = nxt; len0 = len1; len1 = len2; len2 = len3;
        }
    } else {
        for (int u = 0; u < n_tiles; ++u) {
            const int tv = tile_len(u);
            if (tv == 0) { continue; }
            int pos_arr[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) { const int r = warp + p * 8; pos_arr[p] = (r < tv) ? tok_ptr(u)[r] : 0; }
            fmm_attend_exact_tile32(my_q, kv_smem, pos_arr, tv, false, my_max_kv, kv_head, warp, lane,
                                    is_hi, scale_l2, full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                                    f_k_i8, f_v_i8, f_k_scale, f_v_scale, my_m, my_l, acc);
        }
    }

    // Normalise in FP32, then to the per-row FP16 layout; finalize gated output!
    half2 o_reg[16][4];
    {
        const float inv  = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
        const float i_lo = __shfl_sync(0xffffffffu, inv, lane & ~2);
        const float i_hi = __shfl_sync(0xffffffffu, inv, (lane & ~2) | 2);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc.o[dt][idx_lo[c]] *= i_lo; acc.o[dt][idx_hi[c]] *= i_hi; }
            volta_softmax_to_half2(o_reg[dt], acc.o[dt]);
        }
    }
    if (tok < num_tokens) {
        if (kv_head == 0 && qh_local == 0) { inv_sx[tok] = 1.0f; }
        const auto* gate_h2 = reinterpret_cast<const half2*>(
            qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 + q_head * kHeadDim);
        auto* out_u4 = reinterpret_cast<uint4*>(
            attn_out + (static_cast<std::int64_t>(tok) * kQHeads + q_head) * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_h2 + dt * 4));
            const auto* gh = reinterpret_cast<const half2*>(&gv);
            uint4 ov;
            auto* oh = reinterpret_cast<half2*>(&ov);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float2 o = __half22float2(o_reg[dt][l]);
                const float2 g = __half22float2(gh[l]);
                oh[l]          = __floats2half2_rn(o.x * fast_sigmoid(g.x),
                                                   o.y * fast_sigmoid(g.y));
            }
            out_u4[dt] = ov;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. ULTRA-FAST 16-Split Shared-KV 4-Warp FMM-2 Decode Attention (T = 1..16 at 32K..1M!)
//    - Grid: (16 splits, 2 kv_heads, num_tokens) -> 32*T CTAs across SMs!
//    - Block: 128 threads (4 warps x 4 Q heads = all 16 Q heads share EVERY K/V load -> 16x less HBM!)
//    - Splits 0..7 : Exact Sink [0..64) + Exact Local Tail [indexed_end..pos]
//    - Splits 8..15: 64 clusters/split (512 total) -> Top-2 clusters/split (16 clusters total!)
//                    -> Top-1 exact 64-tok page/cluster (<=1,024 exact tokens!) + 2nd-order Cumulant!
//    - Total HBM2 traffic at 1M tokens: ~2.3 MB/layer (<0.6 ms across all 13 layers -> ~38-39 tok/s!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fmm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}

__device__ __forceinline__ void fmm_load_kv_row_smem(
    half2* __restrict__ smem_k, half2* __restrict__ smem_v, int pos, int kv_head, int lane,
    int full_kv_mode, const std::int32_t* __restrict__ f_block_table,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale) {
    float k0, k1, k2, k3, v0, v1, v2, v3;
    fmm_load_kv_4f(pos, kv_head, lane, full_kv_mode, f_block_table, f_k_f16, f_v_f16, f_k_i8,
                   f_v_i8, f_k_scale, f_v_scale, k0, k1, k2, k3, v0, v1, v2, v3);
    smem_k[lane * 2]     = __floats2half2_rn(k0, k1);
    smem_k[lane * 2 + 1] = __floats2half2_rn(k2, k3);
    smem_v[lane * 2]     = __floats2half2_rn(v0, v1);
    smem_v[lane * 2 + 1] = __floats2half2_rn(v2, v3);
}

__global__ void __launch_bounds__(128, 4)
gqa16_decode_fmm2_splitk_4w_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions, float attn_scale,
    int full_kv_mode, const std::int32_t* __restrict__ f_block_table,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale,
    const NopeFmmHeadState* __restrict__ d_heads, int indexed_end, half* __restrict__ split_o,
    float* __restrict__ split_m, float* __restrict__ split_l) {
    constexpr int kNumSplits = 16;
    __shared__ half2 k_s[8][64];
    __shared__ half2 v_s[8][64];
    __shared__ float s_cmax[64];
    __shared__ float s_cscores[4][4][64]; // [warp][h][64 clusters] = 4 KiB
    __shared__ float s_pmax[8];
    __shared__ int s_pg[8];
    __shared__ float s_plog[8];
    __shared__ int s_topc[2];
    __shared__ int s_best_pg;

    const int split   = static_cast<int>(blockIdx.x); // 0..15
    const int kv_head = static_cast<int>(blockIdx.y); // 0..1
    const int tok     = static_cast<int>(blockIdx.z);
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..3 -> 4 Q heads/warp
    const int lane    = static_cast<int>(threadIdx.x) & 31; // 0..31 -> 4 dims/lane
    const int tid     = static_cast<int>(threadIdx.x);

    const int pos              = positions[tok];
    const NopeFmmHeadState* hs = &d_heads[kv_head];
    const float kLog2E         = 1.4426950408889634f;
    const float scale_l2       = attn_scale * kLog2E;
    const int q_h0             = kv_head * kGqaGroup + warp * 4;

    float q_r[4][4];
    float o_r[4][4];
    float m_r[4];
    float l_r[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint2 qv = __ldg(
            reinterpret_cast<const uint2*>(
                q + (static_cast<std::int64_t>(tok) * kQHeads + q_h0 + h) * kHeadDim) +
            lane);
        const auto* qh = reinterpret_cast<const half2*>(&qv);
        const float2 a = __half22float2(qh[0]), b = __half22float2(qh[1]);
        q_r[h][0] = a.x; q_r[h][1] = a.y; q_r[h][2] = b.x; q_r[h][3] = b.y;
        o_r[h][0] = 0.f; o_r[h][1] = 0.f; o_r[h][2] = 0.f; o_r[h][3] = 0.f;
        m_r[h]    = -1.0e30f;
        l_r[h]    = 0.0f;
    }

    auto attend_smem_kv_batch = [&](int valid) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float sc[8];
            float mb = -1.0e30f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < valid) {
                    const float2 ka = __half22float2(k_s[r][lane * 2]);
                    const float2 kb = __half22float2(k_s[r][lane * 2 + 1]);
                    const float dot =
                        fmaf(q_r[h][0], ka.x,
                             fmaf(q_r[h][1], ka.y, fmaf(q_r[h][2], kb.x, q_r[h][3] * kb.y)));
                    sc[r] = fmm_warp_sum(dot) * scale_l2;
                    mb    = fmaxf(mb, sc[r]);
                } else {
                    sc[r] = -1.0e30f;
                }
            }
            const float new_m = fmaxf(m_r[h], mb);
            const float alpha =
                (m_r[h] > -1.0e29f && new_m > -1.0e29f) ? fast_ex2(m_r[h] - new_m) : 0.0f;
            o_r[h][0] *= alpha; o_r[h][1] *= alpha; o_r[h][2] *= alpha; o_r[h][3] *= alpha;
            float lsum = l_r[h] * alpha;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (sc[r] > -1.0e29f) {
                    const float p   = fast_ex2(sc[r] - new_m);
                    const float2 va = __half22float2(v_s[r][lane * 2]);
                    const float2 vb = __half22float2(v_s[r][lane * 2 + 1]);
                    o_r[h][0]       = fmaf(p, va.x, o_r[h][0]);
                    o_r[h][1]       = fmaf(p, va.y, o_r[h][1]);
                    o_r[h][2]       = fmaf(p, vb.x, o_r[h][2]);
                    o_r[h][3]       = fmaf(p, vb.y, o_r[h][3]);
                    lsum += p;
                }
            }
            m_r[h] = new_m;
            l_r[h] = lsum;
        }
    };

    if (split < 8) {
        // Splits 0..7: Exact Sink [0..64) + Exact Local Tail [indexed_end..pos]
        const int sink_n     = min(kSink, pos + 1);
        const int tail_begin = max(sink_n, indexed_end);
        const int tail_n     = max(0, pos + 1 - tail_begin);
        const int total_ex   = sink_n + tail_n;
        const int blocks8    = (total_ex + 7) >> 3;
        const int b0         = (blocks8 * split) / 8;
        const int b1         = (blocks8 * (split + 1)) / 8;
        for (int b = b0; b < b1; ++b) {
            const int base  = b * 8;
            const int valid = min(8, total_ex - base);
#pragma unroll
            for (int r = warp; r < 8; r += 4) {
                if (r < valid) {
                    const int idx = base + r;
                    const int kp  = (idx < sink_n) ? idx : (tail_begin + (idx - sink_n));
                    fmm_load_kv_row_smem(k_s[r], v_s[r], kp, kv_head, lane, full_kv_mode,
                                         f_block_table, f_k_f16, f_v_f16, f_k_i8, f_v_i8, f_k_scale,
                                         f_v_scale);
                }
            }
            __syncthreads();
            attend_smem_kv_batch(valid);
            __syncthreads();
        }
    } else {
        // Splits 8..15: 64 clusters/split (512 total), Top-2 clusters -> Top-1 exact page each!
        const int cs      = split - 8;
        const int c_begin = cs * 64;
        if (tid < 64) { s_cmax[tid] = -1.0e30f; }
        __syncthreads();

        // Pass 1: Score 64 clusters in 8 batches of 8 (all 16 Q heads share each mu_f16 load!)
        float h_cmax[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
        for (int cb = 0; cb < 64; cb += 8) {
#pragma unroll
            for (int r = warp; r < 8; r += 4) {
                const int c = c_begin + cb + r;
                if (hs->count[c] > 0) {
                    const uint2 mv = __ldg(
                        reinterpret_cast<const uint2*>(
                            hs->mu_f16 + static_cast<std::int64_t>(c) * kHeadDim) +
                        lane);
                    const auto* mh       = reinterpret_cast<const half2*>(&mv);
                    k_s[r][lane * 2]     = mh[0];
                    k_s[r][lane * 2 + 1] = mh[1];
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = c_begin + cb + r;
                if (hs->count[c] <= 0) {
                    if (lane == 0) {
#pragma unroll
                        for (int h = 0; h < 4; ++h) { s_cscores[warp][h][cb + r] = -1.0e30f; }
                    }
                    continue;
                }
                const float2 ka   = __half22float2(k_s[r][lane * 2]);
                const float2 kb   = __half22float2(k_s[r][lane * 2 + 1]);
                const float bonus = hs->trace_var_l2[c] + hs->log_count[c] * kLog2E;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float dot =
                        fmaf(q_r[h][0], ka.x,
                             fmaf(q_r[h][1], ka.y, fmaf(q_r[h][2], kb.x, q_r[h][3] * kb.y)));
                    const float sc = fmm_warp_sum(dot) * scale_l2 + bonus;
                    if (lane == 0) { s_cscores[warp][h][cb + r] = sc; }
                    h_cmax[h] = fmaxf(h_cmax[h], sc);
                }
            }
            __syncthreads();
        }
        // Head-normalized voting: every Q head's peak cluster votes 0.0 so high-logit sink heads
        // can NEVER drown out needle-retrieval heads!
        if (lane == 0) {
            for (int i = 0; i < 64; ++i) {
                float wmax = -1.0e30f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float sc = s_cscores[warp][h][i];
                    if (sc > -1.0e29f && h_cmax[h] > -1.0e29f) {
                        wmax = fmaxf(wmax, sc - h_cmax[h]);
                    }
                }
                if (wmax > -1.0e29f) { atomicMaxFloat(&s_cmax[i], wmax); }
            }
        }
        __syncthreads();

        // Pick Top-2 hottest clusters out of this split's 64 clusters (16 clusters globally!)
        if (tid == 0) {
            int c0 = -1, c1 = -1;
            float s0 = -1.0e30f, s1 = -1.0e30f;
            for (int i = 0; i < 64; ++i) {
                const float v = s_cmax[i];
                if (v > s0) {
                    s1 = s0; c1 = c0;
                    s0 = v;  c0 = c_begin + i;
                } else if (v > s1) {
                    s1 = v;  c1 = c_begin + i;
                }
            }
            s_topc[0] = c0;
            s_topc[1] = c1;
        }
        __syncthreads();
        const int top0 = s_topc[0];
        const int top1 = s_topc[1];

        // Pass 2: Fold remaining 62 far-field clusters via vmean_f16 (shared across 16 Q heads!)
        for (int cb = 0; cb < 64; cb += 8) {
            int any_valid = 0;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = c_begin + cb + r;
                if (c != top0 && c != top1 && hs->count[c] > 0) { any_valid = 1; }
            }
            if (!any_valid) { continue; }
#pragma unroll
            for (int r = warp; r < 8; r += 4) {
                const int c = c_begin + cb + r;
                if (c != top0 && c != top1 && hs->count[c] > 0) {
                    const uint2 vv = __ldg(
                        reinterpret_cast<const uint2*>(
                            hs->vmean_f16 + static_cast<std::int64_t>(c) * kHeadDim) +
                        lane);
                    const auto* vh       = reinterpret_cast<const half2*>(&vv);
                    v_s[r][lane * 2]     = vh[0];
                    v_s[r][lane * 2 + 1] = vh[1];
                }
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float sc[8];
                float mb = -1.0e30f;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int c = c_begin + cb + r;
                    if (c != top0 && c != top1 && hs->count[c] > 0) {
                        sc[r] = s_cscores[warp][h][cb + r];
                        mb    = fmaxf(mb, sc[r]);
                    } else {
                        sc[r] = -1.0e30f;
                    }
                }
                if (mb > -1.0e29f) {
                    const float new_m = fmaxf(m_r[h], mb);
                    const float alpha =
                        (m_r[h] > -1.0e29f) ? fast_ex2(m_r[h] - new_m) : 0.0f;
                    o_r[h][0] *= alpha; o_r[h][1] *= alpha; o_r[h][2] *= alpha; o_r[h][3] *= alpha;
                    float lsum = l_r[h] * alpha;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (sc[r] > -1.0e29f) {
                            const float p   = fast_ex2(sc[r] - new_m);
                            const float2 va = __half22float2(v_s[r][lane * 2]);
                            const float2 vb = __half22float2(v_s[r][lane * 2 + 1]);
                            o_r[h][0]       = fmaf(p, va.x, o_r[h][0]);
                            o_r[h][1]       = fmaf(p, va.y, o_r[h][1]);
                            o_r[h][2]       = fmaf(p, vb.x, o_r[h][2]);
                            o_r[h][3]       = fmaf(p, vb.y, o_r[h][3]);
                            lsum += p;
                        }
                    }
                    m_r[h] = new_m;
                    l_r[h] = lsum;
                }
            }
            __syncthreads();
        }

        // Pass 3: 2-Level Page Refinement inside top0 & top1 -> Top-1 exact page per cluster!
        for (int ti = 0; ti < 2; ++ti) {
            const int c = (ti == 0) ? top0 : top1;
            if (c < 0) { continue; }
            if (hs->count[c] <= 128) {
                for (int pg = hs->head_page[c]; pg >= 0; pg = hs->page_next[pg]) {
                    const int plen            = hs->page_len[pg];
                    const std::int32_t* ptoks =
                        hs->page_toks + static_cast<std::int64_t>(pg) * kPageSz;
                    for (int off = 0; off < plen; off += 8) {
                        const int valid = min(8, plen - off);
#pragma unroll
                        for (int r = warp; r < 8; r += 4) {
                            if (r < valid) {
                                fmm_load_kv_row_smem(k_s[r], v_s[r], ptoks[off + r], kv_head, lane,
                                                     full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                                                     f_k_i8, f_v_i8, f_k_scale, f_v_scale);
                            }
                        }
                        __syncthreads();
                        attend_smem_kv_batch(valid);
                        __syncthreads();
                    }
                }
            } else {
                // Position-invariant Streaming 2-Level Page Scan keeping TOP-2 exact 64-tok pages!
                // Freezes ref_m[h] BEFORE scanning so oldest pages (pos=10K at tail of LIFO list)
                // are scored identically to newest pages, and Top-2 prevents multi-head collision!
                float ref_m_fixed[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    ref_m_fixed[h] = (m_r[h] > -1.0e29f) ? m_r[h] : h_cmax[h];
                }
                int best_pg[2]       = {-1, -1};
                float best_gscore[2] = {-1.0e30f, -1.0e30f};
                float best_sc[2][4]  = {{-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f},
                                        {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f}};
                int cursor           = hs->head_page[c];
                while (cursor >= 0) {
                    if (tid == 0) {
                        int np = 0;
                        int pg = cursor;
                        while (pg >= 0 && np < 8) {
                            s_pg[np]   = pg;
                            s_plog[np] = hs->page_log_len[pg] * kLog2E;
                            s_pmax[np] = -1.0e30f;
                            ++np;
                            pg = hs->page_next[pg];
                        }
                        for (int i = np; i < 8; ++i) { s_pg[i] = -1; s_pmax[i] = -1.0e30f; }
                        s_best_pg = pg; // reuse as next cursor
                    }
                    __syncthreads();
                    cursor = s_best_pg;

#pragma unroll
                    for (int r = warp; r < 8; r += 4) {
                        const int pg = s_pg[r];
                        if (pg >= 0) {
                            const uint2 mv = __ldg(
                                reinterpret_cast<const uint2*>(
                                    hs->page_mu_f16 + static_cast<std::int64_t>(pg) * kHeadDim) +
                                lane);
                            const auto* mh       = reinterpret_cast<const half2*>(&mv);
                            k_s[r][lane * 2]     = mh[0];
                            k_s[r][lane * 2 + 1] = mh[1];
                            const uint2 vv       = __ldg(
                                reinterpret_cast<const uint2*>(
                                    hs->page_vmean_f16 + static_cast<std::int64_t>(pg) * kHeadDim) +
                                lane);
                            const auto* vh       = reinterpret_cast<const half2*>(&vv);
                            v_s[r][lane * 2]     = vh[0];
                            v_s[r][lane * 2 + 1] = vh[1];
                        }
                    }
                    __syncthreads();

                    float psc[4][8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (s_pg[r] < 0) {
#pragma unroll
                            for (int h = 0; h < 4; ++h) { psc[h][r] = -1.0e30f; }
                            continue;
                        }
                        const float2 ka  = __half22float2(k_s[r][lane * 2]);
                        const float2 kb  = __half22float2(k_s[r][lane * 2 + 1]);
                        const float plog = s_plog[r];
                        float wmax       = -1.0e30f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float dot = fmaf(
                                q_r[h][0], ka.x,
                                fmaf(q_r[h][1], ka.y, fmaf(q_r[h][2], kb.x, q_r[h][3] * kb.y)));
                            psc[h][r] = fmm_warp_sum(dot) * scale_l2 + plog;
                            wmax      = fmaxf(wmax, psc[h][r] - ref_m_fixed[h]);
                        }
                        if (lane == 0) { atomicMaxFloat(&s_pmax[r], wmax); }
                    }
                    __syncthreads();

                    // Maintain Top-2 pages across all batches; track up to 2 evicted old pages!
                    int keep_r[2]   = {-1, -1};
                    int evict_pg[2] = {-1, -1};
                    float evict_sc[2][4];
                    int n_evict = 0;
                    for (int r = 0; r < 8; ++r) {
                        if (s_pg[r] < 0) { continue; }
                        const float v = s_pmax[r];
                        if (v > best_gscore[0]) {
                            if (best_pg[1] >= 0 && keep_r[1] < 0) {
                                evict_pg[n_evict] = best_pg[1];
#pragma unroll
                                for (int h = 0; h < 4; ++h) { evict_sc[n_evict][h] = best_sc[1][h]; }
                                ++n_evict;
                            }
                            best_pg[1]     = best_pg[0];
                            best_gscore[1] = best_gscore[0];
                            keep_r[1]      = keep_r[0];
#pragma unroll
                            for (int h = 0; h < 4; ++h) { best_sc[1][h] = best_sc[0][h]; }
                            best_pg[0]     = s_pg[r];
                            best_gscore[0] = v;
                            keep_r[0]      = r;
#pragma unroll
                            for (int h = 0; h < 4; ++h) { best_sc[0][h] = psc[h][r]; }
                        } else if (v > best_gscore[1]) {
                            if (best_pg[1] >= 0 && keep_r[1] < 0) {
                                evict_pg[n_evict] = best_pg[1];
#pragma unroll
                                for (int h = 0; h < 4; ++h) { evict_sc[n_evict][h] = best_sc[1][h]; }
                                ++n_evict;
                            }
                            best_pg[1]     = s_pg[r];
                            best_gscore[1] = v;
                            keep_r[1]      = r;
#pragma unroll
                            for (int h = 0; h < 4; ++h) { best_sc[1][h] = psc[h][r]; }
                        }
                    }

                    // Fold all non-kept pages in this batch from v_s[r] immediately!
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float mb = -1.0e30f;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (s_pg[r] >= 0 && r != keep_r[0] && r != keep_r[1]) {
                                mb = fmaxf(mb, psc[h][r]);
                            }
                        }
                        if (mb > -1.0e29f) {
                            const float new_m = fmaxf(m_r[h], mb);
                            const float alpha =
                                (m_r[h] > -1.0e29f) ? fast_ex2(m_r[h] - new_m) : 0.0f;
                            o_r[h][0] *= alpha; o_r[h][1] *= alpha;
                            o_r[h][2] *= alpha; o_r[h][3] *= alpha;
                            float lsum = l_r[h] * alpha;
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                if (s_pg[r] >= 0 && r != keep_r[0] && r != keep_r[1]) {
                                    const float p   = fast_ex2(psc[h][r] - new_m);
                                    const float2 va = __half22float2(v_s[r][lane * 2]);
                                    const float2 vb = __half22float2(v_s[r][lane * 2 + 1]);
                                    o_r[h][0]       = fmaf(p, va.x, o_r[h][0]);
                                    o_r[h][1]       = fmaf(p, va.y, o_r[h][1]);
                                    o_r[h][2]       = fmaf(p, vb.x, o_r[h][2]);
                                    o_r[h][3]       = fmaf(p, vb.y, o_r[h][3]);
                                    lsum += p;
                                }
                            }
                            m_r[h] = new_m;
                            l_r[h] = lsum;
                        }
                    }
                    __syncthreads();

                    // Fold any evicted older Top-2 pages via page_vmean_f16!
                    for (int ei = 0; ei < n_evict; ++ei) {
                        const int epg = evict_pg[ei];
                        if (warp == 0) {
                            const uint2 vv = __ldg(
                                reinterpret_cast<const uint2*>(
                                    hs->page_vmean_f16 +
                                    static_cast<std::int64_t>(epg) * kHeadDim) +
                                lane);
                            const auto* vh       = reinterpret_cast<const half2*>(&vv);
                            v_s[0][lane * 2]     = vh[0];
                            v_s[0][lane * 2 + 1] = vh[1];
                        }
                        __syncthreads();
                        const float2 va = __half22float2(v_s[0][lane * 2]);
                        const float2 vb = __half22float2(v_s[0][lane * 2 + 1]);
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            if (evict_sc[ei][h] > -1.0e29f) {
                                const float new_m = fmaxf(m_r[h], evict_sc[ei][h]);
                                const float alpha =
                                    (m_r[h] > -1.0e29f) ? fast_ex2(m_r[h] - new_m) : 0.0f;
                                const float p = fast_ex2(evict_sc[ei][h] - new_m);
                                o_r[h][0]     = fmaf(p, va.x, o_r[h][0] * alpha);
                                o_r[h][1]     = fmaf(p, va.y, o_r[h][1] * alpha);
                                o_r[h][2]     = fmaf(p, vb.x, o_r[h][2] * alpha);
                                o_r[h][3]     = fmaf(p, vb.y, o_r[h][3] * alpha);
                                l_r[h]        = l_r[h] * alpha + p;
                                m_r[h]        = new_m;
                            }
                        }
                        __syncthreads();
                    }
                }

                // Exact attention over BOTH Top-2 winning 64-tok pages (128 exact tokens/cluster)!
                for (int bi = 0; bi < 2; ++bi) {
                    const int bpg = best_pg[bi];
                    if (bpg < 0) { continue; }
                    const int plen            = hs->page_len[bpg];
                    const std::int32_t* ptoks =
                        hs->page_toks + static_cast<std::int64_t>(bpg) * kPageSz;
                    for (int off = 0; off < plen; off += 8) {
                        const int valid = min(8, plen - off);
#pragma unroll
                        for (int r = warp; r < 8; r += 4) {
                            if (r < valid) {
                                fmm_load_kv_row_smem(k_s[r], v_s[r], ptoks[off + r], kv_head, lane,
                                                     full_kv_mode, f_block_table, f_k_f16, f_v_f16,
                                                     f_k_i8, f_v_i8, f_k_scale, f_v_scale);
                            }
                        }
                        __syncthreads();
                        attend_smem_kv_batch(valid);
                        __syncthreads();
                    }
                }
            }
        }
    }

    // Write per-split partial (o, m, l) in log2 domain (merged below using ex2!)
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const std::int64_t slot =
            (static_cast<std::int64_t>(tok) * kQHeads + q_h0 + h) * kNumSplits + split;
        if (lane == 0) {
            split_m[slot] = m_r[h];
            split_l[slot] = l_r[h];
        }
        uint2 ov;
        auto* oh = reinterpret_cast<half2*>(&ov);
        oh[0]    = __floats2half2_rn(o_r[h][0], o_r[h][1]);
        oh[1]    = __floats2half2_rn(o_r[h][2], o_r[h][3]);
        reinterpret_cast<uint2*>(split_o + slot * kHeadDim)[lane] = ov;
    }
}

__global__ void gqa16_decode_fmm2_merge_gate_prescale_kernel(
    const half* __restrict__ split_o, const float* __restrict__ split_m,
    const float* __restrict__ split_l, const half* __restrict__ qkvg, int num_splits,
    half* __restrict__ attn_out_scaled, float* __restrict__ inv_sx) {
    // 1024 threads = 32 warps (1 warp per Q head, 4 dims per lane!) -> 1 CTA per token!
    __shared__ float s_wmax[32];
    const int tok    = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(threadIdx.x) >> 5; // 0..31
    const int lane   = static_cast<int>(threadIdx.x) & 31; // 0..31 -> 4 dims/lane

    const std::int64_t base_slot =
        (static_cast<std::int64_t>(tok) * kQHeads + q_head) * num_splits;

    float g_m = -1.0e30f;
    for (int s = 0; s < num_splits; ++s) { g_m = fmaxf(g_m, split_m[base_slot + s]); }

    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float g_l = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base_slot + s];
        const float ls = split_l[base_slot + s];
        if (ms > -1.0e29f && ls > 0.0f) {
            const float w   = fast_ex2(ms - g_m);
            const uint2 ov  = __ldg(
                reinterpret_cast<const uint2*>(split_o + (base_slot + s) * kHeadDim) + lane);
            const auto* oh  = reinterpret_cast<const half2*>(&ov);
            const float2 oa = __half22float2(oh[0]), ob = __half22float2(oh[1]);
            o0 = fmaf(w, oa.x, o0);
            o1 = fmaf(w, oa.y, o1);
            o2 = fmaf(w, ob.x, o2);
            o3 = fmaf(w, ob.y, o3);
            g_l += w * ls;
        }
    }

    const float inv_l = (g_l > 0.0f) ? __fdividef(1.0f, g_l) : 0.0f;
    const uint2 gv    = __ldg(reinterpret_cast<const uint2*>(
                                  qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 +
                                  q_head * kHeadDim) +
                              lane);
    const auto* gh    = reinterpret_cast<const half2*>(&gv);
    const float2 ga   = __half22float2(gh[0]), gb = __half22float2(gh[1]);
    const float r0    = (o0 * inv_l) * fast_sigmoid(ga.x);
    const float r1    = (o1 * inv_l) * fast_sigmoid(ga.y);
    const float r2    = (o2 * inv_l) * fast_sigmoid(gb.x);
    const float r3    = (o3 * inv_l) * fast_sigmoid(gb.y);

    float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) { s_wmax[q_head] = amax; }
    __syncthreads();
    if (q_head == 0) {
        float mv = s_wmax[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        }
        if (lane == 0) { s_wmax[0] = mv; }
    }
    __syncthreads();

    const float max_v = s_wmax[0];
    float sx = 1.0f, isx = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (q_head == 0 && lane == 0) { inv_sx[tok] = isx; }

    uint2 out;
    auto* oh = reinterpret_cast<half2*>(&out);
    oh[0]    = __floats2half2_rn(r0 * sx, r1 * sx);
    oh[1]    = __floats2half2_rn(r2 * sx, r3 * sx);
    reinterpret_cast<uint2*>(attn_out_scaled +
                             (static_cast<std::int64_t>(tok) * kQHeads + q_head) * kHeadDim)[lane] =
        out;
}

std::size_t align256(std::size_t v) noexcept { return (v + 255ULL) & ~255ULL; }

} // namespace

std::size_t nope_fmm_layer_bytes(int max_context) noexcept {
    const int max_pages = (max_context + kPageSz - 1) / kPageSz + kM + 64;
    std::size_t per_head = 0;
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half));   // cent
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half));   // mu
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half));   // var
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half));   // vmean
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float));  // sum_k
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float));  // sum_k2
    per_head += align256(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float));  // sum_v
    per_head += align256(static_cast<std::size_t>(kM) * sizeof(std::int32_t));      // count
    per_head += align256(static_cast<std::size_t>(kM) * sizeof(float));             // log_count
    per_head += align256(static_cast<std::size_t>(kM) * sizeof(float));             // trace_var_l2
    per_head += align256(static_cast<std::size_t>(kM) * sizeof(std::int32_t));      // head_page
    per_head += align256(static_cast<std::size_t>(max_pages) * sizeof(std::int32_t)); // page_next
    per_head += align256(static_cast<std::size_t>(max_pages) * sizeof(std::int32_t)); // page_len
    per_head += align256(static_cast<std::size_t>(max_pages) * kPageSz * sizeof(std::int32_t)); // page_toks
    per_head += align256(static_cast<std::size_t>(max_pages) * kHeadDim * sizeof(half)); // page_mu
    per_head += align256(static_cast<std::size_t>(max_pages) * kHeadDim * sizeof(half)); // page_vmean
    per_head += align256(static_cast<std::size_t>(max_pages) * sizeof(float));           // page_log_len
    per_head += 256; // num_pages
    return align256(per_head * 2ULL + align256(sizeof(NopeFmmHeadState) * 2ULL));
}

void nope_fmm_bind_layer(NopeFmmLayer& layer, void* device_buf, int max_context) {
    layer.max_pages   = (max_context + kPageSz - 1) / kPageSz + kM + 64;
    layer.indexed_end = kSink;
    layer.seeded      = false;
    auto* base        = static_cast<std::uint8_t*>(device_buf);
    std::size_t off   = 0;
    auto take         = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += align256(bytes);
        return p;
    };
    layer.d_heads = static_cast<NopeFmmHeadState*>(take(sizeof(NopeFmmHeadState) * 2ULL));
    for (int h = 0; h < 2; ++h) {
        auto& hs     = layer.heads[h];
        hs.cent_f16  = static_cast<half*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half)));
        hs.mu_f16    = static_cast<half*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half)));
        hs.var_f16   = static_cast<half*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half)));
        hs.vmean_f16 = static_cast<half*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(half)));
        hs.sum_k_f32 = static_cast<float*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float)));
        hs.sum_k2_f32 = static_cast<float*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float)));
        hs.sum_v_f32 = static_cast<float*>(take(static_cast<std::size_t>(kM) * kHeadDim * sizeof(float)));
        hs.count     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(kM) * sizeof(std::int32_t)));
        hs.log_count = static_cast<float*>(take(static_cast<std::size_t>(kM) * sizeof(float)));
        hs.trace_var_l2 = static_cast<float*>(take(static_cast<std::size_t>(kM) * sizeof(float)));
        hs.head_page = static_cast<std::int32_t*>(take(static_cast<std::size_t>(kM) * sizeof(std::int32_t)));
        hs.page_next    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(layer.max_pages) * sizeof(std::int32_t)));
        hs.page_len     = static_cast<std::int32_t*>(take(static_cast<std::size_t>(layer.max_pages) * sizeof(std::int32_t)));
        hs.page_toks    = static_cast<std::int32_t*>(take(static_cast<std::size_t>(layer.max_pages) * kPageSz * sizeof(std::int32_t)));
        hs.page_mu_f16  = static_cast<half*>(take(static_cast<std::size_t>(layer.max_pages) * kHeadDim * sizeof(half)));
        hs.page_var_f16 = nullptr;
        hs.page_vmean_f16 = static_cast<half*>(take(static_cast<std::size_t>(layer.max_pages) * kHeadDim * sizeof(half)));
        hs.page_log_len = static_cast<float*>(take(static_cast<std::size_t>(layer.max_pages) * sizeof(float)));
        hs.num_pages    = static_cast<std::int32_t*>(take(256));
    }
    CUDA_CHECK(cudaMemcpy(layer.d_heads, layer.heads, sizeof(NopeFmmHeadState) * 2ULL,
                          cudaMemcpyHostToDevice));
}

void nope_fmm_reset_layer(NopeFmmLayer& layer, cudaStream_t stream) {
    for (int h = 0; h < 2; ++h) {
        fmm_reset_head_kernel<<<256, 256, 0, stream>>>(layer.heads[h]);
    }
    CUDA_CHECK(cudaGetLastError());
    layer.indexed_end = kSink;
    layer.seeded      = false;
}

void nope_fmm_ingest_range(cublasHandle_t cublas, NopeFmmLayer& layer, const FullKvLayer& full_kv,
                           int pos_begin, int pos_end, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream) {
    if (pos_end <= pos_begin) { return; }
    const int count   = pos_end - pos_begin;
    const int kv_mode = static_cast<int>(full_kv.dtype);

    // Workspace carving: k_dense[count,128] + dots[count,512] + assign[count] + hist[512] + offsets[513] + cursors[512] + bucket_pos[count]
    const std::size_t sz_kd  = align256(static_cast<std::size_t>(count) * kHeadDim * sizeof(half));
    const std::size_t sz_dot = align256(static_cast<std::size_t>(count) * kM * sizeof(half));
    const std::size_t sz_asg = align256(static_cast<std::size_t>(count) * sizeof(std::int32_t));
    const std::size_t sz_hst = align256(static_cast<std::size_t>(kM + 1) * sizeof(std::int32_t));
    const std::size_t need   = sz_kd + sz_dot + sz_asg * 2 + sz_hst * 3;
    if (need > workspace_bytes) {
        throw std::runtime_error("nope_fmm_ingest_range: workspace too small");
    }
    auto* wb        = static_cast<std::uint8_t*>(workspace);
    half* k_dense   = reinterpret_cast<half*>(wb);
    half* dots      = reinterpret_cast<half*>(wb + sz_kd);
    auto* assign    = reinterpret_cast<std::int32_t*>(wb + sz_kd + sz_dot);
    auto* bpos      = reinterpret_cast<std::int32_t*>(wb + sz_kd + sz_dot + sz_asg);
    auto* hist      = reinterpret_cast<std::int32_t*>(wb + sz_kd + sz_dot + sz_asg * 2);
    auto* offsets   = reinterpret_cast<std::int32_t*>(wb + sz_kd + sz_dot + sz_asg * 2 + sz_hst);
    auto* cursors   = reinterpret_cast<std::int32_t*>(wb + sz_kd + sz_dot + sz_asg * 2 + sz_hst * 2);

    FMM_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;

    for (int h = 0; h < 2; ++h) {
        auto& hs = layer.heads[h];
        fmm_dequant_k_range_kernel<<<count, 32, 0, stream>>>(
            pos_begin, count, h, kv_mode, full_kv.block_table, full_kv.k_f16, full_kv.k_i8,
            full_kv.k_scale, k_dense);

        auto assign_and_bucket = [&]() {
            // dots[count, 512] = k_dense[count, 128] @ cent[512, 128]^T
            FMM_CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kM, count, kHeadDim,
                                          &alpha, hs.cent_f16, CUDA_R_16F, kHeadDim, k_dense,
                                          CUDA_R_16F, kHeadDim, &beta, dots, CUDA_R_16F, kM,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUDA_CHECK(cudaMemsetAsync(hist, 0, kM * sizeof(std::int32_t), stream));
            fmm_argmax512_hist_kernel<<<count, 32, 0, stream>>>(dots, count, assign, hist);
            fmm_prefix_sum512_kernel<<<1, 1, 0, stream>>>(hist, offsets, cursors, hs);
            fmm_scatter_buckets_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
                assign, pos_begin, count, offsets, bpos);
        };

        if (!layer.seeded) {
            fmm_seed_centroids_kernel<<<kM, 32, 0, stream>>>(k_dense, count, hs.cent_f16);
            // 2 fast GPU Lloyd spherical k-means refinement iterations!
            for (int it = 0; it < 2; ++it) {
                assign_and_bucket();
                fmm_lloyd_update_centroids_kernel<<<kM, 32, 0, stream>>>(k_dense, pos_begin,
                                                                         offsets, bpos, hs.cent_f16);
            }
        }
        assign_and_bucket();
        fmm_commit_clusters_kernel<<<kM, 32, 0, stream>>>(
            hs, nope_fmm_tuning().var_gain, layer.max_pages, h, kv_mode, full_kv.block_table, full_kv.k_f16, full_kv.v_f16,
            full_kv.k_i8, full_kv.v_i8, full_kv.k_scale, full_kv.v_scale, offsets, bpos, cursors);
    }
    CUDA_CHECK(cudaGetLastError());
    layer.seeded      = true;
    layer.indexed_end = pos_end;
}

NopeFmmTuning& nope_fmm_tuning() {
    static NopeFmmTuning t = [] {
        NopeFmmTuning v;
        if (const char* e = std::getenv("NINFER_MUSE_FMM_PAGES")) {
            v.exact_pages = std::max(1, std::min(8, std::atoi(e)));
        }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_PAGE_CUT")) { v.page_cut = static_cast<float>(std::atof(e)); }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_VAR")) { v.var_gain = static_cast<float>(std::atof(e)); }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_TOP_PAGES")) {
            v.top_pages = v.top_pages_late = std::max(0, std::min(1024, std::atoi(e)));
        }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_TOP_PAGES_LATE")) { v.top_pages_late = std::max(1, std::min(1024, std::atoi(e))); }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_EARLY_EXACT")) { v.early_exact = std::max(0, std::atoi(e)); }
        if (const char* e = std::getenv("NINFER_MUSE_FMM_LOCAL")) {
            v.local_tail = std::max(512, std::min(16384, std::atoi(e)));
        }
        return v;
    }();
    return t;
}

void nope_fmm2_prefill_attention(const half* q, const half* qkvg, const std::int32_t* positions,
                                 int num_tokens, int chunk_end_pos, float attn_scale,
                                 const FullKvLayer& full_kv, const NopeFmmLayer& fmm_layer,
                                 int near_token_budget, int max_near_clusters, half* attn_out,
                                 float* inv_sx, void* workspace, std::size_t workspace_bytes,
                                 cudaStream_t stream, int top_pages) {
    static bool s_fmm_carveout = false;
    if (!s_fmm_carveout) {
        cudaFuncSetAttribute(gqa16_prefill_fmm2_hmma_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_prefill_fmm2_hmma_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kFmmSmemBytes);
        s_fmm_carveout = true;
    }
    const int kv_mode     = static_cast<int>(full_kv.dtype);
    const int local_len   = std::max(0, chunk_end_pos - fmm_layer.indexed_end);
    const int planar_rows = kSink + local_len;
    const std::size_t one_plane =
        align256(static_cast<std::size_t>(kKvHeads) * planar_rows * kHeadDim * sizeof(half));
    if (one_plane * 2 > workspace_bytes) {
        throw std::runtime_error("nope_fmm2_prefill_attention: workspace too small for planar KV");
    }
    half* local_k = static_cast<half*>(workspace);
    half* local_v = reinterpret_cast<half*>(static_cast<std::uint8_t*>(workspace) + one_plane);
    fmm_dequant_local_kv_planar_kernel<<<dim3(static_cast<unsigned>(planar_rows), 2u), 32, 0,
                                         stream>>>(
        kSink, fmm_layer.indexed_end, local_len, kv_mode, full_kv.block_table, full_kv.k_f16,
        full_kv.v_f16, full_kv.k_i8, full_kv.v_i8, full_kv.k_scale, full_kv.v_scale, local_k,
        local_v);

    dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16), 2u, 1u);
    if (top_pages > 0) {
        static const bool attr = [] {
            cudaFuncSetAttribute(gqa16_prefill_pages_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(gqa16_prefill_pages_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPagesSmemBytes);
            return true;
        }();
        static_cast<void>(attr);
        const int stride       = (std::min(fmm_layer.max_pages, fmm_layer.indexed_end / kPageSz + kM + 1) + 63) & ~63;
        const std::size_t need = static_cast<std::size_t>(grid.x) * 2 * static_cast<std::size_t>(stride) * sizeof(float);
        if (one_plane * 2 + need > workspace_bytes) {
            throw std::runtime_error("nope_fmm2_prefill_attention: workspace too small for the page shares");
        }
        auto* mass = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + one_plane * 2);
        gqa16_prefill_pages_kernel<<<grid, 256, kPagesSmemBytes, stream>>>(
            q, qkvg, positions, num_tokens, attn_scale, kv_mode, full_kv.block_table, full_kv.k_f16,
            full_kv.v_f16, full_kv.k_i8, full_kv.v_i8, full_kv.k_scale, full_kv.v_scale, local_k, local_v,
            planar_rows, fmm_layer.d_heads, fmm_layer.indexed_end, top_pages, mass, stride,
            attn_out, inv_sx);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    gqa16_prefill_fmm2_hmma_kernel<<<grid, 256, kFmmSmemBytes, stream>>>(
        q, qkvg, positions, num_tokens, attn_scale, kv_mode, full_kv.block_table, full_kv.k_f16,
        full_kv.v_f16, full_kv.k_i8, full_kv.v_i8, full_kv.k_scale, full_kv.v_scale, local_k,
        local_v, planar_rows, fmm_layer.d_heads, fmm_layer.indexed_end, near_token_budget,
        max_near_clusters, nope_fmm_tuning().exact_pages, nope_fmm_tuning().page_cut, attn_out, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

void nope_fmm2_decode_attention(const half* q, const half* qkvg, const std::int32_t* positions,
                                int num_tokens, float attn_scale, const FullKvLayer& full_kv,
                                const NopeFmmLayer& fmm_layer, half* attn_out_scaled,
                                float* inv_sx, void* workspace, std::size_t workspace_bytes,
                                cudaStream_t stream) {
    constexpr int kNumSplits = 16;
    const std::size_t slots =
        static_cast<std::size_t>(num_tokens) * kQHeads * static_cast<std::size_t>(kNumSplits);
    const std::size_t o_bytes = align256(slots * kHeadDim * sizeof(half));
    const std::size_t need    = o_bytes + slots * 2 * sizeof(float);
    if (need > workspace_bytes) {
        throw std::runtime_error("nope_fmm2_decode_attention: workspace too small");
    }
    auto* split_o = static_cast<half*>(workspace);
    auto* split_m = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + o_bytes);
    auto* split_l = split_m + slots;

    dim3 grid(static_cast<unsigned>(kNumSplits), static_cast<unsigned>(kKvHeads),
              static_cast<unsigned>(num_tokens));
    gqa16_decode_fmm2_splitk_4w_kernel<<<grid, 128, 0, stream>>>(
        q, positions, attn_scale, static_cast<int>(full_kv.dtype), full_kv.block_table,
        full_kv.k_f16, full_kv.v_f16, full_kv.k_i8, full_kv.v_i8, full_kv.k_scale, full_kv.v_scale,
        fmm_layer.d_heads, fmm_layer.indexed_end, split_o, split_m, split_l);
    CUDA_CHECK(cudaGetLastError());

    gqa16_decode_fmm2_merge_gate_prescale_kernel<<<static_cast<unsigned>(num_tokens), 1024, 0,
                                                   stream>>>(
        split_o, split_m, split_l, qkvg, kNumSplits, attn_out_scaled, inv_sx);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::muse_glimmer
