#include "ninfer/ops/muse_glimmer.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::muse_glimmer {
namespace {

using ninfer::ops::volta_load_k;
using ninfer::ops::volta_load_qp;
using ninfer::ops::volta_load_v;
using ninfer::ops::volta_mma_pv;
using ninfer::ops::volta_mma_qk;
using ninfer::ops::volta_softmax_to_half2;

constexpr int kHeadDim         = 128;
constexpr int kQHeads          = 32;
constexpr int kKvHeads         = 2;
constexpr int kGqaGroup        = kQHeads / kKvHeads; // 16
constexpr int kSmemStrideH2    = 65;                 // 64 half2 + 1 pad -> gcd(65,32)=1 -> ZERO bank conflicts!
constexpr int kSmemStride16H2  = 68;                 // 68 half2 = 272 B (16B aligned -> LDS.128 + ZERO bank conflicts!)

__device__ __forceinline__ float fast_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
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

__device__ __forceinline__ void load_kv_row_warp(half2* __restrict__ smem_row, int pos, int kv_head,
                                                 int lane, const half* __restrict__ s_ring,
                                                 int s_mask, int full_kv_mode, bool is_v,
                                                 const std::int32_t* __restrict__ f_block_table,
                                                 const half* __restrict__ f_f16,
                                                 const std::int8_t* __restrict__ f_i8,
                                                 const half* __restrict__ f_scale);

// ---------------------------------------------------------------------------
// 1A. 100%-ACTIVE-LANE SIMT WARP-PER-4-QHEADS T=1 FLASHDECODING!
//     + Interleaved Reverse-Order Exact Interval-Box Pruning for NoPE Full Layers!
//     - 4 warps/CTA (128 threads) = all 16 Q heads of 1 KV head, ZERO idle lanes!
//     - ~64 regs/thread, 4 KiB SMEM -> up to 8 CTAs/SM (32 warps/SM)!
//     - On NoPE full layers (>= 512 tokens), skips 64-token blocks whose exact
//       Cauchy/Box upper bound is < my_m - 16.0 (softmax weight < 1.1e-7 -> exact!).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
gqa16_decode_batched_paged_splitk_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_ids, int sliding_window, float attn_scale, int num_splits,
    const half* __restrict__ s_k_pool, const half* __restrict__ s_v_pool, int s_mask,
    std::int64_t s_slot_stride, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_tables, int f_pool_pages,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale,
    const half* __restrict__ k_box_min, const half* __restrict__ k_box_max,
    half* __restrict__ split_o, float* __restrict__ split_m, float* __restrict__ split_l) {
    __shared__ half2 k_s[8][64];
    __shared__ half2 v_s[8][64];

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tok     = static_cast<int>(blockIdx.z);
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..3 -> 4 Q heads/warp
    const int lane    = static_cast<int>(threadIdx.x) & 31; // 0..31 -> 4 head dims/lane

    const int slot = (slot_ids != nullptr) ? slot_ids[tok] : 0;
    const half* s_k_ring =
        (s_k_pool != nullptr) ? (s_k_pool + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;
    const half* s_v_ring =
        (s_v_pool != nullptr) ? (s_v_pool + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;
    const std::int32_t* f_block_table =
        (f_block_tables != nullptr && f_pool_pages > 0)
            ? (f_block_tables + static_cast<std::int64_t>(slot) * f_pool_pages)
            : f_block_tables;

    const int pos      = positions[tok];
    const int min_kv   = (sliding_window > 0) ? max(0, pos - sliding_window + 1) : 0;
    const int kv_end   = pos + 1;
    const int kv_total = max(0, kv_end - min_kv);

    const int q_h0 = kv_head * kGqaGroup + warp * 4;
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
        const float2 a = __half22float2(qh[0]);
        const float2 b = __half22float2(qh[1]);
        q_r[h][0]      = a.x;
        q_r[h][1]      = a.y;
        q_r[h][2]      = b.x;
        q_r[h][3]      = b.y;
        o_r[h][0]      = 0.0f;
        o_r[h][1]      = 0.0f;
        o_r[h][2]      = 0.0f;
        o_r[h][3]      = 0.0f;
        m_r[h]         = -1.0e30f;
        l_r[h]         = 0.0f;
    }

    auto process_block8 = [&](int kv_base, int valid) {
        const half2 z = __float2half2_rn(0.0f);
#pragma unroll
        for (int r = warp; r < 8; r += 4) {
            if (r < valid) {
                load_kv_row_warp(k_s[r], kv_base + r, kv_head, lane, s_k_ring, s_mask, full_kv_mode,
                                 false, f_block_table, f_k_f16, f_k_i8, f_k_scale);
                load_kv_row_warp(v_s[r], kv_base + r, kv_head, lane, s_v_ring, s_mask, full_kv_mode,
                                 true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
            } else {
                k_s[r][lane * 2]     = z;
                k_s[r][lane * 2 + 1] = z;
                v_s[r][lane * 2]     = z;
                v_s[r][lane * 2 + 1] = z;
            }
        }
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float sc[8];
            float mb = -1.0e30f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int kp = kv_base + r;
                if (r < valid && kp >= min_kv && kp <= pos) {
                    const float2 ka = __half22float2(k_s[r][lane * 2]);
                    const float2 kb = __half22float2(k_s[r][lane * 2 + 1]);
                    float dot = fmaf(q_r[h][0], ka.x,
                                     fmaf(q_r[h][1], ka.y,
                                          fmaf(q_r[h][2], kb.x, q_r[h][3] * kb.y)));
                    sc[r]     = warp_reduce_sum_f(dot) * attn_scale;
                    mb        = fmaxf(mb, sc[r]);
                } else {
                    sc[r] = -1.0e30f;
                }
            }
            const float new_m = fmaxf(m_r[h], mb);
            const float alpha = (m_r[h] > -1.0e29f && new_m > -1.0e29f) ? __expf(m_r[h] - new_m) : 0.0f;
            o_r[h][0] *= alpha;
            o_r[h][1] *= alpha;
            o_r[h][2] *= alpha;
            o_r[h][3] *= alpha;
            float lsum = l_r[h] * alpha;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (sc[r] > -1.0e29f) {
                    const float p   = __expf(sc[r] - new_m);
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
        __syncthreads();
    };

    const bool use_box_prune = (k_box_min != nullptr && k_box_max != nullptr && sliding_window == 0 &&
                                kv_end >= 512);
    if (use_box_prune) {
        const int num_b64 = (kv_end + 63) >> 6;
        bool first_blk    = true;
        for (int b64 = num_b64 - 1 - split; b64 >= 0; b64 -= num_splits) {
            if (!first_blk) {
                const int phys_b64 = resolve_kv_phys_page(b64, f_block_table);
                const std::int64_t b_off =
                    (static_cast<std::int64_t>(phys_b64) * kKvHeads + kv_head) * kHeadDim;
                const uint2 mnv = __ldg(reinterpret_cast<const uint2*>(k_box_min + b_off) + lane);
                const uint2 mxv = __ldg(reinterpret_cast<const uint2*>(k_box_max + b_off) + lane);
                const auto* mnh = reinterpret_cast<const half2*>(&mnv);
                const auto* mxh = reinterpret_cast<const half2*>(&mxv);
                const float2 mna = __half22float2(mnh[0]);
                const float2 mnb = __half22float2(mnh[1]);
                const float2 mxa = __half22float2(mxh[0]);
                const float2 mxb = __half22float2(mxh[1]);

                int need = 0;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float ub = fmaxf(q_r[h][0] * mna.x, q_r[h][0] * mxa.x) +
                               fmaxf(q_r[h][1] * mna.y, q_r[h][1] * mxa.y) +
                               fmaxf(q_r[h][2] * mnb.x, q_r[h][2] * mxb.x) +
                               fmaxf(q_r[h][3] * mnb.y, q_r[h][3] * mxb.y);
                    ub = warp_reduce_sum_f(ub) * attn_scale;
                    if (ub - m_r[h] >= -16.0f) { need = 1; }
                }
                if (!__syncthreads_or(need)) { continue; }
            }
            first_blk        = false;
            const int b_tok0 = b64 * 64;
            const int b_tok1 = min(kv_end, b_tok0 + 64);
            for (int kv_base = b_tok0; kv_base < b_tok1; kv_base += 8) {
                process_block8(kv_base, min(8, b_tok1 - kv_base));
            }
        }
    } else {
        const int blocks8 = (kv_total + 7) >> 3;
        const int b0      = (blocks8 * split) / num_splits;
        const int b1      = (blocks8 * (split + 1)) / num_splits;
        for (int b = b0; b < b1; ++b) {
            const int kv_base = min_kv + b * 8;
            process_block8(kv_base, min(8, kv_end - kv_base));
        }
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const std::int64_t slot_out =
            (static_cast<std::int64_t>(tok) * kQHeads + q_h0 + h) * num_splits + split;
        if (lane == 0) {
            split_m[slot_out] = m_r[h];
            split_l[slot_out] = l_r[h];
        }
        uint2 ov;
        auto* oh = reinterpret_cast<half2*>(&ov);
        oh[0]    = __floats2half2_rn(o_r[h][0], o_r[h][1]);
        oh[1]    = __floats2half2_rn(o_r[h][2], o_r[h][3]);
        reinterpret_cast<uint2*>(split_o + slot_out * kHeadDim)[lane] = ov;
    }
}

// Coalesced warp load of one KV row (128 halves) into smem_row[64] (half2[64]).
// Supports sliding ring, contiguous or 64-tok paged Full KV, and FP16 / INT8 / K8V4!
__device__ __forceinline__ void load_kv_row_warp(half2* __restrict__ smem_row, int pos, int kv_head,
                                                 int lane, const half* __restrict__ s_ring,
                                                 int s_mask, int full_kv_mode, bool is_v,
                                                 const std::int32_t* __restrict__ f_block_table,
                                                 const half* __restrict__ f_f16,
                                                 const std::int8_t* __restrict__ f_i8,
                                                 const half* __restrict__ f_scale) {
    if (s_ring != nullptr) {
        const int slot         = pos & s_mask;
        const auto* src_h2     = reinterpret_cast<const half2*>(
            s_ring + (static_cast<std::int64_t>(slot) * kKvHeads + kv_head) * kHeadDim);
        const uint2 v          = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
        const auto* vh2        = reinterpret_cast<const half2*>(&v);
        smem_row[lane * 2]     = vh2[0];
        smem_row[lane * 2 + 1] = vh2[1];
    } else {
        const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
        const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kv_head;
        if (full_kv_mode == 0) {
            const auto* src_h2     = reinterpret_cast<const half2*>(f_f16 + h_idx * kHeadDim);
            const uint2 v          = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
            const auto* vh2        = reinterpret_cast<const half2*>(&v);
            smem_row[lane * 2]     = vh2[0];
            smem_row[lane * 2 + 1] = vh2[1];
        } else if (is_v && full_kv_mode == 2) {
            // K8V4 Value: group-64 signed INT4 [-7..+7] packed 2 nibbles/byte (1 uint16/lane!)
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
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
// Bank-conflict-free, zero-spill QK^T + online softmax reading Q from q_tile[32][65].
__device__ __forceinline__ void volta_hmma_qk8_softmax_smemQ(
    const half2 (&q_tile)[32][kSmemStrideH2], const half2 (&k_tile)[8][kSmemStrideH2], int kv_base,
    int kv_valid_count, int min_kv_lo, int max_kv_lo, int min_kv_hi, int max_kv_hi,
    float attn_scale, float& my_m, float& my_l, half2 (&o_reg)[16][4], half2 (&p_frag)[4]) {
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
        const int kv_pos = kv_base + cols[c];
        const bool ok_lo =
            (cols[c] < kv_valid_count) && (kv_pos >= min_kv_lo) && (kv_pos <= max_kv_lo);
        const bool ok_hi =
            (cols[c] < kv_valid_count) && (kv_pos >= min_kv_hi) && (kv_pos <= max_kv_hi);
        const float vlo = ok_lo ? (d[idx_lo[c]] * attn_scale) : -1.0e30f;
        const float vhi = ok_hi ? (d[idx_hi[c]] * attn_scale) : -1.0e30f;
        d[idx_lo[c]]    = vlo;
        d[idx_hi[c]]    = vhi;
        m_lo            = fmaxf(m_lo, vlo);
        m_hi            = fmaxf(m_hi, vhi);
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

__device__ __forceinline__ void volta_hmma_pv8(const half2 (&p_frag)[4],
                                               const half2 (&v_tile)[8][kSmemStrideH2],
                                               half2 (&o_reg)[16][4]) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        half2 v_frag[4];
        volta_load_v(v_frag, &v_tile[0][dt * 4], kSmemStrideH2);
        volta_mma_pv(o_reg[dt], p_frag, v_frag);
    }
}

// ---------------------------------------------------------------------------
// 1. MULTI-WARP (4 warps/CTA) ZERO-SPILL VOLTA HMMA GQA-16 FLASHDECODING (T <= 16)!
//    - 4 warps share q_smem[32][65] (loaded cooperatively: only 8 rows/warp!).
//    - Each warp has its own kv_smem[w][8][65] -> ZERO inter-warp sync in KV loop!
//    - Up to 80 CTAs x 4 warps = 320+ warps saturating all 80 V100 SMs!
//    - In-CTA 4-warp reduction reuses kv_smem union -> only 17.6 KiB SMEM!
// ---------------------------------------------------------------------------
template <bool kBoxPrune>
__global__ void __launch_bounds__(128, 3)
gqa16_decode_splitk_hmma_4w_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions, int num_tokens,
    int sliding_window, float attn_scale, int num_splits, const half* __restrict__ s_k_ring,
    const half* __restrict__ s_v_ring, int s_mask, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, const half* __restrict__ k_box_min,
    const half* __restrict__ k_box_max, half* __restrict__ split_o, float* __restrict__ split_m,
    float* __restrict__ split_l) {
    __shared__ half2 q_smem[32][kSmemStrideH2];
    __shared__ union {
        half2 kv[4][8][kSmemStrideH2];  // 4 * 8 * 65 * 4 = 8320 B
        half2 red_o[4][32][16];         // 4 * 32 * 16 * 4 = 8192 B
    } smem_u;
    __shared__ float smem_m[4][32];
    __shared__ float smem_l[4][32];

    const int split    = static_cast<int>(blockIdx.x);
    const int kv_head  = static_cast<int>(blockIdx.y);
    const int tok_pair = static_cast<int>(blockIdx.z);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = tok_pair * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const int tok0 = tok_pair * 2;
    const int tok1 = min(tok_pair * 2 + 1, num_tokens - 1);
    const int pos0 = positions[tok0];
    const int pos1 = positions[tok1];

    const int min_kv0      = (sliding_window > 0) ? max(0, pos0 - sliding_window + 1) : 0;
    const int min_kv1      = (sliding_window > 0) ? max(0, pos1 - sliding_window + 1) : 0;
    const int kv_all_begin = min(min_kv0, min_kv1);
    const int kv_all_end   = max(pos0, pos1) + 1;
    const int kv_total     = max(0, kv_all_end - kv_all_begin);

    const bool use_box_prune =
        kBoxPrune && (k_box_min != nullptr && k_box_max != nullptr && sliding_window == 0 &&
                      kv_all_end >= 512);
    const int blocks8  = (kv_total + 7) >> 3;
    const int b0       = (blocks8 * split) / num_splits;
    const int b1       = (blocks8 * (split + 1)) / num_splits;
    if (!use_box_prune && b0 >= b1) {
        if (warp == 0 && tok < num_tokens) {
            const std::int64_t slot =
                (static_cast<std::int64_t>(tok) * kQHeads + q_head) * num_splits + split;
            split_m[slot] = -1.0e30f;
            split_l[slot] = 0.0f;
        }
        return;
    }

    const half2 z = __float2half2_rn(0.0f);
    // Cooperative 4-warp load of q_smem[32][65] (only 8 rows per warp!)
    for (int r = warp; r < 32; r += 4) {
        const int r_tok = tok_pair * 2 + (r >> 4);
        const int r_qh  = kv_head * kGqaGroup + (r & 15);
        if (r_tok < num_tokens) {
            const auto* src_h2 = reinterpret_cast<const half2*>(
                q + (static_cast<std::int64_t>(r_tok) * kQHeads + r_qh) * kHeadDim);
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

    const int my_min_kv = (tok < num_tokens) ? ((tok_local == 0) ? min_kv0 : min_kv1) : 1;
    const int my_max_kv = (tok < num_tokens) ? ((tok_local == 0) ? pos0 : pos1) : -1;

    if constexpr (kBoxPrune) {
        if (use_box_prune) {
            const int num_b64     = (kv_all_end + 63) >> 6;
            const int total_warps = num_splits * 4;
            const int my_w_id     = split * 4 + warp;
            bool first_blk        = true;
            for (int b64 = num_b64 - 1 - my_w_id; b64 >= 0; b64 -= total_warps) {
                if (!first_blk) {
                    const int phys_b64 = resolve_kv_phys_page(b64, f_block_table);
                    const std::int64_t b_off =
                        (static_cast<std::int64_t>(phys_b64) * kKvHeads + kv_head) * kHeadDim;
                    const uint2 v_mn = __ldg(reinterpret_cast<const uint2*>(k_box_min + b_off) + lane);
                    const uint2 v_mx = __ldg(reinterpret_cast<const uint2*>(k_box_max + b_off) + lane);
                    const auto* mn2  = reinterpret_cast<const half2*>(&v_mn);
                    const auto* mx2  = reinterpret_cast<const half2*>(&v_mx);
                    smem_u.kv[warp][0][lane * 2]     = mn2[0];
                    smem_u.kv[warp][0][lane * 2 + 1] = mn2[1];
                    smem_u.kv[warp][1][lane * 2]     = mx2[0];
                    smem_u.kv[warp][1][lane * 2 + 1] = mx2[1];
                    __syncwarp();

                    int need = 0;
                    if (tok < num_tokens) {
                        if (my_m < -1.0e20f) {
                            need = 1;
                        } else {
                            float ub           = 0.0f;
                            const half2* q_row = q_smem[lane];
                            for (int d = 0; d < 64; ++d) {
                                const float2 qf  = __half22float2(q_row[d]);
                                const float2 mnf = __half22float2(smem_u.kv[warp][0][d]);
                                const float2 mxf = __half22float2(smem_u.kv[warp][1][d]);
                                ub += fmaxf(qf.x * mnf.x, qf.x * mxf.x) +
                                      fmaxf(qf.y * mnf.y, qf.y * mxf.y);
                            }
                            if (ub * attn_scale - my_m >= -18.0f) { need = 1; }
                        }
                    }
                    if (!__any_sync(0xffffffffu, need)) { continue; }
                }
                first_blk        = false;
                const int b_tok0 = b64 * 64;
                const int b_tok1 = min(kv_all_end, b_tok0 + 64);
                for (int kv_base = b_tok0; kv_base < b_tok1; kv_base += 8) {
                    const int valid = min(8, b_tok1 - kv_base);
                    for (int r = 0; r < 8; ++r) {
                        if (r < valid) {
                            load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane,
                                             s_k_ring, s_mask, full_kv_mode, false, f_block_table,
                                             f_k_f16, f_k_i8, f_k_scale);
                        } else {
                            smem_u.kv[warp][r][lane * 2]     = z;
                            smem_u.kv[warp][r][lane * 2 + 1] = z;
                        }
                    }
                    __syncwarp();
                    half2 p_frag[4];
                    volta_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[warp], kv_base, valid, my_min_kv,
                                                 my_max_kv, my_min_kv, my_max_kv, attn_scale, my_m,
                                                 my_l, o_reg, p_frag);
                    __syncwarp();
                    for (int r = 0; r < 8; ++r) {
                        if (r < valid) {
                            load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane,
                                             s_v_ring, s_mask, full_kv_mode, true, f_block_table,
                                             f_v_f16, f_v_i8, f_v_scale);
                        } else {
                            smem_u.kv[warp][r][lane * 2]     = z;
                            smem_u.kv[warp][r][lane * 2 + 1] = z;
                        }
                    }
                    __syncwarp();
                    volta_hmma_pv8(p_frag, smem_u.kv[warp], o_reg);
                    __syncwarp();
                }
            }
        }
    }
    if (!use_box_prune) {
        for (int b = b0 + warp; b < b1; b += 4) {
            const int kv_base = kv_all_begin + b * 8;
            const int valid   = min(8, kv_all_end - kv_base);
            for (int r = 0; r < 8; ++r) {
                if (r < valid) {
                    load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane, s_k_ring,
                                     s_mask, full_kv_mode, false, f_block_table, f_k_f16, f_k_i8,
                                     f_k_scale);
                } else {
                    smem_u.kv[warp][r][lane * 2]     = z;
                    smem_u.kv[warp][r][lane * 2 + 1] = z;
                }
            }
            __syncwarp();
            half2 p_frag[4];
            volta_hmma_qk8_softmax_smemQ(q_smem, smem_u.kv[warp], kv_base, valid, my_min_kv,
                                         my_max_kv, my_min_kv, my_max_kv, attn_scale, my_m, my_l,
                                         o_reg, p_frag);
            __syncwarp();
            for (int r = 0; r < 8; ++r) {
                if (r < valid) {
                    load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane, s_v_ring,
                                     s_mask, full_kv_mode, true, f_block_table, f_v_f16, f_v_i8,
                                     f_v_scale);
                } else {
                    smem_u.kv[warp][r][lane * 2]     = z;
                    smem_u.kv[warp][r][lane * 2 + 1] = z;
                }
            }
            __syncwarp();
            volta_hmma_pv8(p_frag, smem_u.kv[warp], o_reg);
            __syncwarp();
        }
    }

    // In-CTA 4-warp reduction (reusing smem_u.red_o in 4 passes of 4 dt slices = 32 dims!)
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
        (static_cast<std::int64_t>(tok) * kQHeads + q_head) * num_splits + split;
    if (warp == 0 && tok < num_tokens) {
        split_m[slot] = m_max;
        split_l[slot] = l_tot;
    }

    auto* dst_u4 = (tok < num_tokens) ? reinterpret_cast<uint4*>(split_o + slot * kHeadDim) : nullptr;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int dt                    = pass * 4 + j;
            smem_u.red_o[warp][lane][j * 4] = o_reg[dt][0];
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

// ---------------------------------------------------------------------------
// 1B. SHARED-KV MULTI-TOKEN (T=3..8) VOLTA HMMA VERIFY FLASHDECODING!
//     - 4 warps/CTA = up to 8 verify tokens sharing ONE kv_smem[8][65]!
//     - Cuts 64K-512K HBM2 KV traffic & INT8 dequant by 4x vs per-pair grid!
//     - Zero in-CTA reduction needed (each warp owns 2 distinct tokens)!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2)
gqa16_decode_splitk_verify_shared_kv_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions, int num_tokens,
    int sliding_window, float attn_scale, int num_splits, const half* __restrict__ s_k_ring,
    const half* __restrict__ s_v_ring, int s_mask, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, const half* __restrict__ k_box_min,
    const half* __restrict__ k_box_max, half* __restrict__ split_o, float* __restrict__ split_m,
    float* __restrict__ split_l) {
    __shared__ half2 q_smem[4][32][kSmemStrideH2]; // 33.3 KiB (each warp owns 2 tokens x 16 Q heads)
    __shared__ half2 kv_smem[8][kSmemStrideH2];    // 2.1 KiB SHARED by all 4 warps!

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int t_grp   = static_cast<int>(blockIdx.z); // 0..(num_tokens+7)/8 - 1
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..3 == token pair within group
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int grp_tok0 = t_grp * 8;
    const int grp_tok1 = min(grp_tok0 + 7, num_tokens - 1);
    const int pos_lo   = positions[grp_tok0];
    const int pos_hi   = positions[grp_tok1];

    const int kv_all_begin = (sliding_window > 0) ? max(0, pos_lo - sliding_window + 1) : 0;
    const int kv_all_end   = pos_hi + 1;
    const int kv_total     = max(0, kv_all_end - kv_all_begin);

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = grp_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const half2 z = __float2half2_rn(0.0f);
    for (int r = 0; r < 32; ++r) {
        const int r_tok = grp_tok0 + warp * 2 + (r >> 4);
        const int r_qh  = kv_head * kGqaGroup + (r & 15);
        if (r_tok < num_tokens) {
            const auto* src_h2 = reinterpret_cast<const half2*>(
                q + (static_cast<std::int64_t>(r_tok) * kQHeads + r_qh) * kHeadDim);
            const uint2 v                   = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
            const auto* vh2                 = reinterpret_cast<const half2*>(&v);
            q_smem[warp][r][lane * 2]       = vh2[0];
            q_smem[warp][r][lane * 2 + 1]   = vh2[1];
        } else {
            q_smem[warp][r][lane * 2]     = z;
            q_smem[warp][r][lane * 2 + 1] = z;
        }
    }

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

    const int my_pos    = (tok < num_tokens) ? positions[tok] : -1;
    const int my_min_kv =
        (tok < num_tokens) ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0) : 1;
    const int my_max_kv = (tok < num_tokens) ? my_pos : -1;

    auto process_block8 = [&](int kv_base, int valid) {
#pragma unroll
        for (int r = warp; r < 8; r += 4) {
            if (r < valid) {
                load_kv_row_warp(kv_smem[r], kv_base + r, kv_head, lane, s_k_ring, s_mask,
                                 full_kv_mode, false, f_block_table, f_k_f16, f_k_i8, f_k_scale);
            } else {
                kv_smem[r][lane * 2]     = z;
                kv_smem[r][lane * 2 + 1] = z;
            }
        }
        __syncthreads();
        half2 p_frag[4];
        volta_hmma_qk8_softmax_smemQ(q_smem[warp], kv_smem, kv_base, valid, my_min_kv, my_max_kv,
                                     my_min_kv, my_max_kv, attn_scale, my_m, my_l, o_reg, p_frag);
        __syncthreads();
#pragma unroll
        for (int r = warp; r < 8; r += 4) {
            if (r < valid) {
                load_kv_row_warp(kv_smem[r], kv_base + r, kv_head, lane, s_v_ring, s_mask,
                                 full_kv_mode, true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
            } else {
                kv_smem[r][lane * 2]     = z;
                kv_smem[r][lane * 2 + 1] = z;
            }
        }
        __syncthreads();
        volta_hmma_pv8(p_frag, kv_smem, o_reg);
        __syncthreads();
    };

    const bool use_box_prune = (k_box_min != nullptr && k_box_max != nullptr && sliding_window == 0 &&
                                kv_all_end >= 512);
    if (use_box_prune) {
        const int num_b64 = (kv_all_end + 63) >> 6;
        bool first_blk    = true;
        for (int b64 = num_b64 - 1 - split; b64 >= 0; b64 -= num_splits) {
            if (!first_blk) {
                // Warp 0 loads k_box_min into kv_smem[0], Warp 1 loads k_box_max into kv_smem[1]!
                const int phys_b64 = resolve_kv_phys_page(b64, f_block_table);
                const std::int64_t b_off =
                    (static_cast<std::int64_t>(phys_b64) * kKvHeads + kv_head) * kHeadDim;
                if (warp == 0) {
                    const uint2 v             = __ldg(reinterpret_cast<const uint2*>(k_box_min + b_off) + lane);
                    const auto* vh2           = reinterpret_cast<const half2*>(&v);
                    kv_smem[0][lane * 2]      = vh2[0];
                    kv_smem[0][lane * 2 + 1]  = vh2[1];
                } else if (warp == 1) {
                    const uint2 v             = __ldg(reinterpret_cast<const uint2*>(k_box_max + b_off) + lane);
                    const auto* vh2           = reinterpret_cast<const half2*>(&v);
                    kv_smem[1][lane * 2]      = vh2[0];
                    kv_smem[1][lane * 2 + 1]  = vh2[1];
                }
                __syncthreads();

                int need = 0;
                if (tok < num_tokens) {
                    float ub = 0.0f;
                    const half2* q_row = q_smem[warp][lane];
                    for (int d = 0; d < 64; ++d) {
                        const float2 qf  = __half22float2(q_row[d]);
                        const float2 mnf = __half22float2(kv_smem[0][d]);
                        const float2 mxf = __half22float2(kv_smem[1][d]);
                        ub += fmaxf(qf.x * mnf.x, qf.x * mxf.x) + fmaxf(qf.y * mnf.y, qf.y * mxf.y);
                    }
                    if (ub * attn_scale - my_m >= -16.0f) { need = 1; }
                }
                if (!__syncthreads_or(need)) { continue; }
            }
            first_blk        = false;
            const int b_tok0 = b64 * 64;
            const int b_tok1 = min(kv_all_end, b_tok0 + 64);
            for (int kv_base = b_tok0; kv_base < b_tok1; kv_base += 8) {
                process_block8(kv_base, min(8, b_tok1 - kv_base));
            }
        }
    } else {
        const int blocks8 = (kv_total + 7) >> 3;
        const int b0      = (blocks8 * split) / num_splits;
        const int b1      = (blocks8 * (split + 1)) / num_splits;
        for (int b = b0; b < b1; ++b) {
            const int kv_base = kv_all_begin + b * 8;
            process_block8(kv_base, min(8, kv_all_end - kv_base));
        }
    }

    if (tok < num_tokens) {
        const std::int64_t slot =
            (static_cast<std::int64_t>(tok) * kQHeads + q_head) * num_splits + split;
        split_m[slot] = my_m;
        split_l[slot] = my_l;
        auto* dst_u4  = reinterpret_cast<uint4*>(split_o + slot * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst_u4[dt] = *reinterpret_cast<const uint4*>(&o_reg[dt][0]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. COMPACT 8-WARP (4 warps per KV head!) SINGLE-PASS DECODE FOR SHORT KV (<= 128)!
//    - Zero global split-K scratch, zero second merge launch!
//    - Tiny SASS footprint (fast_sigmoid + compact loops -> 100% L1 I-cache hit)!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
gqa16_decode_singlepass_gated_prescale_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int sliding_window, float attn_scale,
    const half* __restrict__ s_k_ring, const half* __restrict__ s_v_ring, int s_mask,
    int full_kv_mode, const std::int32_t* __restrict__ f_block_table,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale,
    half* __restrict__ attn_out_scaled, float* __restrict__ inv_sx) {
    __shared__ half2 q_smem[2][32][kSmemStrideH2]; // 16.6 KiB
    __shared__ union {
        half2 kv[8][8][kSmemStrideH2]; // 16.6 KiB
        half2 red_o[2][4][16][16];     // 8.2 KiB
    } smem_u;
    __shared__ float smem_m[2][4][16];
    __shared__ float smem_l[2][4][16];
    __shared__ float smem_max[2];

    const int tok     = static_cast<int>(blockIdx.x);
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int kv_head = warp >> 2;                          // 0..1
    const int sub_w   = warp & 3;                           // 0..3
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int pos    = positions[tok];
    const int min_kv = (sliding_window > 0) ? max(0, pos - sliding_window + 1) : 0;
    const int kv_end = pos + 1;

    const bool active_q = (lane < kGqaGroup);
    const int q_head    = kv_head * kGqaGroup + (lane & 15);
    const half2 z       = __float2half2_rn(0.0f);

    // 4 warps cooperatively load 16 Q rows per KV head (only 4 rows/warp!)
    for (int r = sub_w; r < 16; r += 4) {
        const auto* src_h2 = reinterpret_cast<const half2*>(
            q + (static_cast<std::int64_t>(tok) * kQHeads + kv_head * kGqaGroup + r) * kHeadDim);
        const uint2 v                        = __ldg(reinterpret_cast<const uint2*>(src_h2) + lane);
        const auto* vh2                      = reinterpret_cast<const half2*>(&v);
        q_smem[kv_head][r][lane * 2]         = vh2[0];
        q_smem[kv_head][r][lane * 2 + 1]     = vh2[1];
        q_smem[kv_head][16 + r][lane * 2]    = z;
        q_smem[kv_head][16 + r][lane * 2 + 1] = z;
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

    const int my_min = active_q ? min_kv : 1;
    const int my_max = active_q ? pos : -1;

    for (int kv_base = min_kv + sub_w * 8; kv_base < kv_end; kv_base += 32) {
        const int valid = min(8, kv_end - kv_base);
        for (int r = 0; r < 8; ++r) {
            if (r < valid) {
                load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane, s_k_ring, s_mask,
                                 full_kv_mode, false, f_block_table, f_k_f16, f_k_i8, f_k_scale);
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        half2 p_frag[4];
        volta_hmma_qk8_softmax_smemQ(q_smem[kv_head], smem_u.kv[warp], kv_base, valid, my_min,
                                     my_max, my_min, my_max, attn_scale, my_m, my_l, o_reg, p_frag);
        __syncwarp();
        for (int r = 0; r < 8; ++r) {
            if (r < valid) {
                load_kv_row_warp(smem_u.kv[warp][r], kv_base + r, kv_head, lane, s_v_ring, s_mask,
                                 full_kv_mode, true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
            } else {
                smem_u.kv[warp][r][lane * 2]     = z;
                smem_u.kv[warp][r][lane * 2 + 1] = z;
            }
        }
        __syncwarp();
        volta_hmma_pv8(p_frag, smem_u.kv[warp], o_reg);
        __syncwarp();
    }

    if (active_q) {
        smem_m[kv_head][sub_w][lane] = my_m;
        smem_l[kv_head][sub_w][lane] = my_l;
    }
    __syncthreads();

    float m_max = -1.0e30f;
    float w_sc[4];
    float inv_l = 0.0f;
    if (sub_w == 0 && active_q) {
#pragma unroll
        for (int w = 0; w < 4; ++w) { m_max = fmaxf(m_max, smem_m[kv_head][w][lane]); }
        float l_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = smem_m[kv_head][w][lane];
            w_sc[w]        = (mw > -1.0e29f && m_max > -1.0e29f) ? __expf(mw - m_max) : 0.0f;
            l_tot += smem_l[kv_head][w][lane] * w_sc[w];
        }
        inv_l = (l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
    }

    // Reduce 4 warps into sub_w == 0's o_reg + apply fused sigmoid(G) + track absmax!
    float amax = 0.0f;
    const auto* gate_h2 = reinterpret_cast<const half2*>(
        qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 + q_head * kHeadDim);

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        if (active_q) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dt = pass * 4 + j;
                smem_u.red_o[kv_head][sub_w][lane][j * 4]     = o_reg[dt][0];
                smem_u.red_o[kv_head][sub_w][lane][j * 4 + 1] = o_reg[dt][1];
                smem_u.red_o[kv_head][sub_w][lane][j * 4 + 2] = o_reg[dt][2];
                smem_u.red_o[kv_head][sub_w][lane][j * 4 + 3] = o_reg[dt][3];
            }
        }
        __syncthreads();
        if (sub_w == 0 && active_q) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dt   = pass * 4 + j;
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate_h2 + dt * 4));
                const auto* gh = reinterpret_cast<const half2*>(&gv);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    float sx = 0.0f, sy = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float2 v = __half22float2(smem_u.red_o[kv_head][w][lane][j * 4 + l]);
                        sx             = fmaf(v.x, w_sc[w], sx);
                        sy             = fmaf(v.y, w_sc[w], sy);
                    }
                    const float2 g = __half22float2(gh[l]);
                    const float y0 = (sx * inv_l) * fast_sigmoid(g.x);
                    const float y1 = (sy * inv_l) * fast_sigmoid(g.y);
                    o_reg[dt][l]   = __floats2half2_rn(y0, y1);
                    amax           = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
        }
        __syncthreads();
    }

    if (sub_w == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if (lane == 0) { smem_max[kv_head] = amax; }
    }
    __syncthreads();
    const float max_v = fmaxf(smem_max[0], smem_max[1]);

    float sx  = 1.0f;
    float isx = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (warp == 0 && lane == 0) { inv_sx[tok] = isx; }

    if (sub_w == 0 && active_q) {
        const half2 sxh2 = __float2half2_rn(sx);
        auto* out_u4     = reinterpret_cast<uint4*>(
            attn_out_scaled + (static_cast<std::int64_t>(tok) * kQHeads + q_head) * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_reg[dt][0] = __hmul2(o_reg[dt][0], sxh2);
            o_reg[dt][1] = __hmul2(o_reg[dt][1], sxh2);
            o_reg[dt][2] = __hmul2(o_reg[dt][2], sxh2);
            o_reg[dt][3] = __hmul2(o_reg[dt][3], sxh2);
            out_u4[dt]   = *reinterpret_cast<const uint4*>(&o_reg[dt][0]);
        }
    }
}

// Fast 1024-thread (32-warp = 1 warp per Q head!) coalesced FP16 Split-K Merge + Gate + Pow2 Pre-Scale!
__global__ void gqa16_decode_merge_gate_prescale_fast_kernel(
    const half* __restrict__ split_o, const float* __restrict__ split_m,
    const float* __restrict__ split_l, const half* __restrict__ qkvg, int num_splits,
    half* __restrict__ attn_out_scaled, float* __restrict__ inv_sx) {
    __shared__ float smem_max[32];

    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const std::int64_t h_base = (static_cast<std::int64_t>(tok) * kQHeads + head) * num_splits;

    float m_max = -1.0e30f;
    for (int s = lane; s < num_splits; s += 32) { m_max = fmaxf(m_max, split_m[h_base + s]); }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float l_sum = 0.0f;
    // Loads for 8 splits are issued together (one warp walks ~80 splits; a dependent load per
    // split made this kernel latency-bound). Accumulation order is unchanged: bit-identical.
    constexpr int kPf = 8;
    for (int s0 = 0; s0 < num_splits; s0 += kPf) {
        float ms[kPf], ls[kPf];
        uint2 raw[kPf];
#pragma unroll
        for (int j = 0; j < kPf; ++j) {
            const int s = s0 + j;
            ms[j]       = (s < num_splits) ? split_m[h_base + s] : -1.0e30f;
            ls[j]       = (s < num_splits) ? split_l[h_base + s] : 0.0f;
            raw[j]      = (s < num_splits)
                              ? __ldg(reinterpret_cast<const uint2*>(split_o + (h_base + s) * kHeadDim) + lane)
                              : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < kPf; ++j) {
            if (ms[j] > -1.0e29f) {
                const float w = __expf(ms[j] - m_max);
                l_sum += ls[j] * w;
                const auto* h2 = reinterpret_cast<const half2*>(&raw[j]);
                const float2 a = __half22float2(h2[0]);
                const float2 b = __half22float2(h2[1]);
                o0             = fmaf(a.x, w, o0);
                o1             = fmaf(a.y, w, o1);
                o2             = fmaf(b.x, w, o2);
                o3             = fmaf(b.y, w, o3);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? __fdividef(1.0f, l_sum) : 0.0f;
    const uint2 g_raw = __ldg(reinterpret_cast<const uint2*>(
                                  qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 + head * kHeadDim) +
                              lane);
    const auto* gh2 = reinterpret_cast<const half2*>(&g_raw);
    const float2 ga = __half22float2(gh2[0]);
    const float2 gb = __half22float2(gh2[1]);

    o0 = (o0 * inv_l) * fast_sigmoid(ga.x);
    o1 = (o1 * inv_l) * fast_sigmoid(ga.y);
    o2 = (o2 * inv_l) * fast_sigmoid(gb.x);
    o3 = (o3 * inv_l) * fast_sigmoid(gb.y);

    float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) { smem_max[head] = amax; }
    __syncthreads();
    if (head == 0) {
        float m = smem_max[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) { smem_max[0] = m; }
    }
    __syncthreads();
    const float max_v = smem_max[0];

    float sx  = 1.0f;
    float isx = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (head == 0 && lane == 0) { inv_sx[tok] = isx; }

    uint2 out_raw;
    auto* oh2 = reinterpret_cast<half2*>(&out_raw);
    oh2[0]    = __floats2half2_rn(o0 * sx, o1 * sx);
    oh2[1]    = __floats2half2_rn(o2 * sx, o3 * sx);
    reinterpret_cast<uint2*>(attn_out_scaled +
                             (static_cast<std::int64_t>(tok) * kQHeads + head) * kHeadDim)[lane] =
        out_raw;
}

// Head-parallel split-K merge + gate (stage 1 of 2): identical per-head math to the fused kernel
// above, spread over tokens x 16 CTAs (2 heads each) instead of one CTA per token. Writes FP32 gated outputs and
// each head's max |o|; gqa16_decode_prescale_kernel applies the shared per-token pow2 scale.
__global__ void __launch_bounds__(64)
gqa16_decode_merge_heads_kernel(
    const half* __restrict__ split_o, const float* __restrict__ split_m,
    const float* __restrict__ split_l, const half* __restrict__ qkvg, int num_splits,
    float* __restrict__ o_f32, float* __restrict__ head_amax) {

    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y) * 2 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const std::int64_t h_base = (static_cast<std::int64_t>(tok) * kQHeads + head) * num_splits;

    float m_max = -1.0e30f;
    for (int s = lane; s < num_splits; s += 32) { m_max = fmaxf(m_max, split_m[h_base + s]); }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, off));
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float l_sum = 0.0f;
    // Loads for 8 splits are issued together (one warp walks ~80 splits; a dependent load per
    // split made this kernel latency-bound). Accumulation order is unchanged: bit-identical.
    constexpr int kPf = 16;
    for (int s0 = 0; s0 < num_splits; s0 += kPf) {
        float ms[kPf], ls[kPf];
        uint2 raw[kPf];
#pragma unroll
        for (int j = 0; j < kPf; ++j) {
            const int s = s0 + j;
            ms[j]       = (s < num_splits) ? split_m[h_base + s] : -1.0e30f;
            ls[j]       = (s < num_splits) ? split_l[h_base + s] : 0.0f;
            raw[j]      = (s < num_splits)
                              ? __ldg(reinterpret_cast<const uint2*>(split_o + (h_base + s) * kHeadDim) + lane)
                              : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < kPf; ++j) {
            if (ms[j] > -1.0e29f) {
                const float w = __expf(ms[j] - m_max);
                l_sum += ls[j] * w;
                const auto* h2 = reinterpret_cast<const half2*>(&raw[j]);
                const float2 a = __half22float2(h2[0]);
                const float2 b = __half22float2(h2[1]);
                o0             = fmaf(a.x, w, o0);
                o1             = fmaf(a.y, w, o1);
                o2             = fmaf(b.x, w, o2);
                o3             = fmaf(b.y, w, o3);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? __fdividef(1.0f, l_sum) : 0.0f;
    const uint2 g_raw = __ldg(reinterpret_cast<const uint2*>(
                                  qkvg + static_cast<std::int64_t>(tok) * 8704 + 4608 + head * kHeadDim) +
                              lane);
    const auto* gh2 = reinterpret_cast<const half2*>(&g_raw);
    const float2 ga = __half22float2(gh2[0]);
    const float2 gb = __half22float2(gh2[1]);

    o0 = (o0 * inv_l) * fast_sigmoid(ga.x);
    o1 = (o1 * inv_l) * fast_sigmoid(ga.y);
    o2 = (o2 * inv_l) * fast_sigmoid(gb.x);
    o3 = (o3 * inv_l) * fast_sigmoid(gb.y);

    float amax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const std::int64_t ob = (static_cast<std::int64_t>(tok) * kQHeads + head) * kHeadDim;
    reinterpret_cast<float4*>(o_f32 + ob)[lane] = make_float4(o0, o1, o2, o3);
    if (lane == 0) { head_amax[tok * kQHeads + head] = amax; }
}

// Stage 2 of 2: per-token pow2 pre-scale from the heads' max |o| (same reduction and same
// scale formula as the fused kernel) and the FP16 store.
__global__ void __launch_bounds__(1024)
gqa16_decode_prescale_kernel(const float* __restrict__ o_f32, const float* __restrict__ head_amax,
                             half* __restrict__ attn_out_scaled, float* __restrict__ inv_sx) {
    __shared__ float smem_max[32];
    const int tok  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t ob = (static_cast<std::int64_t>(tok) * kQHeads + head) * kHeadDim;
    const float4 ov = reinterpret_cast<const float4*>(o_f32 + ob)[lane];
    const float o0 = ov.x, o1 = ov.y, o2 = ov.z, o3 = ov.w;
    const float amax = head_amax[tok * kQHeads + head];
    if (lane == 0) { smem_max[head] = amax; }
    __syncthreads();
    if (head == 0) {
        float m = smem_max[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) { smem_max[0] = m; }
    }
    __syncthreads();
    const float max_v = smem_max[0];

    float sx  = 1.0f;
    float isx = 1.0f;
    if (max_v > 1.0e-12f && isfinite(max_v)) {
        int exp = ilogbf(max_v);
        int p   = 13 - exp;
        if (p < -10) { p = -10; }
        if (p > 14) { p = 14; }
        sx  = ldexpf(1.0f, p);
        isx = ldexpf(1.0f, -p);
    }
    if (head == 0 && lane == 0) { inv_sx[tok] = isx; }

    uint2 out_raw;
    auto* oh2 = reinterpret_cast<half2*>(&out_raw);
    oh2[0]    = __floats2half2_rn(o0 * sx, o1 * sx);
    oh2[1]    = __floats2half2_rn(o2 * sx, o3 * sx);
    reinterpret_cast<uint2*>(attn_out_scaled +
                             (static_cast<std::int64_t>(tok) * kQHeads + head) * kHeadDim)[lane] =
        out_raw;
}


// ---------------------------------------------------------------------------
// 3. HIGH-OCCUPANCY 8-WARP (16-TOKEN) 16-KEY-BATCHED PREFILL FLASHATTENTION-2!
//    - 8 warps/CTA (256 threads) = 16 query tokens x 16 Q heads = 256 Q rows
//      sharing ONE k_smem[32][65] + v_smem[32][65] (2x less KV HBM2 traffic & INT8 dequant!)
//    - 16-key batched online softmax (2x fewer o_reg rescalings & expf calls!)
// ---------------------------------------------------------------------------
template <bool kBoxPrune>
__global__ void __launch_bounds__(256, 1)
gqa16_prefill_hmma_gated_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, int sliding_window,
    float attn_scale, const half* __restrict__ s_k_ring, const half* __restrict__ s_v_ring,
    int s_mask, int full_kv_mode, const std::int32_t* __restrict__ f_block_table,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale,
    const half* __restrict__ k_box_min, const half* __restrict__ k_box_max,
    half* __restrict__ attn_out, float* __restrict__ inv_sx) {
    // 2-stage double-buffered K/V shared memory (33.3 KiB <= 96 KiB GV100 SMEM):
    // Overlaps HBM2 K/V loads + INT8 dequant of stage `nxt` directly behind 128 Volta HMMA ops!
    __shared__ half2 k_smem[2][32][kSmemStrideH2];
    __shared__ half2 v_smem[2][32][kSmemStrideH2];
    (void)k_box_min;
    (void)k_box_max;

    const int q_block = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..7
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, num_tokens - 1);
    const int cta_pos_lo = positions[cta_tok0];
    const int cta_pos_hi = positions[cta_tok1];
    const int kv_begin   = (sliding_window > 0) ? max(0, cta_pos_lo - sliding_window + 1) : 0;
    const int kv_end     = cta_pos_hi + 1;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const int my_pos = (tok < num_tokens) ? positions[tok] : -1;
    const int my_min_kv =
        (tok < num_tokens) ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0) : 1;
    const int my_max_kv = (tok < num_tokens) ? my_pos : -1;

    half2 q_reg[16][4];
    const half2 z = __float2half2_rn(0.0f);
    if (tok < num_tokens) {
        const auto* q_ptr = reinterpret_cast<const half2*>(
            q + (static_cast<std::int64_t>(tok) * kQHeads + q_head) * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_ptr + dt * 4));
            const auto* qh = reinterpret_cast<const half2*>(&qv);
            q_reg[dt][0]   = qh[0];
            q_reg[dt][1]   = qh[1];
            q_reg[dt][2]   = qh[2];
            q_reg[dt][3]   = qh[3];
        }
    } else {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            q_reg[dt][0] = z;
            q_reg[dt][1] = z;
            q_reg[dt][2] = z;
            q_reg[dt][3] = z;
        }
    }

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

    const int col_base   = lane & 2;
    const int cols[4]    = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]  = {0, 1, 4, 5};
    const int idx_hi[4]  = {2, 3, 6, 7};
    const bool is_hi     = (lane & 2) != 0;
    const float scale_l2 = attn_scale * 1.4426950408889634f;
    const int num_tiles  = (kv_end - kv_begin + 31) >> 5;

    // Prologue: load tile 0 into stage 0
    if (num_tiles > 0) {
        const int tv0 = min(32, kv_end - kv_begin);
#pragma unroll
        for (int r = warp; r < 32; r += 8) {
            if (r < tv0) {
                load_kv_row_warp(k_smem[0][r], kv_begin + r, kv_head, lane, s_k_ring, s_mask,
                                 full_kv_mode, false, f_block_table, f_k_f16, f_k_i8, f_k_scale);
                load_kv_row_warp(v_smem[0][r], kv_begin + r, kv_head, lane, s_v_ring, s_mask,
                                 full_kv_mode, true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
            } else {
                k_smem[0][r][lane * 2]     = z;
                k_smem[0][r][lane * 2 + 1] = z;
                v_smem[0][r][lane * 2]     = z;
                v_smem[0][r][lane * 2 + 1] = z;
            }
        }
        __syncthreads();
    }

    for (int it = 0; it < num_tiles; ++it) {
        const int cur        = it & 1;
        const int nxt        = cur ^ 1;
        const int tile_base  = kv_begin + it * 32;
        const int tile_valid = min(32, kv_end - tile_base);

        // Prefetch tile `it + 1` into stage `nxt` while computing on stage `cur`!
        if (it + 1 < num_tiles) {
            const int nb  = tile_base + 32;
            const int ntv = min(32, kv_end - nb);
#pragma unroll
            for (int r = warp; r < 32; r += 8) {
                if (r < ntv) {
                    load_kv_row_warp(k_smem[nxt][r], nb + r, kv_head, lane, s_k_ring, s_mask,
                                     full_kv_mode, false, f_block_table, f_k_f16, f_k_i8,
                                     f_k_scale);
                    load_kv_row_warp(v_smem[nxt][r], nb + r, kv_head, lane, s_v_ring, s_mask,
                                     full_kv_mode, true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
                } else {
                    k_smem[nxt][r][lane * 2]     = z;
                    k_smem[nxt][r][lane * 2 + 1] = z;
                    v_smem[nxt][r][lane * 2]     = z;
                    v_smem[nxt][r][lane * 2 + 1] = z;
                }
            }
        }

        const bool all_unmasked =
            (tile_valid == 32) && (tile_base >= my_min_kv) && (tile_base + 31 <= my_max_kv);
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            const int g_off = grp * 16;
            const int v0    = min(8, max(0, tile_valid - g_off));
            const int v1    = min(8, max(0, tile_valid - (g_off + 8)));
            if (v0 == 0) { continue; }

            const auto& k0 =
                *reinterpret_cast<const half2(*)[8][kSmemStrideH2]>(&k_smem[cur][g_off][0]);
            const auto& k1 =
                *reinterpret_cast<const half2(*)[8][kSmemStrideH2]>(&k_smem[cur][g_off + 8][0]);
            const auto& vsub0 =
                *reinterpret_cast<const half2(*)[8][kSmemStrideH2]>(&v_smem[cur][g_off][0]);
            const auto& vsub1 =
                *reinterpret_cast<const half2(*)[8][kSmemStrideH2]>(&v_smem[cur][g_off + 8][0]);

            float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 kf0[4];
                volta_load_k(kf0, &k0[0][dt * 4], kSmemStrideH2);
                volta_mma_qk(d0, q_reg[dt], kf0);
                if (v1 > 0) {
                    half2 kf1[4];
                    volta_load_k(kf1, &k1[0][dt * 4], kSmemStrideH2);
                    volta_mma_qk(d1, q_reg[dt], kf1);
                }
            }

            float m_lo = -1.0e30f, m_hi = -1.0e30f;
            if (all_unmasked) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float a0 = d0[idx_lo[c]] * scale_l2;
                    const float b0 = d0[idx_hi[c]] * scale_l2;
                    const float a1 = d1[idx_lo[c]] * scale_l2;
                    const float b1 = d1[idx_hi[c]] * scale_l2;
                    d0[idx_lo[c]]  = a0;
                    d0[idx_hi[c]]  = b0;
                    d1[idx_lo[c]]  = a1;
                    d1[idx_hi[c]]  = b1;
                    m_lo           = fmaxf(m_lo, fmaxf(a0, a1));
                    m_hi           = fmaxf(m_hi, fmaxf(b0, b1));
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int p0   = tile_base + g_off + cols[c];
                    const bool ok0 = (cols[c] < v0) && (p0 >= my_min_kv) && (p0 <= my_max_kv);
                    const float a0 = ok0 ? (d0[idx_lo[c]] * scale_l2) : -1.0e30f;
                    const float b0 = ok0 ? (d0[idx_hi[c]] * scale_l2) : -1.0e30f;
                    d0[idx_lo[c]]  = a0;
                    d0[idx_hi[c]]  = b0;
                    m_lo           = fmaxf(m_lo, a0);
                    m_hi           = fmaxf(m_hi, b0);

                    const int p1   = tile_base + g_off + 8 + cols[c];
                    const bool ok1 = (cols[c] < v1) && (p1 >= my_min_kv) && (p1 <= my_max_kv);
                    const float a1 = ok1 ? (d1[idx_lo[c]] * scale_l2) : -1.0e30f;
                    const float b1 = ok1 ? (d1[idx_hi[c]] * scale_l2) : -1.0e30f;
                    d1[idx_lo[c]]  = a1;
                    d1[idx_hi[c]]  = b1;
                    m_lo           = fmaxf(m_lo, a1);
                    m_hi           = fmaxf(m_hi, b1);
                }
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
                const float p0l = (d0[idx_lo[c]] > -1.0e29f) ? fast_ex2(d0[idx_lo[c]] - new_m_lo) : 0.0f;
                const float p0h = (d0[idx_hi[c]] > -1.0e29f) ? fast_ex2(d0[idx_hi[c]] - new_m_hi) : 0.0f;
                const float p1l = (d1[idx_lo[c]] > -1.0e29f) ? fast_ex2(d1[idx_lo[c]] - new_m_lo) : 0.0f;
                const float p1h = (d1[idx_hi[c]] > -1.0e29f) ? fast_ex2(d1[idx_hi[c]] - new_m_hi) : 0.0f;
                d0[idx_lo[c]]   = p0l;
                d0[idx_hi[c]]   = p0h;
                d1[idx_lo[c]]   = p1l;
                d1[idx_hi[c]]   = p1h;
                sum_lo += p0l + p1l;
                sum_hi += p0h + p1h;
            }
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);

            const float new_m = is_hi ? new_m_hi : new_m_lo;
            const float rsum  = is_hi ? sum_hi : sum_lo;
            const float alpha =
                (my_m > -1.0e29f && new_m > -1.0e29f) ? fast_ex2(my_m - new_m) : 0.0f;
            const half2 ah2 = __float2half2_rn(alpha);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_reg[dt][0] = __hmul2(o_reg[dt][0], ah2);
                o_reg[dt][1] = __hmul2(o_reg[dt][1], ah2);
                o_reg[dt][2] = __hmul2(o_reg[dt][2], ah2);
                o_reg[dt][3] = __hmul2(o_reg[dt][3], ah2);
            }
            my_l = my_l * alpha + rsum;
            my_m = new_m;

            half2 pf0[4];
            volta_softmax_to_half2(pf0, d0);
            volta_hmma_pv8(pf0, vsub0, o_reg);
            if (v1 > 0) {
                half2 pf1[4];
                volta_softmax_to_half2(pf1, d1);
                volta_hmma_pv8(pf1, vsub1, o_reg);
            }
        }
        if (it + 1 < num_tiles) { __syncthreads(); }
    }

    if (tok < num_tokens) {
        if (kv_head == 0 && qh_local == 0) { inv_sx[tok] = 1.0f; }
        const float inv_l   = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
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
                oh[l]          = __floats2half2_rn((o.x * inv_l) * fast_sigmoid(g.x),
                                                   (o.y * inv_l) * fast_sigmoid(g.y));
            }
            out_u4[dt] = ov;
        }
    }
}
// ---------------------------------------------------------------------------
// 3B. BREAKTHROUGH HIGH-OCCUPANCY 16B-ALIGNED LDS.128 VOLTA HMMA FLASHATTENTION-2 V2!
//     - 4 warps/CTA (128 threads), Br=128 Q rows (8 tokens x 16 GQA heads), Bc=32 keys!
//     - Q lives in 16B-aligned q_smem[128][68] (34 KiB), freeing 64 regs/thread -> REG<=128 -> 2 CTAs/SM!
//     - Planar FP16 pre-dequantized KV -> single LDG.128 (uint4) per 8 halves, ZERO INT8 ALU in loop!
//     - 4x K-tile register reuse (1 Q LDS.128 -> 4 K LDS.128 -> 8 HMMA) + 32-key batched softmax!
// ---------------------------------------------------------------------------
__global__ void dequant_full_kv_i8_to_planar_f16_kernel(
    int full_kv_mode, const std::int32_t* __restrict__ f_block_table,
    const std::int8_t* __restrict__ k_i8, const std::int8_t* __restrict__ v_i8,
    const half* __restrict__ k_scale, const half* __restrict__ v_scale, int kv_begin, int kv_len,
    half* __restrict__ k_planar, half* __restrict__ v_planar, const half* __restrict__ k_f16,
    const half* __restrict__ v_f16) {
    // Grid: (kv_len, 2 kv_heads), Block: 32 threads (each thread converts 4 elems -> 4 fp16 for K & V)
    const int rel_t   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int lane    = static_cast<int>(threadIdx.x);
    if (rel_t >= kv_len) { return; }

    const int pos            = kv_begin + rel_t;
    const int phys_pos       = resolve_kv_phys_pos(pos, f_block_table);
    const std::int64_t h_idx = static_cast<std::int64_t>(phys_pos) * kKvHeads + kv_head;
    const std::int64_t dst_r = (static_cast<std::int64_t>(kv_head) * kv_len + rel_t) * kHeadDim;
    if (full_kv_mode == 0) { // FP16 KV: only the layout changes
        reinterpret_cast<uint2*>(k_planar + dst_r)[lane] = __ldg(reinterpret_cast<const uint2*>(k_f16 + h_idx * kHeadDim) + lane);
        reinterpret_cast<uint2*>(v_planar + dst_r)[lane] = __ldg(reinterpret_cast<const uint2*>(v_f16 + h_idx * kHeadDim) + lane);
        return;
    }

    {
        const float sc         = __half2float(__ldg(k_scale + h_idx));
        const std::uint32_t w4 = __ldg(reinterpret_cast<const std::uint32_t*>(k_i8 + h_idx * kHeadDim) + lane);
        uint2 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0]    = __floats2half2_rn(float(static_cast<std::int8_t>(w4 & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 8) & 0xffu)) * sc);
        h2[1]    = __floats2half2_rn(float(static_cast<std::int8_t>((w4 >> 16) & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 24) & 0xffu)) * sc);
        reinterpret_cast<uint2*>(k_planar + dst_r)[lane] = out;
    }
    if (full_kv_mode == 2) {
        const float sc         = __half2float(__ldg(v_scale + h_idx * 2 + (lane >> 4)));
        const std::uint16_t p2 =
            __ldg(reinterpret_cast<const std::uint16_t*>(v_i8 + h_idx * 64) + lane);
        const int n0 = (static_cast<int>(p2 & 0x0fu) << 28) >> 28;
        const int n1 = (static_cast<int>((p2 >> 4) & 0x0fu) << 28) >> 28;
        const int n2 = (static_cast<int>((p2 >> 8) & 0x0fu) << 28) >> 28;
        const int n3 = (static_cast<int>((p2 >> 12) & 0x0fu) << 28) >> 28;
        uint2 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0]    = __floats2half2_rn(float(n0) * sc, float(n1) * sc);
        h2[1]    = __floats2half2_rn(float(n2) * sc, float(n3) * sc);
        reinterpret_cast<uint2*>(v_planar + dst_r)[lane] = out;
    } else {
        const float sc         = __half2float(__ldg(v_scale + h_idx));
        const std::uint32_t w4 = __ldg(reinterpret_cast<const std::uint32_t*>(v_i8 + h_idx * kHeadDim) + lane);
        uint2 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0]    = __floats2half2_rn(float(static_cast<std::int8_t>(w4 & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 8) & 0xffu)) * sc);
        h2[1]    = __floats2half2_rn(float(static_cast<std::int8_t>((w4 >> 16) & 0xffu)) * sc,
                                     float(static_cast<std::int8_t>((w4 >> 24) & 0xffu)) * sc);
        reinterpret_cast<uint2*>(v_planar + dst_r)[lane] = out;
    }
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

// Coalesced LDG.128 (uint4 = 8 halves) load of 32 KV rows into kv_smem[32][68] using 128 threads.
// Each thread loads 4 uint4s = 32 halves (4 rows x 8 halves -> 4 LDG.128 total per thread!).
__device__ __forceinline__ void load_kv32_f16_cta128(half2 (&kv_smem)[32][kSmemStride16H2],
                                                     int tile_base, int tile_valid, int kv_head,
                                                     const half* __restrict__ s_ring, int s_mask,
                                                     const half* __restrict__ planar_kv,
                                                     int planar_base, int planar_stride) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int c8   = tid & 15;                      // 0..15 -> 16 uint4s = 128 halves per row!
    const int r0   = tid >> 4;                      // 0..7  -> 8 rows per pass, 4 passes = 32 rows!
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r = r0 + p * 8;
        uint4 v     = zv;
        if (r < tile_valid) {
            const int pos = tile_base + r;
            if (s_ring != nullptr) {
                const int slot = pos & s_mask;
                const auto* src = reinterpret_cast<const uint4*>(
                    s_ring + (static_cast<std::int64_t>(slot) * kKvHeads + kv_head) * kHeadDim);
                v = __ldg(src + c8);
            } else if (planar_kv != nullptr) {
                const std::int64_t row_idx =
                    static_cast<std::int64_t>(kv_head) * planar_stride + (pos - planar_base);
                const auto* src = reinterpret_cast<const uint4*>(planar_kv + row_idx * kHeadDim);
                v = __ldg(src + c8);
            }
        }
        *reinterpret_cast<uint4*>(&kv_smem[r][c8 * 4]) = v;
    }
}

__global__ void __launch_bounds__(128, 2)
gqa16_prefill_hmma_v2_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, int sliding_window,
    float attn_scale, const half* __restrict__ s_k_ring, const half* __restrict__ s_v_ring,
    int s_mask, const half* __restrict__ k_planar, const half* __restrict__ v_planar,
    int planar_base, int planar_stride, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_table, const half* __restrict__ f_k_f16,
    const half* __restrict__ f_v_f16, const std::int8_t* __restrict__ f_k_i8,
    const std::int8_t* __restrict__ f_v_i8, const half* __restrict__ f_k_scale,
    const half* __restrict__ f_v_scale, half* __restrict__ attn_out, float* __restrict__ inv_sx) {
    // 43.5 KiB static SMEM -> 2 CTAs/SM on GV100 (96 KiB SMEM carveout)!
    __shared__ alignas(16) half2 q_smem[128][kSmemStride16H2]; // 34,816 B (16B-aligned rows!)
    __shared__ alignas(16) half2 kv_smem[32][kSmemStride16H2]; //  8,704 B (reused for K, then V!)

    const int q_block = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int warp    = static_cast<int>(threadIdx.x) >> 5; // 0..3
    const int lane    = static_cast<int>(threadIdx.x) & 31;

    const int cta_tok0   = q_block * 8;
    const int cta_tok1   = min(cta_tok0 + 7, num_tokens - 1);
    const int cta_pos_lo = positions[cta_tok0];
    const int cta_pos_hi = positions[cta_tok1];
    const int kv_begin   = (sliding_window > 0) ? max(0, cta_pos_lo - sliding_window + 1) : 0;
    const int kv_end     = cta_pos_hi + 1;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const int my_pos = (tok < num_tokens) ? positions[tok] : -1;
    const int my_min_kv =
        (tok < num_tokens) ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0) : 1;
    const int my_max_kv = (tok < num_tokens) ? my_pos : -1;

    // Cooperative coalesced LDG.128 load of q_smem[128][68] (128 rows x 16 uint4s / 128 threads = 16 uint4s/thread)
    {
        const int tid  = static_cast<int>(threadIdx.x);
        const int c8   = tid & 15;
        const int r0   = tid >> 4; // 0..7
        const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int r    = r0 + p * 8; // 0..127 -> warp_r = r/32, tok_l = (r%32)/16, qh_l = r%16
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
    __syncthreads();

    const half2 z = __float2half2_rn(0.0f);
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

    const int col_base   = lane & 2;
    const int cols[4]    = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]  = {0, 1, 4, 5};
    const int idx_hi[4]  = {2, 3, 6, 7};
    const bool is_hi     = (lane & 2) != 0;
    const float scale_l2 = attn_scale * 1.4426950408889634f;
    const int num_tiles  = (kv_end - kv_begin + 31) >> 5;
    const half2* my_q    = &q_smem[warp * 32][0];
    const bool fast_fp16 = (s_k_ring != nullptr) || (k_planar != nullptr);

    for (int it = 0; it < num_tiles; ++it) {
        const int tile_base  = kv_begin + it * 32;
        const int tile_valid = min(32, kv_end - tile_base);

        // 1. Load K[tile_base..tile_base+31] into kv_smem
        if (fast_fp16) {
            load_kv32_f16_cta128(kv_smem, tile_base, tile_valid, kv_head, s_k_ring, s_mask,
                                 k_planar, planar_base, planar_stride);
        } else {
#pragma unroll
            for (int r = warp; r < 32; r += 4) {
                if (r < tile_valid) {
                    load_kv_row_warp(kv_smem[r], tile_base + r, kv_head, lane, nullptr, 0,
                                     full_kv_mode, false, f_block_table, f_k_f16, f_k_i8,
                                     f_k_scale);
                } else {
                    kv_smem[r][lane * 2]     = z;
                    kv_smem[r][lane * 2 + 1] = z;
                }
            }
        }
        __syncthreads();

        // 2. Compute S = Q_warp [32x128] @ K_tile^T [128x32] in ONE pass over q_smem!
        //    1 Q LDS.128 reused across 4 K LDS.128 -> 8 Volta HMMA ops per dt!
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

        // 3. Single-pass 32-key online softmax (2x fewer o_reg rescalings than Bc=16!)
        const bool all_unmasked =
            (tile_valid == 32) && (tile_base >= my_min_kv) && (tile_base + 31 <= my_max_kv);
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
        if (all_unmasked) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                d0[il] *= scale_l2; d0[ih] *= scale_l2;
                d1[il] *= scale_l2; d1[ih] *= scale_l2;
                d2[il] *= scale_l2; d2[ih] *= scale_l2;
                d3[il] *= scale_l2; d3[ih] *= scale_l2;
                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
        } else {
            const int v0 = min(8, tile_valid);
            const int v1 = min(8, max(0, tile_valid - 8));
            const int v2 = min(8, max(0, tile_valid - 16));
            const int v3 = min(8, max(0, tile_valid - 24));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                const int p0 = tile_base + cols[c];
                const bool ok0 = (cols[c] < v0) && (p0 >= my_min_kv) && (p0 <= my_max_kv);
                d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f;
                d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;

                const int p1 = tile_base + 8 + cols[c];
                const bool ok1 = (cols[c] < v1) && (p1 >= my_min_kv) && (p1 <= my_max_kv);
                d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f;
                d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;

                const int p2 = tile_base + 16 + cols[c];
                const bool ok2 = (cols[c] < v2) && (p2 >= my_min_kv) && (p2 <= my_max_kv);
                d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f;
                d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;

                const int p3 = tile_base + 24 + cols[c];
                const bool ok3 = (cols[c] < v3) && (p3 >= my_min_kv) && (p3 <= my_max_kv);
                d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f;
                d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;

                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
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

        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        volta_softmax_to_half2(pf0, d0);
        volta_softmax_to_half2(pf1, d1);
        volta_softmax_to_half2(pf2, d2);
        volta_softmax_to_half2(pf3, d3);

        // Wait for all warps to finish reading K before loading V into kv_smem
        __syncthreads();

        // 4. Load V[tile_base..tile_base+31] into kv_smem
        if (fast_fp16) {
            load_kv32_f16_cta128(kv_smem, tile_base, tile_valid, kv_head, s_v_ring, s_mask,
                                 v_planar, planar_base, planar_stride);
        } else {
#pragma unroll
            for (int r = warp; r < 32; r += 4) {
                if (r < tile_valid) {
                    load_kv_row_warp(kv_smem[r], tile_base + r, kv_head, lane, nullptr, 0,
                                     full_kv_mode, true, f_block_table, f_v_f16, f_v_i8, f_v_scale);
                } else {
                    kv_smem[r][lane * 2]     = z;
                    kv_smem[r][lane * 2 + 1] = z;
                }
            }
        }
        __syncthreads();

        // 5. Accumulate O += P [32x32] @ V [32x128] (8 HMMA ops per dt!)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            volta_load_v(vf, &kv_smem[0][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf0, vf);
            volta_load_v(vf, &kv_smem[8][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf1, vf);
            volta_load_v(vf, &kv_smem[16][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf2, vf);
            volta_load_v(vf, &kv_smem[24][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf3, vf);
        }
        if (it + 1 < num_tiles) { __syncthreads(); }
    }

    if (tok < num_tokens) {
        if (kv_head == 0 && qh_local == 0) { inv_sx[tok] = 1.0f; }
        const float inv_l   = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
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
                oh[l]          = __floats2half2_rn((o.x * inv_l) * fast_sigmoid(g.x),
                                                   (o.y * inv_l) * fast_sigmoid(g.y));
            }
            out_u4[dt] = ov;
        }
    }
}

// ---------------------------------------------------------------------------
// 3C. BREAKTHROUGH 8-WARP Br=256 DOUBLE-BUFFERED VOLTA HMMA FLASHATTENTION-2 V3!
//     - 8 warps/CTA (256 threads), Br=256 Q rows (16 tokens x 16 GQA heads), Bc=32 keys!
//     - 87,040 B dynamic SMEM (<= 96 KiB GV100 carveout!) -> 1 CTA/SM = 8 warps/SM (100% occ!)
//     - 2x higher K/V arithmetic intensity vs Br=128 AND double-buffered K/V prefetching:
//       V[it] LDG.128 overlaps QK HMMA + softmax; K[it+1] LDG.128 overlaps PV HMMA!
//     - Only 2 __syncthreads() per 32-key tile (down from 4!) — 100% BIT-EXACT!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void prefetch_kv32_f16_cta256(
    uint4& reg0, uint4& reg1, int tile_base, int tile_valid, int kv_head,
    const half* __restrict__ s_ring, int s_mask, const half* __restrict__ planar_kv,
    int planar_base, int planar_stride) {
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int c8   = tid & 15;                      // 16 uint4s = 128 halves
    const int r0   = tid >> 4;                      // 0..15 -> 2 rows/thread = 32 rows!
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
    auto load_row  = [&](int r) -> uint4 {
        if (r >= tile_valid) { return zv; }
        const int pos = tile_base + r;
        if (s_ring != nullptr) {
            const int slot  = pos & s_mask;
            const auto* src = reinterpret_cast<const uint4*>(
                s_ring + (static_cast<std::int64_t>(slot) * kKvHeads + kv_head) * kHeadDim);
            return __ldg(src + c8);
        }
        const std::int64_t row_idx =
            static_cast<std::int64_t>(kv_head) * planar_stride + (pos - planar_base);
        const auto* src = reinterpret_cast<const uint4*>(planar_kv + row_idx * kHeadDim);
        return __ldg(src + c8);
    };
    reg0 = load_row(r0);
    reg1 = load_row(r0 + 16);
}

__device__ __forceinline__ void store_v32_cta256(half2 (*smem)[kSmemStride16H2], uint4 reg0, uint4 reg1) {
    const int tid = static_cast<int>(threadIdx.x);
    volta_store_v_swz(&smem[0][0], kSmemStride16H2, tid >> 4, tid & 15, reg0);
    volta_store_v_swz(&smem[0][0], kSmemStride16H2, (tid >> 4) + 16, tid & 15, reg1);
}

__device__ __forceinline__ void store_kv32_cta256(half2 (*smem)[kSmemStride16H2], uint4 reg0,
                                                  uint4 reg1) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c8  = tid & 15;
    const int r0  = tid >> 4;
    *reinterpret_cast<uint4*>(&smem[r0][c8 * 4])      = reg0;
    *reinterpret_cast<uint4*>(&smem[r0 + 16][c8 * 4]) = reg1;
}

__global__ void __launch_bounds__(256, 1)
gqa16_prefill_hmma_v3_8w_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, int sliding_window,
    float attn_scale, const half* __restrict__ s_k_ring, const half* __restrict__ s_v_ring,
    int s_mask, const half* __restrict__ k_planar, const half* __restrict__ v_planar,
    int planar_base, int planar_stride, half* __restrict__ attn_out, float* __restrict__ inv_sx) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2] = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*k_smem)[kSmemStride16H2] = q_smem + 256;
    auto (*v_smem)[kSmemStride16H2] = k_smem + 32;

    const int q_block = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5; // 0..7
    const int lane    = tid & 31;

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, num_tokens - 1);
    const int cta_pos_lo = positions[cta_tok0];
    const int cta_pos_hi = positions[cta_tok1];
    const int kv_begin   = (sliding_window > 0) ? max(0, cta_pos_lo - sliding_window + 1) : 0;
    const int kv_end     = cta_pos_hi + 1;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const int my_pos = (tok < num_tokens) ? positions[tok] : -1;
    const int my_min_kv =
        (tok < num_tokens) ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0) : 1;
    const int my_max_kv = (tok < num_tokens) ? my_pos : -1;

    // Cooperative coalesced LDG.128 load of q_smem[256][68] (256 rows x 16 uint4s / 256 threads = 16 uint4s/thread)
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

    const int num_tiles = (kv_end - kv_begin + 31) >> 5;
    if (num_tiles > 0) {
        uint4 k0, k1;
        prefetch_kv32_f16_cta256(k0, k1, kv_begin, min(32, kv_end - kv_begin), kv_head, s_k_ring,
                                 s_mask, k_planar, planar_base, planar_stride);
        store_kv32_cta256(k_smem, k0, k1);
    }
    __syncthreads();

    const half2 z = __float2half2_rn(0.0f);
    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = z; o_reg[dt][1] = z; o_reg[dt][2] = z; o_reg[dt][3] = z;
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int col_base   = lane & 2;
    const int cols[4]    = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]  = {0, 1, 4, 5};
    const int idx_hi[4]  = {2, 3, 6, 7};
    const bool is_hi     = (lane & 2) != 0;
    const float scale_l2 = attn_scale * 1.4426950408889634f;
    const half2* my_q    = &q_smem[warp * 32][0];

    for (int it = 0; it < num_tiles; ++it) {
        const int tile_base  = kv_begin + it * 32;
        const int tile_valid = min(32, kv_end - tile_base);

        // 1. Issue V[it] LDG.128 BEFORE QK HMMA -> overlaps global latency with Tensor Core QK + softmax!
        uint4 vr0, vr1;
        prefetch_kv32_f16_cta256(vr0, vr1, tile_base, tile_valid, kv_head, s_v_ring, s_mask,
                                 v_planar, planar_base, planar_stride);

        // 2. QK HMMA from q_smem and k_smem (8 HMMA ops per dt!)
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
            volta_load_k_u4(kf, &k_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
            volta_load_k_u4(kf, &k_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
            volta_load_k_u4(kf, &k_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
            volta_load_k_u4(kf, &k_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
        }

        // 3. 32-key online softmax + store prefetched V[it] into v_smem!
        const bool all_unmasked =
            (tile_valid == 32) && (tile_base >= my_min_kv) && (tile_base + 31 <= my_max_kv);
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
        if (all_unmasked) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                d0[il] *= scale_l2; d0[ih] *= scale_l2;
                d1[il] *= scale_l2; d1[ih] *= scale_l2;
                d2[il] *= scale_l2; d2[ih] *= scale_l2;
                d3[il] *= scale_l2; d3[ih] *= scale_l2;
                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
        } else {
            const int v0 = min(8, tile_valid);
            const int v1 = min(8, max(0, tile_valid - 8));
            const int v2 = min(8, max(0, tile_valid - 16));
            const int v3 = min(8, max(0, tile_valid - 24));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                const int p0 = tile_base + cols[c];
                const bool ok0 = (cols[c] < v0) && (p0 >= my_min_kv) && (p0 <= my_max_kv);
                d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f;
                d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
                const int p1 = tile_base + 8 + cols[c];
                const bool ok1 = (cols[c] < v1) && (p1 >= my_min_kv) && (p1 <= my_max_kv);
                d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f;
                d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
                const int p2 = tile_base + 16 + cols[c];
                const bool ok2 = (cols[c] < v2) && (p2 >= my_min_kv) && (p2 <= my_max_kv);
                d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f;
                d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
                const int p3 = tile_base + 24 + cols[c];
                const bool ok3 = (cols[c] < v3) && (p3 >= my_min_kv) && (p3 <= my_max_kv);
                d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f;
                d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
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

        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        volta_softmax_to_half2(pf0, d0);
        volta_softmax_to_half2(pf1, d1);
        volta_softmax_to_half2(pf2, d2);
        volta_softmax_to_half2(pf3, d3);

        // Store prefetched V[it] into v_smem (k_smem is now unused -> single barrier!)
        store_v32_cta256(v_smem, vr0, vr1);
        __syncthreads();

        // 4. Prefetch K[it+1] LDG.128 BEFORE PV HMMA -> overlaps global latency with Tensor Core PV!
        uint4 kr0, kr1;
        if (it + 1 < num_tiles) {
            const int next_base = kv_begin + (it + 1) * 32;
            prefetch_kv32_f16_cta256(kr0, kr1, next_base, min(32, kv_end - next_base), kv_head,
                                     s_k_ring, s_mask, k_planar, planar_base, planar_stride);
        }

        // 5. PV HMMA from pf0..pf3 and v_smem (8 HMMA ops per dt!)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            volta_load_k_u4(vf, &v_smem[0][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf0, vf);
            volta_load_k_u4(vf, &v_smem[8][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf1, vf);
            volta_load_k_u4(vf, &v_smem[16][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf2, vf);
            volta_load_k_u4(vf, &v_smem[24][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf3, vf);
        }
        if (it + 1 < num_tiles) {
            store_kv32_cta256(k_smem, kr0, kr1);
            __syncthreads();
        }
    }

    if (tok < num_tokens) {
        if (kv_head == 0 && qh_local == 0) { inv_sx[tok] = 1.0f; }
        const float inv_l   = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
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
                oh[l]          = __floats2half2_rn((o.x * inv_l) * fast_sigmoid(g.x),
                                                   (o.y * inv_l) * fast_sigmoid(g.y));
            }
            out_u4[dt] = ov;
        }
    }
}

__device__ __forceinline__ void dequant4_i8_prmt(std::uint32_t w4, half sc, half2& h0, half2& h1);

// 32 INT8 KV rows straight from the paged cache: one 16-byte load per thread (row tid / 8), converted while
// storing to shared memory. Same values as the planar FP16 copy, half the traffic and no copy to make.
__device__ __forceinline__ void prefetch_kv32_i8_cta256(uint4& raw, half& sc, int tile_base,
                                                        int tile_valid, int kv_head,
                                                        const std::int32_t* __restrict__ f_bt,
                                                        const std::int8_t* __restrict__ x_i8,
                                                        const half* __restrict__ x_scale) {
    const int tid = static_cast<int>(threadIdx.x);
    const int r   = tid >> 3;
    raw           = make_uint4(0u, 0u, 0u, 0u);
    sc            = __float2half(0.0f);
    if (r < tile_valid) {
        const std::int64_t h_idx =
            static_cast<std::int64_t>(resolve_kv_phys_pos(tile_base + r, f_bt)) * kKvHeads + kv_head;
        raw = __ldg(reinterpret_cast<const uint4*>(x_i8 + h_idx * kHeadDim) + (tid & 7));
        sc  = __ldg(x_scale + h_idx);
    }
}
template <bool kSwz = false>
__device__ __forceinline__ void store_kv32_i8_cta256(half2 (*smem)[kSmemStride16H2], const uint4& raw,
                                                     half sc) {
    const int tid = static_cast<int>(threadIdx.x);
    half2* dst    = &smem[tid >> 3][(tid & 7) * 8];
    uint4 lo, hi;
    auto* l = reinterpret_cast<half2*>(&lo);
    auto* h = reinterpret_cast<half2*>(&hi);
    dequant4_i8_prmt(raw.x, sc, l[0], l[1]);
    dequant4_i8_prmt(raw.y, sc, l[2], l[3]);
    dequant4_i8_prmt(raw.z, sc, h[0], h[1]);
    dequant4_i8_prmt(raw.w, sc, h[2], h[3]);
    if (kSwz) {
        volta_store_v_swz(&smem[0][0], kSmemStride16H2, tid >> 3, (tid & 7) * 2, lo);
        volta_store_v_swz(&smem[0][0], kSmemStride16H2, tid >> 3, (tid & 7) * 2 + 1, hi);
    } else {
        *reinterpret_cast<uint4*>(dst)     = lo;
        *reinterpret_cast<uint4*>(dst + 4) = hi;
    }
}

// 3C. Exact full-attention prefill that reads values only where they count: every key is scored, tiles whose
//     best key weighs less than 2^-skip_l2 of the best match so far skip the value load, softmax and PV product.
template <bool kI8>
__global__ void __launch_bounds__(256, 1)
gqa16_prefill_hmma_skip_kernel(
    const half* __restrict__ q, const half* __restrict__ qkvg,
    const std::int32_t* __restrict__ positions, int num_tokens, int sliding_window,
    float attn_scale, const half* __restrict__ s_k_ring, const half* __restrict__ s_v_ring,
    int s_mask, const half* __restrict__ k_planar, const half* __restrict__ v_planar,
    int planar_base, int planar_stride, half* __restrict__ attn_out, float* __restrict__ inv_sx,
    float skip_l2, unsigned long long* __restrict__ stats, const std::int32_t* __restrict__ f_bt,
    const std::int8_t* __restrict__ f_k8, const std::int8_t* __restrict__ f_v8,
    const half* __restrict__ f_ks, const half* __restrict__ f_vs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2] = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*k_smem)[kSmemStride16H2] = q_smem + 256;
    auto (*v_smem)[kSmemStride16H2] = k_smem + 32;

    const int q_block = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5; // 0..7
    const int lane    = tid & 31;

    const int cta_tok0   = q_block * 16;
    const int cta_tok1   = min(cta_tok0 + 15, num_tokens - 1);
    const int cta_pos_lo = positions[cta_tok0];
    const int cta_pos_hi = positions[cta_tok1];
    const int kv_begin   = (sliding_window > 0) ? max(0, cta_pos_lo - sliding_window + 1) : 0;
    const int kv_end     = cta_pos_hi + 1;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok       = cta_tok0 + warp * 2 + tok_local;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    const int my_pos = (tok < num_tokens) ? positions[tok] : -1;
    const int my_min_kv =
        (tok < num_tokens) ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0) : 1;
    const int my_max_kv = (tok < num_tokens) ? my_pos : -1;

    // Cooperative coalesced LDG.128 load of q_smem[256][68] (256 rows x 16 uint4s / 256 threads = 16 uint4s/thread)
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

    const int num_tiles = (kv_end - kv_begin + 31) >> 5;
    if (kI8 && num_tiles > 0) {
        uint4 raw;
        half sc;
        prefetch_kv32_i8_cta256(raw, sc, kv_begin, min(32, kv_end - kv_begin), kv_head, f_bt, f_k8, f_ks);
        store_kv32_i8_cta256(k_smem, raw, sc);
    } else if (num_tiles > 0) {
        uint4 k0, k1;
        prefetch_kv32_f16_cta256(k0, k1, kv_begin, min(32, kv_end - kv_begin), kv_head, s_k_ring,
                                 s_mask, k_planar, planar_base, planar_stride);
        store_kv32_cta256(k_smem, k0, k1);
    }
    __syncthreads();

    float o_f32[16][8]; // FP32 running output, QK layout (rows lane & ~2 and lane | 2)
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
        for (int l = 0; l < 8; ++l) { o_f32[dt][l] = 0.0f; }
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int col_base   = lane & 2;
    const int cols[4]    = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]  = {0, 1, 4, 5};
    const int idx_hi[4]  = {2, 3, 6, 7};
    const bool is_hi     = (lane & 2) != 0;
    const float scale_l2 = attn_scale * 1.4426950408889634f;
    const half2* my_q    = &q_smem[warp * 32][0];

    // Order: the first tile (the sink), then from the newest tile back to the oldest, so the running maximum is
    // high before the bulk of the keys is scored.
    auto tile_at = [&](int i) { return kv_begin + ((i == 0) ? 0 : num_tiles - i) * 32; };
    unsigned n_alive = 0, n_cta = 0, n16 = 0, n12 = 0, n8 = 0;

    for (int it = 0; it < num_tiles; ++it) {
        const int tile_base  = tile_at(it);
        const int tile_valid = min(32, kv_end - tile_base);

        // 1. Issue K[it+1] before the QK HMMA, which hides its latency.
        uint4 kr0, kr1;
        half ksc;
        if (kI8 && it + 1 < num_tiles) {
            const int next_base = tile_at(it + 1);
            prefetch_kv32_i8_cta256(kr0, ksc, next_base, min(32, kv_end - next_base), kv_head, f_bt, f_k8, f_ks);
        } else if (it + 1 < num_tiles) {
            const int next_base = tile_at(it + 1);
            prefetch_kv32_f16_cta256(kr0, kr1, next_base, min(32, kv_end - next_base), kv_head,
                                     s_k_ring, s_mask, k_planar, planar_base, planar_stride);
        }

        uint4 v_raw;
        half v_sc;
        if (kI8) { prefetch_kv32_i8_cta256(v_raw, v_sc, tile_base, tile_valid, kv_head, f_bt, f_v8, f_vs); }

        // 2. QK HMMA from q_smem and k_smem (8 HMMA ops per dt!)
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
            volta_load_k_u4(kf, &k_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
            volta_load_k_u4(kf, &k_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
            volta_load_k_u4(kf, &k_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
            volta_load_k_u4(kf, &k_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
        }

        // 3. 32-key online softmax + store prefetched V[it] into v_smem!
        const bool all_unmasked =
            (tile_valid == 32) && (tile_base >= my_min_kv) && (tile_base + 31 <= my_max_kv);
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
        if (all_unmasked) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                d0[il] *= scale_l2; d0[ih] *= scale_l2;
                d1[il] *= scale_l2; d1[ih] *= scale_l2;
                d2[il] *= scale_l2; d2[ih] *= scale_l2;
                d3[il] *= scale_l2; d3[ih] *= scale_l2;
                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
        } else {
            const int v0 = min(8, tile_valid);
            const int v1 = min(8, max(0, tile_valid - 8));
            const int v2 = min(8, max(0, tile_valid - 16));
            const int v3 = min(8, max(0, tile_valid - 24));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = idx_lo[c], ih = idx_hi[c];
                const int p0 = tile_base + cols[c];
                const bool ok0 = (cols[c] < v0) && (p0 >= my_min_kv) && (p0 <= my_max_kv);
                d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f;
                d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;
                const int p1 = tile_base + 8 + cols[c];
                const bool ok1 = (cols[c] < v1) && (p1 >= my_min_kv) && (p1 <= my_max_kv);
                d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f;
                d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;
                const int p2 = tile_base + 16 + cols[c];
                const bool ok2 = (cols[c] < v2) && (p2 >= my_min_kv) && (p2 <= my_max_kv);
                d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f;
                d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;
                const int p3 = tile_base + 24 + cols[c];
                const bool ok3 = (cols[c] < v3) && (p3 >= my_min_kv) && (p3 <= my_max_kv);
                d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f;
                d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;
                m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
            }
        }
        m_lo                 = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi                 = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        // Every key is scored; the values are only read when some key of this tile can weigh more than
        // 2^-skip_l2 of the best match so far (2^-25 is zero in the FP16 weights anyway).
        const bool alive =
            __ballot_sync(0xffffffffu, (m_lo > old_m_lo - skip_l2) || (m_hi > old_m_hi - skip_l2)) != 0u;
        const bool any = __syncthreads_or(alive ? 1 : 0) != 0;
        if (stats != nullptr) {
            const float gap = fmaxf(m_lo - old_m_lo, m_hi - old_m_hi);
            n16 += __ballot_sync(0xffffffffu, gap > -16.0f) != 0u;
            n12 += __ballot_sync(0xffffffffu, gap > -12.0f) != 0u;
            n8 += __ballot_sync(0xffffffffu, gap > -8.0f) != 0u;
            n_alive += alive ? 1u : 0u;
            n_cta += any ? 1u : 0u;
        }
        if (it + 1 < num_tiles) {
            if (kI8) { store_kv32_i8_cta256(k_smem, kr0, ksc); } else { store_kv32_cta256(k_smem, kr0, kr1); }
        }
        if (kI8 && any) {
            store_kv32_i8_cta256<true>(v_smem, v_raw, v_sc);
        } else if (any) {
            uint4 vr0, vr1;
            prefetch_kv32_f16_cta256(vr0, vr1, tile_base, tile_valid, kv_head, s_v_ring, s_mask,
                                     v_planar, planar_base, planar_stride);
            store_v32_cta256(v_smem, vr0, vr1);
        }
        __syncthreads();
        if (!alive) { continue; }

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
        const float a_lo  = __shfl_sync(0xffffffffu, alpha, lane & ~2);
        const float a_hi  = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
        my_l = my_l * alpha + rsum;
        my_m = new_m;

        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        volta_softmax_to_half2(pf0, d0);
        volta_softmax_to_half2(pf1, d1);
        volta_softmax_to_half2(pf2, d2);
        volta_softmax_to_half2(pf3, d3);

        // 5. PV HMMA per tile from zero, then one rounded FP32 fused multiply-add into the running output: the
        //    tensor cores truncate towards zero, which would drift one way over thousands of tiles.
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            float t[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            volta_load_k_u4(vf, &v_smem[0][dt * 4], kSmemStride16H2);  volta_mma_pv_f32(t, pf0, vf);
            volta_load_k_u4(vf, &v_smem[8][dt * 4], kSmemStride16H2);  volta_mma_pv_f32(t, pf1, vf);
            volta_load_k_u4(vf, &v_smem[16][dt * 4], kSmemStride16H2); volta_mma_pv_f32(t, pf2, vf);
            volta_load_k_u4(vf, &v_smem[24][dt * 4], kSmemStride16H2); volta_mma_pv_f32(t, pf3, vf);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                o_f32[dt][idx_lo[c]] = fmaf(o_f32[dt][idx_lo[c]], a_lo, t[idx_lo[c]]);
                o_f32[dt][idx_hi[c]] = fmaf(o_f32[dt][idx_hi[c]], a_hi, t[idx_hi[c]]);
            }
        }
    }
    if (stats != nullptr && lane == 0) {
        atomicAdd(&stats[0], static_cast<unsigned long long>(num_tiles));
        atomicAdd(&stats[1], static_cast<unsigned long long>(n_alive));
        atomicAdd(&stats[2], static_cast<unsigned long long>(n16));
        atomicAdd(&stats[3], static_cast<unsigned long long>(n12));
        atomicAdd(&stats[4], static_cast<unsigned long long>(n8));
        if (warp == 0) { atomicAdd(&stats[5], static_cast<unsigned long long>(n_cta)); }
    }

    // Normalise in FP32, then to the per-row FP16 layout.
    half2 o_reg[16][4];
    {
        const float inv  = (my_l > 0.0f) ? __fdividef(1.0f, my_l) : 0.0f;
        const float i_lo = __shfl_sync(0xffffffffu, inv, lane & ~2);
        const float i_hi = __shfl_sync(0xffffffffu, inv, (lane & ~2) | 2);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { o_f32[dt][idx_lo[c]] *= i_lo; o_f32[dt][idx_hi[c]] *= i_hi; }
            volta_softmax_to_half2(o_reg[dt], o_f32[dt]);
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
// 4. BREAKTHROUGH 8-WARP DOUBLE-BUFFERED PRMT VOLTA HMMA SPLIT-K SHARED-KV
//    DECODE/VERIFY + 2-STAGE EXACT-BOX-BOUND 1M PAGE SCREENING!
//    - Unifies single-slot (W=1..16) AND multi-agent batched paged (B=1..8, W=1..8)
//      so tokens belonging to the same slot share ONE KV read (8x less traffic for B=1 W=8!).
//    - Bit-exact PRMT+HSUB2+HMUL2 INT8 & INT4 (K8V4) dequant + double-buffered K/V overlap.
//    - For NoPE Full layers > budget_pages (default 1024 pages = 65,536 exact tokens):
//      Stage 1A scores ALL 64-tok pages via exact HMMA box upper bound:
//        U(q, p) = Q @ K_mid^T + |Q| @ K_rad^T  (~0.65 ms across all 13 layers at 1M!)
//      Stage 1B selects Sink(0) + LocalTail(32 pages) + Top-(budget-33) pages via
//        256-bin SMEM histogram (~0.15 ms across all 13 layers at 1M!)
//      Stage 2 runs 100% exact Volta HMMA over the selected pages (~3.2 ms at 1M!)
//      -> Keeps 1M W=8 verify attention ~4 ms (150+ tok/s single-stream decode at 1M!).
// ---------------------------------------------------------------------------
__device__ __forceinline__ half2 fast_habs2(half2 x) {
    const std::uint32_t u = *reinterpret_cast<const std::uint32_t*>(&x) & 0x7fff7fffu;
    return *reinterpret_cast<const half2*>(&u);
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    int* iaddr = reinterpret_cast<int*>(addr);
    int old    = *iaddr;
    while (__int_as_float(old) < val) {
        int assumed = old;
        old         = atomicCAS(iaddr, assumed, __float_as_int(val));
        if (old == assumed) { break; }
    }
}

// Bit-exact INT8 -> FP16x2 via PRMT + HSUB2 + HMUL2 (zero I2F/F2F!)
__device__ __forceinline__ void dequant4_i8_prmt(std::uint32_t w4, half sc, half2& h0, half2& h1) {
    const std::uint32_t u  = w4 ^ 0x80808080u;
    const std::uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140);
    const std::uint32_t hi = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 c1152      = __half2half2(__ushort_as_half(0x6480u)); // 1152.0 exact
    const half2 sch2       = __half2half2(sc);
    h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo), c1152), sch2);
    h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi), c1152), sch2);
}

// Bit-exact signed INT4 (K8V4) -> FP16x2 via 0x6400 | (nib ^ 8) - 1032.0 + HMUL2!
__device__ __forceinline__ void dequant4_i4_prmt(std::uint32_t p2, half sc, half2& h0, half2& h1) {
    const std::uint32_t n0 = (p2 & 0x0fu) ^ 0x08u;
    const std::uint32_t n1 = ((p2 >> 4) & 0x0fu) ^ 0x08u;
    const std::uint32_t n2 = ((p2 >> 8) & 0x0fu) ^ 0x08u;
    const std::uint32_t n3 = ((p2 >> 12) & 0x0fu) ^ 0x08u;
    const std::uint32_t lo = (0x6400u | n0) | ((0x6400u | n1) << 16);
    const std::uint32_t hi = (0x6400u | n2) | ((0x6400u | n3) << 16);
    const half2 c1032      = __half2half2(__ushort_as_half(0x6408u)); // 1032.0 exact
    const half2 sch2       = __half2half2(sc);
    h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo), c1032), sch2);
    h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi), c1032), sch2);
}

__device__ __forceinline__ int sliding_ring_slot(int pos, int cap) {
    if ((cap & (cap - 1)) == 0) { return pos & (cap - 1); }
    if (cap == 2112) {
        const unsigned blk = static_cast<unsigned>(pos) >> 6;
        const unsigned q   = __umulhi(blk, 0x7C1F07C2u) >> 4;
        return pos - static_cast<int>(q * 2112u);
    }
    return pos % cap;
}

__device__ __forceinline__ void prefetch_8rows_kv_unified(
    uint2 (&raw_u2)[8], half (&sc)[8], int tile_pos0, int tile_valid, int kv_head, int sub_warp,
    int lane, const half* __restrict__ s_ring, int s_cap, int full_kv_mode, bool is_v,
    const half* __restrict__ f_f16, const std::int8_t* __restrict__ f_i8,
    const half* __restrict__ f_scale) {
    const half hz = __float2half(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = sub_warp + i * 4;
        if (r < tile_valid) {
            if (s_ring != nullptr) {
                const int slot = sliding_ring_slot(tile_pos0 + r, s_cap);
                raw_u2[i]      = __ldg(reinterpret_cast<const uint2*>(
                                      s_ring +
                                      (static_cast<std::int64_t>(slot) * kKvHeads + kv_head) *
                                          kHeadDim) +
                                  lane);
            } else {
                const std::int64_t h_idx =
                    static_cast<std::int64_t>(tile_pos0 + r) * kKvHeads + kv_head;
                if (full_kv_mode == 0) {
                    raw_u2[i] =
                        __ldg(reinterpret_cast<const uint2*>(f_f16 + h_idx * kHeadDim) + lane);
                } else if (is_v && full_kv_mode == 2) {
                    raw_u2[i].x = __ldg(
                        reinterpret_cast<const std::uint16_t*>(f_i8 + h_idx * 64) + lane);
                    sc[i] = __ldg(f_scale + h_idx * 2 + (lane >> 4));
                } else {
                    raw_u2[i].x = __ldg(
                        reinterpret_cast<const std::uint32_t*>(f_i8 + h_idx * kHeadDim) + lane);
                    sc[i] = __ldg(f_scale + h_idx);
                }
            }
        } else {
            raw_u2[i] = make_uint2((s_ring == nullptr && full_kv_mode != 0 && !(is_v && full_kv_mode == 2))
                                       ? 0x80808080u
                                       : 0u,
                                   0u);
            sc[i]     = hz;
        }
    }
}

__device__ __forceinline__ void store_8rows_kv_unified(
    half2 (*smem)[kSmemStride16H2], const uint2 (&raw_u2)[8], const half (&sc)[8], int sub_warp,
    int lane, bool is_fp16, bool is_k8v4_v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = sub_warp + i * 4;
        half2 h0, h1;
        if (is_fp16) {
            const auto* vh2 = reinterpret_cast<const half2*>(&raw_u2[i]);
            h0              = vh2[0];
            h1              = vh2[1];
        } else if (is_k8v4_v) {
            dequant4_i4_prmt(raw_u2[i].x, sc[i], h0, h1);
        } else {
            dequant4_i8_prmt(raw_u2[i].x, sc[i], h0, h1);
        }
        smem[r][lane * 2]     = h0;
        smem[r][lane * 2 + 1] = h1;
    }
}

// Stage 1A: Exact Volta HMMA Box-Bound Page Scoring:
//   U(q, p) = (Q @ K_mid^T + |Q| @ K_rad^T) * attn_scale
//   page_score[p] = max_{t, h} (U(q_{t,h}, p) - ref_m[t, h])
//   where ref_m[t, h] = max_{p in Sink(0) U LocalTail(last 31 pages)} U(q_{t,h}, p).
__global__ void __launch_bounds__(128, 1)
gqa16_box_score_hmma_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_ids, int num_tokens, int tokens_per_group,
    float attn_scale, int num_splits, const std::int32_t* __restrict__ f_block_tables,
    int f_pool_pages, const half* __restrict__ k_box_min, const half* __restrict__ k_box_max,
    int budget_pages, int max_pages_stride, float* __restrict__ page_scores_out,
    std::int32_t* __restrict__ active_count_out, float radius_weight) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2]   = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*mid_smem)[kSmemStride16H2] = q_smem + 128;
    auto (*rad_smem)[kSmemStride16H2] = mid_smem + 32;
    __shared__ float s_pg_max[32];

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int grp     = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int grp_tok0 = grp * tokens_per_group;
    const int grp_w    = min(tokens_per_group, num_tokens - grp_tok0);
    if (grp_w <= 0) { return; }

    const int pos_hi       = positions[grp_tok0 + grp_w - 1];
    const int actual_pages = (pos_hi + 64) >> 6;
    const int g_idx        = grp * kKvHeads + kv_head;
    if (actual_pages <= budget_pages) {
        if (split == 0 && tid == 0) { active_count_out[g_idx] = -1; }
        return;
    }

    const int slot = (slot_ids != nullptr) ? slot_ids[grp_tok0] : 0;
    const std::int32_t* f_bt =
        (f_block_tables != nullptr && f_pool_pages > 0)
            ? (f_block_tables + static_cast<std::int64_t>(slot) * f_pool_pages)
            : f_block_tables;

    // Cooperative LDG.128 load of q_smem[128][68]
    {
        const int c8   = tid & 15;
        const int r0   = tid >> 4;
        const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int r    = r0 + p * 8;
            const int r_t  = r >> 4;
            const int r_qh = kv_head * kGqaGroup + (r & 15);
            uint4 v        = zv;
            if (r_t < grp_w) {
                v = __ldg(reinterpret_cast<const uint4*>(
                              q + (static_cast<std::int64_t>(grp_tok0 + r_t) * kQHeads + r_qh) *
                                      kHeadDim) +
                          c8);
            }
            *reinterpret_cast<uint4*>(&q_smem[r][c8 * 4]) = v;
        }
    }

    const half2 half_c = __float2half2_rn(0.5f);
    const half2 rad_c  = __float2half2_rn(0.5f * radius_weight);
    const half2 hz2    = __float2half2_rn(0.0f);
    auto load_box_tile = [&](auto get_logical_pg, int valid_n) {
#pragma unroll
        for (int r = warp; r < 32; r += 4) {
            if (r < valid_n) {
                const int lpg  = get_logical_pg(r);
                const int ppg  = resolve_kv_phys_page(lpg, f_bt);
                const std::int64_t off =
                    (static_cast<std::int64_t>(ppg) * kKvHeads + kv_head) * kHeadDim;
                const uint2 mnv  = __ldg(reinterpret_cast<const uint2*>(k_box_min + off) + lane);
                const uint2 mxv  = __ldg(reinterpret_cast<const uint2*>(k_box_max + off) + lane);
                const auto* mnh  = reinterpret_cast<const half2*>(&mnv);
                const auto* mxh  = reinterpret_cast<const half2*>(&mxv);
                mid_smem[r][lane * 2]     = __hmul2(__hadd2(mxh[0], mnh[0]), half_c);
                mid_smem[r][lane * 2 + 1] = __hmul2(__hadd2(mxh[1], mnh[1]), half_c);
                rad_smem[r][lane * 2]     = __hmul2(__hsub2(mxh[0], mnh[0]), rad_c);
                rad_smem[r][lane * 2 + 1] = __hmul2(__hsub2(mxh[1], mnh[1]), rad_c);
            } else {
                mid_smem[r][lane * 2] = hz2; mid_smem[r][lane * 2 + 1] = hz2;
                rad_smem[r][lane * 2] = hz2; rad_smem[r][lane * 2 + 1] = hz2;
            }
        }
    };

    const half2* my_q   = &q_smem[warp * 32][0];
    const int col_base  = lane & 2;
    const int cols[4]   = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5};
    const int idx_hi[4] = {2, 3, 6, 7};
    const int tok_in_w  = warp * 2 + ((lane & ~2) >> 4);
    const bool tok_ok   = (tok_in_w < grp_w);

    // 1. Compute per-head reference ref_m on Sink(page 0) + LocalTail(last 31 pages)
    load_box_tile([&](int r) { return (r == 0) ? 0 : (actual_pages - 31 + (r - 1)); }, 32);
    __syncthreads();

    float ref_m_lo = -1.0e30f;
    float ref_m_hi = -1.0e30f;
    if (warp * 2 < grp_w) {
        float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], aqf[4], kf[4];
            volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
            aqf[0] = fast_habs2(qf[0]); aqf[1] = fast_habs2(qf[1]);
            aqf[2] = fast_habs2(qf[2]); aqf[3] = fast_habs2(qf[3]);
            volta_load_k_u4(kf, &mid_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
            volta_load_k_u4(kf, &rad_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, aqf, kf);
            volta_load_k_u4(kf, &mid_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
            volta_load_k_u4(kf, &rad_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, aqf, kf);
            volta_load_k_u4(kf, &mid_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
            volta_load_k_u4(kf, &rad_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, aqf, kf);
            volta_load_k_u4(kf, &mid_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
            volta_load_k_u4(kf, &rad_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, aqf, kf);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = idx_lo[c], ih = idx_hi[c];
            ref_m_lo = fmaxf(ref_m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
            ref_m_hi = fmaxf(ref_m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
        }
        ref_m_lo = fmaxf(ref_m_lo, __shfl_xor_sync(0xffffffffu, ref_m_lo, 2)) * attn_scale;
        ref_m_hi = fmaxf(ref_m_hi, __shfl_xor_sync(0xffffffffu, ref_m_hi, 2)) * attn_scale;
    }
    __syncthreads();

    // 2. Score all distant pages [1 .. actual_pages - 33]
    const int dist_end  = actual_pages - 32;
    const int dist_n    = max(0, dist_end - 1);
    const int num_tiles = (dist_n + 31) >> 5;
    const int t0        = (num_tiles * split) / num_splits;
    const int t1        = (num_tiles * (split + 1)) / num_splits;
    float* score_base   = page_scores_out + static_cast<std::int64_t>(g_idx) * max_pages_stride;

    for (int t = t0; t < t1; ++t) {
        const int pg_base  = 1 + t * 32;
        const int pg_valid = min(32, dist_end - pg_base);
        load_box_tile([&](int r) { return pg_base + r; }, pg_valid);
        if (tid < 32) { s_pg_max[tid] = -1.0e30f; }
        __syncthreads();

        if (warp * 2 < grp_w) {
            float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 qf[4], aqf[4], kf[4];
                volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
                aqf[0] = fast_habs2(qf[0]); aqf[1] = fast_habs2(qf[1]);
                aqf[2] = fast_habs2(qf[2]); aqf[3] = fast_habs2(qf[3]);
                volta_load_k_u4(kf, &mid_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
                volta_load_k_u4(kf, &rad_smem[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, aqf, kf);
                volta_load_k_u4(kf, &mid_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
                volta_load_k_u4(kf, &rad_smem[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, aqf, kf);
                volta_load_k_u4(kf, &mid_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
                volta_load_k_u4(kf, &rad_smem[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, aqf, kf);
                volta_load_k_u4(kf, &mid_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
                volta_load_k_u4(kf, &rad_smem[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, aqf, kf);
            }
            auto reduce_and_emit = [&](const float (&db)[8], int b_off) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = b_off + cols[c];
                    float v       = -1.0e30f;
                    if (tok_ok && col < pg_valid) {
                        const float vlo = db[idx_lo[c]] * attn_scale - ref_m_lo;
                        const float vhi = db[idx_hi[c]] * attn_scale - ref_m_hi;
                        v               = fmaxf(vlo, vhi);
                    }
                    // Reduce across the 16 lanes sharing identical (lane & 2) => identical `col`!
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
                    if ((lane & ~2) == 0 && col < pg_valid) { atomic_max_f32(&s_pg_max[col], v); }
                }
            };
            reduce_and_emit(d0, 0);
            reduce_and_emit(d1, 8);
            reduce_and_emit(d2, 16);
            reduce_and_emit(d3, 24);
        }
        __syncthreads();

        if (tid < pg_valid) { score_base[pg_base + tid] = s_pg_max[tid]; }
        __syncthreads();
    }
}

// Stage 1B: O(N) 256-bin SMEM Histogram Top-K Page Selection (~15 us/layer at 1M!)
__global__ void gqa16_box_select_topk_kernel(
    const std::int32_t* __restrict__ positions, int num_tokens, int tokens_per_group,
    int budget_pages, int max_pages_stride, const float* __restrict__ page_scores,
    std::int32_t* __restrict__ active_pages_out, std::int32_t* __restrict__ active_count_out) {
    __shared__ float s_mn[8];
    __shared__ float s_mx[8];
    __shared__ int s_hist[256];
    __shared__ int s_cut_bin;
    __shared__ int s_need_tie;
    __shared__ int s_out_idx;

    const int kv_head  = static_cast<int>(blockIdx.y);
    const int grp      = static_cast<int>(blockIdx.z);
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int grp_tok0 = grp * tokens_per_group;
    const int grp_w    = min(tokens_per_group, num_tokens - grp_tok0);
    if (grp_w <= 0) { return; }

    const int pos_hi       = positions[grp_tok0 + grp_w - 1];
    const int actual_pages = (pos_hi + 64) >> 6;
    const int g_idx        = grp * kKvHeads + kv_head;
    if (actual_pages <= budget_pages) {
        if (tid == 0) { active_count_out[g_idx] = -1; }
        return;
    }

    const int dist_begin = 1;
    const int dist_end   = actual_pages - 32;
    const int want_dist  = max(0, budget_pages - 33);
    const float* scores  = page_scores + static_cast<std::int64_t>(g_idx) * max_pages_stride;
    std::int32_t* out_p  = active_pages_out + static_cast<std::int64_t>(g_idx) * budget_pages;

    // 1. Find min/max score over distant pages
    float lmn = 1.0e30f, lmx = -1.0e30f;
    for (int p = dist_begin + tid; p < dist_end; p += 256) {
        const float v = scores[p];
        lmn           = fminf(lmn, v);
        lmx           = fmaxf(lmx, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmn = fminf(lmn, __shfl_xor_sync(0xffffffffu, lmn, off));
        lmx = fmaxf(lmx, __shfl_xor_sync(0xffffffffu, lmx, off));
    }
    if (lane == 0) {
        s_mn[warp] = lmn;
        s_mx[warp] = lmx;
    }
    s_hist[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        float gmn = s_mn[0], gmx = s_mx[0];
        for (int w = 1; w < 8; ++w) {
            gmn = fminf(gmn, s_mn[w]);
            gmx = fmaxf(gmx, s_mx[w]);
        }
        s_mn[0] = gmn;
        s_mx[0] = (gmx > gmn + 1.0e-6f) ? gmx : (gmn + 1.0f);
    }
    __syncthreads();

    const float gmn      = s_mn[0];
    const float inv_span = 255.0f / (s_mx[0] - gmn);

    // 2. Build 256-bin histogram
    for (int p = dist_begin + tid; p < dist_end; p += 256) {
        int b = static_cast<int>((scores[p] - gmn) * inv_span);
        b     = max(0, min(255, b));
        atomicAdd(&s_hist[b], 1);
    }
    __syncthreads();

    // 3. Find exact cutoff bin
    if (tid == 0) {
        int above = 0;
        int cut   = 0;
        for (int b = 255; b >= 0; --b) {
            if (above + s_hist[b] >= want_dist) {
                cut = b;
                break;
            }
            above += s_hist[b];
        }
        s_cut_bin  = cut;
        s_need_tie = max(0, want_dist - above);
        s_out_idx  = 33;
    }
    // Always emit Sink (page 0) + LocalTail (last 32 pages) at indices 0..32!
    if (tid == 0) {
        out_p[0] = 0;
    } else if (tid >= 1 && tid <= 32) {
        out_p[tid] = dist_end + (tid - 1);
    }
    __syncthreads();

    const int cut_bin = s_cut_bin;
    // 4. Emit all strictly-above-cut pages first
    for (int p = dist_begin + tid; p < dist_end; p += 256) {
        int b = static_cast<int>((scores[p] - gmn) * inv_span);
        b     = max(0, min(255, b));
        if (b > cut_bin) {
            const int idx = atomicAdd(&s_out_idx, 1);
            if (idx < budget_pages) { out_p[idx] = p; }
        }
    }
    __syncthreads();

    // 5. Fill remaining tie slots from cut_bin
    for (int p = dist_begin + tid; p < dist_end; p += 256) {
        int b = static_cast<int>((scores[p] - gmn) * inv_span);
        b     = max(0, min(255, b));
        if (b == cut_bin) {
            if (atomicSub(&s_need_tie, 1) > 0) {
                const int idx = atomicAdd(&s_out_idx, 1);
                if (idx < budget_pages) { out_p[idx] = p; }
            }
        }
    }
    __syncthreads();

    if (tid == 0) { active_count_out[g_idx] = min(budget_pages, s_out_idx); }
}

// Stage 2: Unified 8-Warp Double-Buffered Split-K Bc=64 (2x32) PRMT Volta HMMA Shared-KV Kernel!
// Supports Sliding FP16 Ring, Full FP16 / INT8 / K8V4, contiguous OR paged CoW Radix,
// unscreened dense OR Stage-1 active_pages list, and W=1..8 shared-KV tokens per group!
__global__ void __launch_bounds__(256, 1)
gqa16_decode_splitk_hmma_v3_shared_kv_kernel(
    const half* __restrict__ q, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ slot_ids, int num_tokens, int tokens_per_group,
    int sliding_window, float attn_scale, int num_splits, const half* __restrict__ s_k_pool,
    const half* __restrict__ s_v_pool, int s_cap, std::int64_t s_slot_stride, int full_kv_mode,
    const std::int32_t* __restrict__ f_block_tables, int f_pool_pages,
    const half* __restrict__ f_k_f16, const half* __restrict__ f_v_f16,
    const std::int8_t* __restrict__ f_k_i8, const std::int8_t* __restrict__ f_v_i8,
    const half* __restrict__ f_k_scale, const half* __restrict__ f_v_scale,
    const std::int32_t* __restrict__ active_pages, const std::int32_t* __restrict__ active_count,
    int budget_pages, half* __restrict__ split_o, float* __restrict__ split_m,
    float* __restrict__ split_l) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto (*q_smem)[kSmemStride16H2] = reinterpret_cast<half2 (*)[kSmemStride16H2]>(smem_raw);
    auto (*k_smem)[kSmemStride16H2] = q_smem + 128; // 64 rows (32 per half-CTA)
    auto (*v_smem)[kSmemStride16H2] = k_smem + 64;  // 64 rows (32 per half-CTA)

    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int grp     = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;  // 0..7
    const int lane    = tid & 31;
    const int half_id = warp >> 2; // 0 or 1
    const int sub_w   = warp & 3;  // 0..3 -> token pair within group

    const int grp_tok0 = grp * tokens_per_group;
    const int grp_w    = min(tokens_per_group, num_tokens - grp_tok0);
    if (grp_w <= 0) { return; }

    const int slot = (slot_ids != nullptr) ? slot_ids[grp_tok0] : 0;
    const half* s_k_ring =
        (s_k_pool != nullptr) ? (s_k_pool + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;
    const half* s_v_ring =
        (s_v_pool != nullptr) ? (s_v_pool + static_cast<std::int64_t>(slot) * s_slot_stride) : nullptr;
    const std::int32_t* f_bt =
        (f_block_tables != nullptr && f_pool_pages > 0)
            ? (f_block_tables + static_cast<std::int64_t>(slot) * f_pool_pages)
            : f_block_tables;

    const int pos_lo   = positions[grp_tok0];
    const int pos_hi   = positions[grp_tok0 + grp_w - 1];
    const int kv_begin = (sliding_window > 0) ? max(0, pos_lo - sliding_window + 1) : 0;
    const int kv_end   = pos_hi + 1;

    const int g_idx     = grp * kKvHeads + kv_head;
    const int act_cnt   = (sliding_window == 0 && active_count != nullptr) ? active_count[g_idx] : -1;
    const bool use_list = (act_cnt > 0);
    const std::int32_t* my_list =
        use_list ? (active_pages + static_cast<std::int64_t>(g_idx) * budget_pages) : nullptr;
    const int num_tiles =
        use_list ? act_cnt
                 : ((sliding_window > 0) ? ((max(0, kv_end - kv_begin) + 63) >> 6)
                                         : ((kv_end + 63) >> 6));

    const int p0 = (num_tiles * split) / num_splits;
    const int p1 = (num_tiles * (split + 1)) / num_splits;

    const int tok_local = lane >> 4;
    const int qh_local  = lane & 15;
    const int tok_in_g  = sub_w * 2 + tok_local;
    const int tok       = grp_tok0 + tok_in_g;
    const int q_head    = kv_head * kGqaGroup + qh_local;

    if (p0 >= p1) {
        if (tok_in_g < grp_w) {
            const int out_s = split * 2 + half_id;
            const std::int64_t oslot =
                (static_cast<std::int64_t>(tok) * kQHeads + q_head) * (num_splits * 2) + out_s;
            split_m[oslot] = -1.0e30f;
            split_l[oslot] = 0.0f;
        }
        return;
    }

    // Cooperative LDG.128 load of q_smem[128][68] (only 8 uint4s/thread!)
    {
        const int c8   = tid & 15;
        const int r0   = tid >> 4;
        const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r    = r0 + p * 16;
            const int r_t  = r >> 4;
            const int r_qh = kv_head * kGqaGroup + (r & 15);
            uint4 v        = zv;
            if (r_t < grp_w) {
                v = __ldg(reinterpret_cast<const uint4*>(
                              q + (static_cast<std::int64_t>(grp_tok0 + r_t) * kQHeads + r_qh) *
                                      kHeadDim) +
                          c8);
            }
            *reinterpret_cast<uint4*>(&q_smem[r][c8 * 4]) = v;
        }
    }

    auto resolve_tile = [&](int idx, int& logical_base, int& phys_base, int& h_valid) {
        if (sliding_window > 0) {
            const int t_base = kv_begin + idx * 64;
            const int t_len  = min(64, max(0, kv_end - t_base));
            logical_base     = t_base + half_id * 32;
            phys_base        = logical_base;
            h_valid          = max(0, min(32, t_len - half_id * 32));
        } else {
            const int lpg  = use_list ? my_list[idx] : idx;
            const int ppg  = resolve_kv_phys_page(lpg, f_bt);
            const int t_l0 = lpg << 6;
            const int t_len = min(64, max(0, kv_end - t_l0));
            logical_base   = t_l0 + half_id * 32;
            phys_base      = (ppg << 6) + half_id * 32;
            h_valid        = max(0, min(32, t_len - half_id * 32));
        }
    };

    const bool is_k_fp16   = (s_k_ring != nullptr) || (full_kv_mode == 0);
    const bool is_v_fp16   = (s_v_ring != nullptr) || (full_kv_mode == 0);
    const bool is_k8v4_v   = (s_v_ring == nullptr) && (full_kv_mode == 2);
    half2 (*my_k)[kSmemStride16H2] = k_smem + half_id * 32;
    half2 (*my_v)[kSmemStride16H2] = v_smem + half_id * 32;

    uint2 kw[8], vw[8];
    half ks[8], vs[8];
    int cur_lbase = 0, cur_pbase = 0, cur_valid = 0;
    resolve_tile(p0, cur_lbase, cur_pbase, cur_valid);
    prefetch_8rows_kv_unified(kw, ks, cur_pbase, cur_valid, kv_head, sub_w, lane, s_k_ring, s_cap,
                              full_kv_mode, false, f_k_f16, f_k_i8, f_k_scale);
    store_8rows_kv_unified(my_k, kw, ks, sub_w, lane, is_k_fp16, false);
    __syncthreads();

    const half2 z = __float2half2_rn(0.0f);
    half2 o_reg[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_reg[dt][0] = z; o_reg[dt][1] = z; o_reg[dt][2] = z; o_reg[dt][3] = z;
    }
    float my_m = -1.0e30f;
    float my_l = 0.0f;

    const int my_pos    = (tok_in_g < grp_w) ? positions[tok] : -1;
    const int my_min_kv = (tok_in_g < grp_w)
                              ? ((sliding_window > 0) ? max(0, my_pos - sliding_window + 1) : 0)
                              : 1;
    const int my_max_kv = (tok_in_g < grp_w) ? my_pos : -1;
    const bool active_w = (sub_w * 2 < grp_w);

    const int col_base   = lane & 2;
    const int cols[4]    = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4]  = {0, 1, 4, 5};
    const int idx_hi[4]  = {2, 3, 6, 7};
    const bool is_hi     = (lane & 2) != 0;
    const float scale_l2 = attn_scale * 1.4426950408889634f;
    const half2* my_q    = &q_smem[sub_w * 32][0];

    for (int idx = p0; idx < p1; ++idx) {
        // 1. Prefetch V[idx] BEFORE QK HMMA!
        prefetch_8rows_kv_unified(vw, vs, cur_pbase, cur_valid, kv_head, sub_w, lane, s_v_ring,
                                  s_cap, full_kv_mode, true, f_v_f16, f_v_i8, f_v_scale);

        half2 pf0[4], pf1[4], pf2[4], pf3[4];
        const bool do_compute = active_w && (cur_valid > 0);
        if (do_compute) {
            // 2. QK HMMA
            float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 qf[4], kf[4];
                volta_load_qp_u4(qf, my_q + dt * 4, kSmemStride16H2);
                volta_load_k_u4(kf, &my_k[0][dt * 4], kSmemStride16H2);  volta_mma_qk(d0, qf, kf);
                volta_load_k_u4(kf, &my_k[8][dt * 4], kSmemStride16H2);  volta_mma_qk(d1, qf, kf);
                volta_load_k_u4(kf, &my_k[16][dt * 4], kSmemStride16H2); volta_mma_qk(d2, qf, kf);
                volta_load_k_u4(kf, &my_k[24][dt * 4], kSmemStride16H2); volta_mma_qk(d3, qf, kf);
            }

            // 3. 32-key online softmax (fast unmasked path when whole 32-key tile is strictly causal!)
            const bool all_unmasked =
                (cur_valid == 32) && (cur_lbase >= my_min_kv) && (cur_lbase + 31 <= my_max_kv);
            float m_lo = -1.0e30f, m_hi = -1.0e30f;
            if (all_unmasked) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int il = idx_lo[c], ih = idx_hi[c];
                    d0[il] *= scale_l2; d0[ih] *= scale_l2;
                    d1[il] *= scale_l2; d1[ih] *= scale_l2;
                    d2[il] *= scale_l2; d2[ih] *= scale_l2;
                    d3[il] *= scale_l2; d3[ih] *= scale_l2;
                    m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                    m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
                }
            } else {
                const int v0 = min(8, cur_valid);
                const int v1 = min(8, max(0, cur_valid - 8));
                const int v2 = min(8, max(0, cur_valid - 16));
                const int v3 = min(8, max(0, cur_valid - 24));
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int il = idx_lo[c], ih = idx_hi[c];
                    const int tp0 = cur_lbase + cols[c];
                    const bool ok0 = (cols[c] < v0) && (tp0 >= my_min_kv) && (tp0 <= my_max_kv);
                    d0[il] = ok0 ? (d0[il] * scale_l2) : -1.0e30f;
                    d0[ih] = ok0 ? (d0[ih] * scale_l2) : -1.0e30f;

                    const int tp1 = cur_lbase + 8 + cols[c];
                    const bool ok1 = (cols[c] < v1) && (tp1 >= my_min_kv) && (tp1 <= my_max_kv);
                    d1[il] = ok1 ? (d1[il] * scale_l2) : -1.0e30f;
                    d1[ih] = ok1 ? (d1[ih] * scale_l2) : -1.0e30f;

                    const int tp2 = cur_lbase + 16 + cols[c];
                    const bool ok2 = (cols[c] < v2) && (tp2 >= my_min_kv) && (tp2 <= my_max_kv);
                    d2[il] = ok2 ? (d2[il] * scale_l2) : -1.0e30f;
                    d2[ih] = ok2 ? (d2[ih] * scale_l2) : -1.0e30f;

                    const int tp3 = cur_lbase + 24 + cols[c];
                    const bool ok3 = (cols[c] < v3) && (tp3 >= my_min_kv) && (tp3 <= my_max_kv);
                    d3[il] = ok3 ? (d3[il] * scale_l2) : -1.0e30f;
                    d3[ih] = ok3 ? (d3[ih] * scale_l2) : -1.0e30f;

                    m_lo = fmaxf(m_lo, fmaxf(fmaxf(d0[il], d1[il]), fmaxf(d2[il], d3[il])));
                    m_hi = fmaxf(m_hi, fmaxf(fmaxf(d0[ih], d1[ih]), fmaxf(d2[ih], d3[ih])));
                }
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

            volta_softmax_to_half2(pf0, d0);
            volta_softmax_to_half2(pf1, d1);
            volta_softmax_to_half2(pf2, d2);
            volta_softmax_to_half2(pf3, d3);
        }

        store_8rows_kv_unified(my_v, vw, vs, sub_w, lane, is_v_fp16, is_k8v4_v);
        __syncthreads();

        // 4. Prefetch K[idx+1] BEFORE PV HMMA!
        int nxt_lbase = 0, nxt_pbase = 0, nxt_valid = 0;
        if (idx + 1 < p1) {
            resolve_tile(idx + 1, nxt_lbase, nxt_pbase, nxt_valid);
            prefetch_8rows_kv_unified(kw, ks, nxt_pbase, nxt_valid, kv_head, sub_w, lane, s_k_ring,
                                      s_cap, full_kv_mode, false, f_k_f16, f_k_i8, f_k_scale);
        }

        // 5. PV HMMA
        if (do_compute) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 vf[4];
                volta_load_v(vf, &my_v[0][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf0, vf);
                volta_load_v(vf, &my_v[8][dt * 4], kSmemStride16H2);  volta_mma_pv(o_reg[dt], pf1, vf);
                volta_load_v(vf, &my_v[16][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf2, vf);
                volta_load_v(vf, &my_v[24][dt * 4], kSmemStride16H2); volta_mma_pv(o_reg[dt], pf3, vf);
            }
        }

        if (idx + 1 < p1) {
            store_8rows_kv_unified(my_k, kw, ks, sub_w, lane, is_k_fp16, false);
            cur_lbase = nxt_lbase;
            cur_pbase = nxt_pbase;
            cur_valid = nxt_valid;
            __syncthreads();
        }
    }

    if (tok_in_g < grp_w) {
        const int out_s = split * 2 + half_id;
        const std::int64_t oslot =
            (static_cast<std::int64_t>(tok) * kQHeads + q_head) * (num_splits * 2) + out_s;
        // Convert my_m from log2 domain back to natural log domain for merge kernel!
        split_m[oslot] = (my_m > -1.0e29f) ? (my_m * 0.6931471805599453f) : -1.0e30f;
        split_l[oslot] = my_l;
        auto* dst_u4   = reinterpret_cast<uint4*>(split_o + oslot * kHeadDim);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst_u4[dt] = *reinterpret_cast<const uint4*>(&o_reg[dt][0]);
        }
    }
}

int& decode_budget_storage() noexcept {
    static int cached = -2;
    return cached;
}

float& screen_radius_storage() noexcept {
    static float w = -1.0f;
    if (w < 0.0f) {
        const char* e = std::getenv("NINFER_MUSE_SCREEN_RADIUS");
        w             = (e != nullptr) ? std::max(0.0f, static_cast<float>(std::atof(e))) : 1.0f;
    }
    return w;
}

// Decode/verify page-screening budget. -1 = auto (context-dependent, below), 0 = dense,
// >0 = fixed number of 64-token pages. NINFER_MUSE_DECODE_EXACT_PAGES overrides ("auto" or N).
int decode_exact_page_budget_impl() noexcept {
    int& cached = decode_budget_storage();
    if (cached == -2) {
        cached = -1;
        if (const char* env = std::getenv("NINFER_MUSE_DECODE_EXACT_PAGES")) {
            if (std::strcmp(env, "auto") != 0) {
                const int v = std::atoi(env);
                cached      = (v <= 0) ? 0 : std::max(64, v);
            }
        }
    }
    return cached;
}

// Auto policy, measured 2026-12-20 (KLD vs dense decode on real long text): 1024 pages is
// near-lossless up to ~256K (KLD 4e-4 at 131K) but loses quality beyond (KLD 0.05 at 512K);
// a larger budget above 256K restores it at a bounded decode cost.
constexpr int kAutoBudgetBase      = 1024;
constexpr int kAutoBudgetLongPages = 4096;  // contexts above this many pages (256K tokens) ...
constexpr int kAutoBudgetLong      = 2048;  // ... keep this many exact pages
int effective_page_budget(int configured, int max_pages) noexcept {
    if (configured >= 0) { return configured; }
    return (max_pages > kAutoBudgetLongPages) ? kAutoBudgetLong : kAutoBudgetBase;
}

void launch_decode_splitk_hmma_v3_unified(
    const half* q, const half* qkvg, int num_tokens, const std::int32_t* positions,
    const std::int32_t* slot_ids, int tokens_per_group, int max_kv_len, int sliding_window,
    float attn_scale, const half* s_k, const half* s_v, int s_cap, std::int64_t s_stride,
    int kv_mode, const std::int32_t* f_bt, int f_pool_pages, const half* f_k16, const half* f_v16,
    const std::int8_t* f_k8, const std::int8_t* f_v8, const half* f_ks, const half* f_vs,
    const half* k_bmin, const half* k_bmax, half* attn_out_scaled, float* inv_sx, void* workspace,
    std::size_t workspace_bytes, cudaStream_t stream) {
    constexpr int kStage2Smem = (128 + 64 + 64) * kSmemStride16H2 * static_cast<int>(sizeof(half2));
    constexpr int kStage1Smem = (128 + 32 + 32) * kSmemStride16H2 * static_cast<int>(sizeof(half2));
    static bool s_carveout    = false;
    if (!s_carveout) {
        cudaFuncSetAttribute(gqa16_decode_splitk_hmma_v3_shared_kv_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_decode_splitk_hmma_v3_shared_kv_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kStage2Smem);
        cudaFuncSetAttribute(gqa16_box_score_hmma_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_box_score_hmma_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kStage1Smem);
        s_carveout = true;
    }

    const int eff_tpg    = std::max(1, std::min(8, tokens_per_group));
    const int num_groups = (num_tokens + eff_tpg - 1) / eff_tpg;
    const int max_pages  = std::max(1, (max_kv_len + 63) / 64);

    const int budget_pages = effective_page_budget(decode_exact_page_budget_impl(), max_pages);
    const bool use_screen =
        (sliding_window == 0) && (budget_pages > 0) && (k_bmin != nullptr) &&
        (k_bmax != nullptr) && (max_pages > budget_pages);

    const int eff_tiles = use_screen ? budget_pages : max_pages;
    const int target_ctas = (eff_tiles >= 512) ? 160 : 80;
    // Minimum 64-key pages per split: short contexts otherwise get ~1-2 pages per CTA, where the
    // per-CTA fixed cost dominates and the merge reads 2x num_splits partials per head.
    static const int kMinPagesPerSplit = [] {
        const char* e = std::getenv("NINFER_MUSE_DECODE_MIN_SPLIT_PAGES");
        return (e != nullptr) ? std::max(1, std::atoi(e)) : 1;
    }();
    const int num_splits = std::max(
        1, std::min({eff_tiles / kMinPagesPerSplit, eff_tiles,
                     std::min(80, std::max(1, target_ctas / (kKvHeads * num_groups)))}));
    const int out_splits = num_splits * 2;

    const std::size_t slots =
        static_cast<std::size_t>(num_tokens) * kQHeads * static_cast<std::size_t>(out_splits);
    const std::size_t o_bytes  = (slots * kHeadDim * sizeof(half) + 255ULL) & ~255ULL;
    const std::size_t ml_bytes = (slots * 2 * sizeof(float) + 255ULL) & ~255ULL;
    std::size_t need           = o_bytes + ml_bytes;

    std::size_t score_bytes = 0;
    std::size_t list_bytes  = 0;
    std::size_t cnt_bytes   = 0;
    if (use_screen) {
        const std::size_t g2 = static_cast<std::size_t>(num_groups) * kKvHeads;
        score_bytes = (g2 * static_cast<std::size_t>(max_pages) * sizeof(float) + 255ULL) & ~255ULL;
        list_bytes =
            (g2 * static_cast<std::size_t>(budget_pages) * sizeof(std::int32_t) + 255ULL) & ~255ULL;
        cnt_bytes = (g2 * sizeof(std::int32_t) + 255ULL) & ~255ULL;
        need += score_bytes + list_bytes + cnt_bytes;
    }
    if (need > workspace_bytes) {
        throw std::runtime_error("launch_decode_splitk_hmma_v3_unified: workspace too small");
    }

    auto* wb      = static_cast<std::uint8_t*>(workspace);
    auto* split_o = reinterpret_cast<half*>(wb);
    auto* split_m = reinterpret_cast<float*>(wb + o_bytes);
    auto* split_l = split_m + slots;

    std::int32_t* active_pages = nullptr;
    std::int32_t* active_count = nullptr;
    if (use_screen) {
        auto* page_scores = reinterpret_cast<float*>(wb + o_bytes + ml_bytes);
        active_pages      = reinterpret_cast<std::int32_t*>(wb + o_bytes + ml_bytes + score_bytes);
        active_count =
            reinterpret_cast<std::int32_t*>(wb + o_bytes + ml_bytes + score_bytes + list_bytes);
        const int score_splits = std::max(1, std::min(40, std::max(1, 80 / (kKvHeads * num_groups))));
        dim3 sgrid(static_cast<unsigned>(score_splits), static_cast<unsigned>(kKvHeads),
                   static_cast<unsigned>(num_groups));
        gqa16_box_score_hmma_kernel<<<sgrid, 128, kStage1Smem, stream>>>(
            q, positions, slot_ids, num_tokens, eff_tpg, attn_scale, score_splits, f_bt,
            f_pool_pages, k_bmin, k_bmax, budget_pages, max_pages, page_scores, active_count,
            screen_radius_storage());
        CUDA_CHECK(cudaGetLastError());

        dim3 kgrid(1u, static_cast<unsigned>(kKvHeads), static_cast<unsigned>(num_groups));
        gqa16_box_select_topk_kernel<<<kgrid, 256, 0, stream>>>(
            positions, num_tokens, eff_tpg, budget_pages, max_pages, page_scores, active_pages,
            active_count);
        CUDA_CHECK(cudaGetLastError());
    }

    dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(kKvHeads),
              static_cast<unsigned>(num_groups));
    gqa16_decode_splitk_hmma_v3_shared_kv_kernel<<<grid, 256, kStage2Smem, stream>>>(
        q, positions, slot_ids, num_tokens, eff_tpg, sliding_window, attn_scale, num_splits, s_k,
        s_v, s_cap, s_stride, kv_mode, f_bt, f_pool_pages, f_k16, f_v16, f_k8, f_v8, f_ks, f_vs,
        active_pages, active_count, budget_pages, split_o, split_m, split_l);
    CUDA_CHECK(cudaGetLastError());

    // Two-stage merge (all SMs busy; bit-identical to the fused per-token kernel) when the
    // workspace has room for the FP32 head outputs.
    const std::size_t of_bytes = (static_cast<std::size_t>(num_tokens) * kQHeads * kHeadDim *
                                      sizeof(float) + 255ULL) & ~255ULL;
    const std::size_t am_bytes =
        (static_cast<std::size_t>(num_tokens) * kQHeads * sizeof(float) + 255ULL) & ~255ULL;
    if (need + of_bytes + am_bytes <= workspace_bytes) {
        auto* o_f32     = reinterpret_cast<float*>(wb + need);
        auto* head_amax = reinterpret_cast<float*>(wb + need + of_bytes);
        gqa16_decode_merge_heads_kernel<<<dim3(static_cast<unsigned>(num_tokens), kQHeads / 2), 64, 0,
                                          stream>>>(split_o, split_m, split_l, qkvg, out_splits,
                                                    o_f32, head_amax);
        gqa16_decode_prescale_kernel<<<static_cast<unsigned>(num_tokens), 1024, 0, stream>>>(
            o_f32, head_amax, attn_out_scaled, inv_sx);
    } else {
        gqa16_decode_merge_gate_prescale_fast_kernel<<<static_cast<unsigned>(num_tokens), 1024, 0,
                                                       stream>>>(
            split_o, split_m, split_l, qkvg, out_splits, attn_out_scaled, inv_sx);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

} // namespace

static float& exact_skip_storage() {
    static float v = [] {
        const char* e = std::getenv("NINFER_MUSE_EXACT_SKIP");
        return (e != nullptr) ? static_cast<float>(std::atof(e)) : 1000.0f; // 0 = the older FP16-sum kernel
    }();
    return v;
}
static unsigned long long*& exact_stats_storage() {
    static unsigned long long* p = nullptr;
    return p;
}

// Exact prefill skips the values of tiles below 2^-bits of the best match (0 = off, read everything).
void set_exact_skip(float bits) noexcept { exact_skip_storage() = std::max(0.0f, bits); }

// Warp-tiles: total, read, within 2^-16, 2^-12, 2^-8 of the best match, and block-tiles whose values were loaded.
// The first call turns counting on; every call resets the counters.
void exact_skip_stats(unsigned long long out[6]) {
    auto*& p = exact_stats_storage();
    if (p == nullptr) { CUDA_CHECK(cudaMalloc(&p, 6 * sizeof(unsigned long long))); CUDA_CHECK(cudaMemset(p, 0, 48)); }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out, p, 48, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(p, 0, 48));
}

void gqa16_attention_gated_prescale(const half* q, const half* qkvg, int num_tokens,
                                    const std::int32_t* positions, int max_kv_len,
                                    int sliding_window, float attn_scale,
                                    const SlidingKvLayer* sliding_kv, const FullKvLayer* full_kv,
                                    half* attn_out_scaled, float* inv_sx, void* workspace,
                                    std::size_t workspace_bytes, cudaStream_t stream,
                                    bool enable_exact_prune) {
    const half* s_k                   = sliding_kv ? sliding_kv->k_ring : nullptr;
    const half* s_v                   = sliding_kv ? sliding_kv->v_ring : nullptr;
    const int s_mask                  = sliding_kv ? (sliding_kv->capacity - 1) : 0;
    const int kv_mode                 = full_kv ? static_cast<int>(full_kv->dtype) : 0;
    const std::int32_t* f_bt          = full_kv ? full_kv->block_table : nullptr;
    const half* f_k16                 = full_kv ? full_kv->k_f16 : nullptr;
    const half* f_v16                 = full_kv ? full_kv->v_f16 : nullptr;
    const std::int8_t* f_k8           = full_kv ? full_kv->k_i8 : nullptr;
    const std::int8_t* f_v8           = full_kv ? full_kv->v_i8 : nullptr;
    const half* f_ks                  = full_kv ? full_kv->k_scale : nullptr;
    const half* f_vs                  = full_kv ? full_kv->v_scale : nullptr;
    const half* k_bmin                = (enable_exact_prune && full_kv) ? full_kv->k_box_min : nullptr;
    const half* k_bmax                = (enable_exact_prune && full_kv) ? full_kv->k_box_max : nullptr;

    if (num_tokens <= 16) {
        if (max_kv_len <= 128) {
            gqa16_decode_singlepass_gated_prescale_kernel<<<num_tokens, 256, 0, stream>>>(
                q, qkvg, positions, sliding_window, attn_scale, s_k, s_v, s_mask, kv_mode, f_bt,
                f_k16, f_v16, f_k8, f_v8, f_ks, f_vs, attn_out_scaled, inv_sx);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        const int s_cap = sliding_kv ? sliding_kv->capacity : 0;
        launch_decode_splitk_hmma_v3_unified(
            q, qkvg, num_tokens, positions, nullptr, std::min(8, num_tokens), max_kv_len,
            sliding_window, attn_scale, s_k, s_v, s_cap, 0, kv_mode, f_bt, 0, f_k16, f_v16, f_k8,
            f_v8, f_ks, f_vs, k_bmin, k_bmax, attn_out_scaled, inv_sx, workspace, workspace_bytes,
            stream);
        return;
    }

    // Prefill path (T > 16): High-Occupancy 16B-aligned LDS.128 Volta HMMA FlashAttention-2 V2/V3!
    // Pre-dequantize INT8/K8V4 full KV ONCE into planar FP16 in workspace_buf so all CTAs read pure LDG.128!
    constexpr int kV3SmemBytes = (256 + 32 + 32) * kSmemStride16H2 * static_cast<int>(sizeof(half2));
    static bool s_carveout_set = false;
    if (!s_carveout_set) {
        cudaFuncSetAttribute(gqa16_prefill_hmma_v2_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_prefill_hmma_v3_8w_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_prefill_hmma_v3_8w_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kV3SmemBytes);
        cudaFuncSetAttribute(gqa16_prefill_hmma_skip_kernel<false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_prefill_hmma_skip_kernel<true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(gqa16_prefill_hmma_skip_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kV3SmemBytes);
        cudaFuncSetAttribute(gqa16_prefill_hmma_skip_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kV3SmemBytes);
        s_carveout_set = true;
    }

    if (sliding_window == 0 && kv_mode == 1 && num_tokens >= 128 && exact_skip_storage() > 0.0f) {
        dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16), static_cast<unsigned>(kKvHeads), 1u);
        gqa16_prefill_hmma_skip_kernel<true><<<grid, 256, kV3SmemBytes, stream>>>(
            q, qkvg, positions, num_tokens, 0, attn_scale, nullptr, nullptr, 0, nullptr, nullptr, 0, 0,
            attn_out_scaled, inv_sx, exact_skip_storage(), exact_stats_storage(), f_bt, f_k8, f_v8, f_ks, f_vs);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    half* k_planar      = nullptr;
    half* v_planar      = nullptr;
    int planar_base     = 0;
    int planar_stride   = 0;
    if (sliding_window == 0 && max_kv_len > 0 && (kv_mode >= 1 || (f_k16 != nullptr && exact_skip_storage() > 0.0f))) {
        const std::size_t one_plane =
            static_cast<std::size_t>(kKvHeads) * static_cast<std::size_t>(max_kv_len) * kHeadDim * sizeof(half);
        const std::size_t aligned_one = (one_plane + 255ULL) & ~255ULL;
        if (aligned_one * 2 <= workspace_bytes) {
            k_planar      = static_cast<half*>(workspace);
            v_planar      = reinterpret_cast<half*>(static_cast<std::uint8_t*>(workspace) + aligned_one);
            planar_base   = 0;
            planar_stride = max_kv_len;
            dequant_full_kv_i8_to_planar_f16_kernel<<<dim3(static_cast<unsigned>(max_kv_len), 2u),
                                                      32, 0, stream>>>(
                kv_mode, f_bt, f_k8, f_v8, f_ks, f_vs, 0, max_kv_len, k_planar, v_planar, f_k16, f_v16);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    if (num_tokens >= 128 && (s_k != nullptr || k_planar != nullptr)) {
        dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16), static_cast<unsigned>(kKvHeads), 1u);
        if (sliding_window == 0 && k_planar != nullptr && exact_skip_storage() > 0.0f) {
            gqa16_prefill_hmma_skip_kernel<false><<<grid, 256, kV3SmemBytes, stream>>>(
                q, qkvg, positions, num_tokens, sliding_window, attn_scale, s_k, s_v, s_mask, k_planar,
                v_planar, planar_base, planar_stride, attn_out_scaled, inv_sx, exact_skip_storage(),
                exact_stats_storage(), nullptr, nullptr, nullptr, nullptr, nullptr);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        gqa16_prefill_hmma_v3_8w_kernel<<<grid, 256, kV3SmemBytes, stream>>>(
            q, qkvg, positions, num_tokens, sliding_window, attn_scale, s_k, s_v, s_mask, k_planar,
            v_planar, planar_base, planar_stride, attn_out_scaled, inv_sx);
    } else {
        dim3 grid(static_cast<unsigned>((num_tokens + 7) / 8), static_cast<unsigned>(kKvHeads), 1u);
        gqa16_prefill_hmma_v2_kernel<<<grid, 128, 0, stream>>>(
            q, qkvg, positions, num_tokens, sliding_window, attn_scale, s_k, s_v, s_mask, k_planar,
            v_planar, planar_base, planar_stride, kv_mode, f_bt, f_k16, f_v16, f_k8, f_v8, f_ks,
            f_vs, attn_out_scaled, inv_sx);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa16_attention_batched_paged_gated_prescale(
    const half* q, const half* qkvg, int num_tokens, const std::int32_t* positions,
    const std::int32_t* slot_ids, int max_kv_len, int sliding_window, float attn_scale,
    const SlidingKvPool* sliding_pool, const FullKvLayer* full_kv,
    const std::int32_t* block_tables, int pool_pages, half* attn_out_scaled, float* inv_sx,
    void* workspace, std::size_t workspace_bytes, cudaStream_t stream, bool enable_exact_prune,
    int tokens_per_slot) {
    const half* s_k             = sliding_pool ? sliding_pool->k_rings : nullptr;
    const half* s_v             = sliding_pool ? sliding_pool->v_rings : nullptr;
    const int s_cap             = sliding_pool ? sliding_pool->capacity : 0;
    const std::int64_t s_stride = sliding_pool ? (static_cast<std::int64_t>(sliding_pool->capacity) * 256) : 0;
    const int kv_mode           = full_kv ? static_cast<int>(full_kv->dtype) : 0;
    const half* f_k16           = full_kv ? full_kv->k_f16 : nullptr;
    const half* f_v16           = full_kv ? full_kv->v_f16 : nullptr;
    const std::int8_t* f_k8     = full_kv ? full_kv->k_i8 : nullptr;
    const std::int8_t* f_v8     = full_kv ? full_kv->v_i8 : nullptr;
    const half* f_ks            = full_kv ? full_kv->k_scale : nullptr;
    const half* f_vs            = full_kv ? full_kv->v_scale : nullptr;
    const half* k_bmin          = (enable_exact_prune && full_kv) ? full_kv->k_box_min : nullptr;
    const half* k_bmax          = (enable_exact_prune && full_kv) ? full_kv->k_box_max : nullptr;

    launch_decode_splitk_hmma_v3_unified(
        q, qkvg, num_tokens, positions, slot_ids, std::max(1, std::min(8, tokens_per_slot)),
        max_kv_len, sliding_window, attn_scale, s_k, s_v, s_cap, s_stride, kv_mode, block_tables,
        pool_pages, f_k16, f_v16, f_k8, f_v8, f_ks, f_vs, k_bmin, k_bmax, attn_out_scaled, inv_sx,
        workspace, workspace_bytes, stream);
}

int decode_exact_page_budget() noexcept { return decode_exact_page_budget_impl(); }

// Page-ranking radius weight: 1 = box upper bound (default), 0 = box-centre score only.
void set_decode_screen_radius(float w) noexcept { screen_radius_storage() = std::max(0.0f, w); }

// Runtime override (pages; 0 = dense). Callers must drop captured decode graphs afterwards.
void set_decode_exact_page_budget(int pages) noexcept {
    decode_budget_storage() = (pages < 0) ? -1 : ((pages == 0) ? 0 : std::max(64, pages));
}

} // namespace ninfer::ops::muse_glimmer
