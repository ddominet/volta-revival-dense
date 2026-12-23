#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstddef>

namespace ninfer::ops::muse_glimmer {

struct Nvfp4Matrix {
    const std::uint8_t* codes  = nullptr; // QPN prepacked: [N/32][K/16][32] x 8B
    const std::uint8_t* scales = nullptr; // QPN prepacked: [N/32][K/16][32] x 1B
    float inv_weight_divisor   = 1.0f;    // 1.0f / weight_divisor
    int n                      = 0;
    int k                      = 0;
    bool prepacked             = false;
};

// Native artifact block_scale_k16_m128x4_v1 embedding matrix (kept native for O(1) row lookup).
struct Nvfp4EmbeddingMatrix {
    const std::uint8_t* codes  = nullptr; // [N, K/2]
    const std::uint8_t* scales = nullptr; // BlockScaleK16M128x4 swizzled
    float inv_weight_divisor   = 1.0f;
    int vocab_rows             = 0;
    int hidden                 = 0;
};

enum class KvCacheDType : std::uint8_t {
    FP16 = 0,
    INT8 = 1, // Per-head-token symmetric INT8 K & V (6.76 KiB/tok across 13 full layers)
    K8V4 = 2, // INT8 K + group-64 symmetric INT4 V (5.03 KiB/tok across 13 full layers)
};

// Sliding-window cyclic ring buffer for one layer (FP16, capacity W_cap >= 2048 + max_drafts).
// Layout: k_ring / v_ring [cap, kv_heads, head_dim] (stride = kv_heads * head_dim = 256 halves).
struct SlidingKvLayer {
    half* k_ring = nullptr;
    half* v_ring = nullptr;
    int capacity = 0;
};

// Full-attention KV cache for one layer (supports contiguous OR 64-tok paged pool; FP16/INT8/K8V4).
// Also stores exact per-64-token FP16 [k_min, k_max] interval boxes for NoPE exact block pruning!
// Box layout: k_box_min / k_box_max [num_phys_pages, kv_heads, head_dim], indexed by PHYSICAL page.
// When `block_table != nullptr`, logical token `pos` maps to physical token:
//   phys_pos = (block_table[pos >> 6] << 6) | (pos & 63).
struct FullKvLayer {
    static constexpr int kPageTokens = 64;
    KvCacheDType dtype               = KvCacheDType::INT8;
    half* k_f16                      = nullptr;
    half* v_f16                      = nullptr;
    std::int8_t* k_i8                = nullptr;
    std::int8_t* v_i8                = nullptr; // INT8: [N, 2, 128]; K8V4: packed 2xINT4 [N, 2, 64]
    half* k_scale                    = nullptr; // [N, 2]
    half* v_scale                    = nullptr; // INT8: [N, 2]; K8V4: [N, 2, 2] (2 groups of 64 dims)
    half* k_box_min                  = nullptr; // [num_phys_pages, 2, 128]
    half* k_box_max                  = nullptr; // [num_phys_pages, 2, 128]
    const std::int32_t* block_table  = nullptr; // optional [max_logical_pages] -> physical page ID
    int max_context                  = 0;
};

// Prepack native BlockScaleK16M128x4V1 NVFP4 weights into Volta QPN layout in-place.
void prepack_nvfp4_qpn_inplace(Nvfp4Matrix& mat, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream);

// 1. Fused NVFP4 token embedding lookup -> weightless RMSNorm (eps=1e-5) -> FP32 residual
//    AND simultaneously computes layer-0 pre-norm (input_norm, eps=1e-5) -> FP16 x_scaled + inv_sx!
void fused_nvfp4_embed_and_prenorm(const std::int32_t* token_ids, int num_tokens,
                                   const Nvfp4EmbeddingMatrix& embed,
                                   const float* layer0_input_norm, float rms_eps,
                                   float* residual_f32, half* x_scaled_f16, float* inv_sx,
                                   cudaStream_t stream);

// 2. Fused Sandwich Norm:
//    r_new = residual + rms_norm(sublayer_out, post_norm, post_eps)
//    x_next = rms_norm(r_new, next_pre_norm, pre_eps)
//    writes r_new -> residual_f32 (in-place) AND dynamic power-of-two pre-scaled x_next -> x_scaled_f16 + inv_sx!
//    With ablate_dir (unit FP32 [hidden]), sublayer_out is first replaced by o - ablate_strength * v * (v . o).
void fused_sandwich_norm_prescale(const half* sublayer_out_f16, float* residual_f32,
                                  const float* post_norm_w, float post_eps,
                                  const float* next_pre_norm_w, float pre_eps,
                                  half* x_scaled_f16, float* inv_sx, int hidden, int num_tokens,
                                  cudaStream_t stream, bool force_prescale = false,
                                  const float* ablate_dir = nullptr, float ablate_strength = 0.0f);

// 3. Fused QK-norm (weightless FP32, eps=1e-5) + optional NeoX RoPE (theta=500000) + KV cache append.
//    Input qkvg is [num_tokens, 8704] (row-major per token: Q[4096], K[256], V[256], G[4096]).
//    Writes normalized/rotated Q to q_out [num_tokens, 32, 128] (FP16), copies G pointer or keeps in qkvg,
//    and writes K, V directly to either SlidingKvLayer or FullKvLayer at positions[t].
void fused_qknorm_rope_kv_append(const half* qkvg, int num_tokens, const std::int32_t* positions,
                                 bool apply_rope, float rope_theta, float rms_eps,
                                 half* q_out, const SlidingKvLayer* sliding_kv,
                                 const FullKvLayer* full_kv, cudaStream_t stream);

// 4. Breakthrough Volta GQA-16 Tensor-Core Attention (32 Q heads / 2 KV heads, head_dim=128)
//    with fused sigmoid output gate (out = attn * sigmoid(G)) and dynamic power-of-two pre-scale for o_proj!
//    gate_src points to qkvg (stride 8704, gate starts at offset 4608 per token).
//    Writes pre-scaled attn_out_scaled [num_tokens, 4096] (FP16) and inv_sx [num_tokens] (FP32).
void gqa16_attention_gated_prescale(const half* q, const half* qkvg, int num_tokens,
                                    const std::int32_t* positions, int max_kv_len,
                                    int sliding_window, float attn_scale,
                                    const SlidingKvLayer* sliding_kv, const FullKvLayer* full_kv,
                                    half* attn_out_scaled, float* inv_sx, void* workspace,
                                    std::size_t workspace_bytes, cudaStream_t stream,
                                    bool enable_exact_prune = true);

// Multi-slot contiguous sliding-window KV pool for batched multi-agent decode (B = 1..8).
// Slot `s` occupies [s * capacity * 256 .. (s+1) * capacity * 256) in k_rings and v_rings.
struct SlidingKvPool {
    half* k_rings = nullptr;
    half* v_rings = nullptr;
    int capacity  = 0;
    int max_slots = 1;
};

// 3b. Batched Multi-Slot QK-Norm + optional NeoX RoPE + Paged KV Append (T = 1..16 tokens across
//     independent slots `slot_ids[t]` at positions `positions[t]`).
void fused_qknorm_rope_batched_paged_kv_append(const half* qkvg, int num_tokens,
                                               const std::int32_t* positions,
                                               const std::int32_t* slot_ids, bool apply_rope,
                                               float rope_theta, float rms_eps, half* q_out,
                                               const SlidingKvPool* sliding_pool,
                                               const FullKvLayer* full_kv,
                                               const std::int32_t* block_tables, int pool_pages,
                                               cudaStream_t stream);

// 4b. Batched Multi-Slot Paged GQA-16 Decode/Verify Attention + Fused Sigmoid Gate + Pow2 Prescale
//     (T = 1..16 tokens across independent slots `slot_ids[t]` at positions `positions[t]`).
//     When `tokens_per_slot > 1` (e.g. Batched DFlash2 W=2..8), every group of `tokens_per_slot`
//     consecutive tokens sharing the same `slot_id` shares ONE KV read!
void gqa16_attention_batched_paged_gated_prescale(
    const half* q, const half* qkvg, int num_tokens, const std::int32_t* positions,
    const std::int32_t* slot_ids, int max_kv_len, int sliding_window, float attn_scale,
    const SlidingKvPool* sliding_pool, const FullKvLayer* full_kv,
    const std::int32_t* block_tables, int pool_pages, half* attn_out_scaled, float* inv_sx,
    void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
    bool enable_exact_prune = true, int tokens_per_slot = 1);

// Build/update exact per-64-token FP16 [k_min, k_max] boxes for a range of newly written full-KV tokens.
void update_full_kv_boxes(const FullKvLayer& full_kv, const std::int32_t* positions, int num_tokens,
                          cudaStream_t stream);

// 5. Volta NVFP4 Linear Projections (input x_scaled is FP16 pre-scaled by 1/inv_sx[t]).
//    Output out is FP16 [num_tokens, N] (unscaled, exact).
void nvfp4_linear(const half* x_scaled, const float* inv_sx, const Nvfp4Matrix& weight,
                  half* out_f16, int num_tokens, void* workspace, std::size_t workspace_bytes,
                  cudaStream_t stream);

// 5b. Row-sliced NVFP4 linear for wide K (e.g. DFlash2 feature_projection 6656 x 33280)
//     that writes [num_tokens, n_count] into out_f16 starting at column n_begin (stride out_ld).
void nvfp4_linear_sliced_prefill(const half* x_f16, const Nvfp4Matrix& weight, int max_slice_rows,
                                 half* out_f16, int num_tokens, void* workspace,
                                 std::size_t workspace_bytes, cudaStream_t stream);

// 5c. Async Dual-Stream Prefill Helpers (Volta CUDA-Core Dequant || Tensor-Core GEMM Overlap!):
//     Dequantizes QPN-K64 NVFP4 matrix into FP16 buffer `w_f16_dst` on `dequant_stream`, then runs
//     CUTLASS SM70 Tensor-Core GEMM on `gemm_stream` with ZERO serial dequant stalls!
void nvfp4_dequant_qpn64_to_fp16(const Nvfp4Matrix& weight, half* w_f16_dst, int row_step,
                                 int tile_begin, int n_rows, cudaStream_t stream);

void nvfp4_dequant_interleaved_gate_up_to_fp16(const Nvfp4Matrix& gate_up_weight, half* w_f16_dst,
                                               cudaStream_t stream);

// tile_mode:
//   0 = CUTLASS 128x128x32 (FP32 acc)
//   1 = CUTLASS 256x128x32 (FP32 acc)
//   2 = CUTLASS 128x256x32 (FP32 acc)
//   3 = cuBLAS Volta SASS FP32-acc (for standard GEMMs) + CUTLASS 256x128 Interleaved SwiGLU
//   4 = cuBLAS Volta SASS FP32-acc for ALL projections (including Interleaved Gate+Up + SwiGLU)
//   5 = Heterogeneous Split-N: cuBLAS Tensor Core (FP32-acc) || CUDA-Core GEMM on 2nd stream!
//   6 = cuBLAS Volta SASS FP16-acc (CUBLAS_COMPUTE_16F) - verify exact PPL before using!
void cutlass_sm70_fp16_gemm(const half* x_f16, const half* w_f16, half* out_f16, int m, int n,
                            int k, int tile_mode, cudaStream_t stream,
                            cudaStream_t aux_stream = nullptr, int cuda_core_pct = 0);

// Single-pass Interleaved SwiGLU GEMM: reads x_f16 ONCE!
// w_interleaved_f16 has shape [2*inter, k] with gate row j at 2j and up row j at 2j+1.
// gu_tmp (optional, [m, 2*inter] FP16) is used only for cuBLAS modes (>= 4).
void cutlass_sm70_fp16_interleaved_swiglu(const half* x_f16, const half* w_interleaved_f16,
                                          half* h_out_f16, float* inv_sh, int m, int inter, int k,
                                          int tile_mode, cudaStream_t stream,
                                          half* gu_tmp = nullptr, cudaStream_t aux_stream = nullptr,
                                          int cuda_core_pct = 0);

// 5d. BREAKTHROUGH Native Fused W4A16 QPN-K64 Volta SM70 Tensor-Core Prefill GEMM & SwiGLU!
//     Zero external FP16 dequant, zero FP16 weight workspace, 3.56x-60x less HBM2 traffic!
void nvfp4_fused_w4a16_prefill_gemm(const half* x_f16, const Nvfp4Matrix& weight, half* out_f16,
                                    int m, cudaStream_t stream);

void nvfp4_fused_w4a16_prefill_swiglu(const half* x_f16, const Nvfp4Matrix& gate_up_weight,
                                      half* h_out_f16, float* inv_sh, int m, cudaStream_t stream);

// Prepack 2 or 3 separate native NVFP4 matrices (same K) vertically stacked into one QPN-K64 matrix!
void prepack_nvfp4_qpn_stacked(const Nvfp4Matrix* src_mats, int count, std::uint8_t* dst_codes,
                               std::uint8_t* dst_scales, Nvfp4Matrix& out_mat,
                               cudaStream_t stream);

// 6. Fused NVFP4 Gate+Up SwiGLU + Dynamic Power-of-Two Pre-Scale for Down Projection!
//    weight is stacked [2*inter, hidden] (gate=[0..inter), up=[inter..2*inter)).
//    Writes pre-scaled silu(gate)*up -> h_scaled [num_tokens, inter] (FP16) and inv_sh [num_tokens].
void nvfp4_fused_swiglu_prescale(const half* x_scaled, const float* inv_sx,
                                 const Nvfp4Matrix& gate_up_weight, half* h_scaled, float* inv_sh,
                                 int num_tokens, void* workspace, std::size_t workspace_bytes,
                                 cudaStream_t stream);

// 6b. Fused NVFP4 Gate+Up SwiGLU for SEPARATE gate & up NVFP4 matrices (with distinct weight_divisors,
//     e.g. DFlash2 layers) for T = 1..16!
void nvfp4_fused_swiglu_prescale_split(const half* x_scaled, const float* inv_sx,
                                       const Nvfp4Matrix& gate_weight, const Nvfp4Matrix& up_weight,
                                       half* h_scaled, float* inv_sh, int num_tokens,
                                       void* workspace, std::size_t workspace_bytes,
                                       cudaStream_t stream);

// 7. Fused LM Head (202112 x 6656 NVFP4) + output_multiplier + tanh softcap (20.0) + optional greedy argmax!
//    Only evaluates valid_vocab (202048) rows.
//    If logits_f32 != nullptr, writes softcapped FP32 logits [num_tokens, valid_vocab].
//    If argmax_out != nullptr, writes greedy argmax token_id [num_tokens].
void nvfp4_lm_head_softcap(const half* x_scaled, const float* inv_sx, const Nvfp4Matrix& head,
                           int valid_vocab, float output_multiplier, float softcap, int num_tokens,
                           float* logits_f32, std::int32_t* argmax_out, void* workspace,
                           std::size_t workspace_bytes, cudaStream_t stream);

// 7b. Exact GPU Top-32 Softcapped LM Head (T=1..16, CUDA-graph-safe, ~0.05 ms!).
//     Optionally subtracts per-vocab penalty_f32[valid_vocab] after softcap (nullptr = no penalties).
//     When `slot_ids != nullptr`, penalty_f32 is indexed per slot as `penalty_f32[slot_ids[t] * valid_vocab + v]`.
//     Outputs sorted descending top32_ids[num_tokens, 32] and top32_vals[num_tokens, 32].
void nvfp4_lm_head_softcap_topk32(const half* x_scaled, const float* inv_sx,
                                  const Nvfp4Matrix& head, int valid_vocab, float output_multiplier,
                                  float softcap, const float* penalty_f32, int num_tokens,
                                  std::int32_t* top32_ids, float* top32_vals, void* workspace,
                                  std::size_t workspace_bytes, cudaStream_t stream,
                                  const std::int32_t* slot_ids = nullptr);

// Decode/verify page-screening budget for full layers (pages of 64 tokens; 0 = dense attention,
// -1 = automatic context-dependent budget, the default).
int decode_exact_page_budget() noexcept;
void set_decode_exact_page_budget(int pages) noexcept;
void set_exact_skip(float bits) noexcept;
void exact_skip_stats(unsigned long long out[6]);
void set_decode_screen_radius(float w) noexcept;

// Workspace sizing helper (covers CUTLASS FP16 dequant + FlashDecoding split-K scratch).
std::size_t muse_glimmer_workspace_bytes(int max_prefill_chunk, int max_context);

} // namespace ninfer::ops::muse_glimmer
