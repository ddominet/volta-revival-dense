#pragma once

#include "ninfer/ops/muse_glimmer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::muse_glimmer {

struct DFlash2Config {
    static constexpr int kLayers        = 5;
    static constexpr int kHidden        = 6656;
    static constexpr int kFeatureDim    = 5 * kHidden; // 33280
    static constexpr int kIntermediate  = 19968;
    static constexpr int kQueryHeads    = 32;
    static constexpr int kKvHeads       = 8;
    static constexpr int kHeadDim       = 128;
    static constexpr int kQuerySize     = kQueryHeads * kHeadDim; // 4096
    static constexpr int kKvSize        = kKvHeads * kHeadDim;    // 1024
    static constexpr int kQkvSize       = kQuerySize + 2 * kKvSize; // 6144
    static constexpr int kConvGroupSize = 16;
    static constexpr int kConvGroups    = kHidden / kConvGroupSize; // 416
    static constexpr int kConvDeltaRows = 4 * kConvGroups;          // 1664
    static constexpr int kSelectorRank  = 256;
    static constexpr int kSelectorTopK  = 16;
    static constexpr int kSlidingWindow = 2048;
    static constexpr int kMaxDrafts     = 15;
    static constexpr int kMaxBlockWidth = kMaxDrafts + 1; // 16
    static constexpr std::int32_t kMaskToken = 201818;

    static constexpr float kRmsEps    = 1.0e-5f;
    static constexpr float kRopeTheta = 500000.0f;
    // 1 / sqrt(128)
    static constexpr float kAttnScale = 0.08838834764831845f;

    // 0-based target layer indices (corresponding to 1-based hidden_states [2, 14, 26, 38, 50])
    static constexpr std::array<int, 5> kTargetTapLayers = {1, 13, 25, 37, 49};
};

// Sliding-window FP16 KV ring for one DFlash2 layer (2048 slots x 8 KV heads x 128 head_dim = 4 MiB).
struct DFlash2KvLayer {
    half* k_ring = nullptr; // [2048, 8, 128]
    half* v_ring = nullptr; // [2048, 8, 128]
};

// One-time load conversions: BF16 -> native Volta FP16 or FP32.
void convert_bf16_to_fp16(const __nv_bfloat16* src, half* dst, std::size_t count,
                          cudaStream_t stream);
void convert_bf16_to_fp32(const __nv_bfloat16* src, float* dst, std::size_t count,
                          cudaStream_t stream);

// Capture one target layer's FP32 residual [num_tokens, 6656] into FP16 tap buffer [num_tokens, 5, 6656]
// at slice `tap_idx` (0..4).
void dflash2_capture_target_tap(const float* residual_f32, int num_tokens, int tap_idx,
                                half* taps_f16, cudaStream_t stream);

// Compute pow2 FP16 prescale on a row-major FP16 matrix [num_tokens, cols] (in-place or out-of-place).
void dflash2_prescale_fp16_rows(const half* src, int num_tokens, int cols, bool enable_prescale,
                                half* dst_scaled, float* inv_sx, cudaStream_t stream);

// RMSNorm (FP32 weight, eps=1e-5) on FP16 [num_tokens, hidden] -> FP16 [num_tokens, hidden] + optional pow2 prescale.
void dflash2_rmsnorm_f16_prescale(const half* x_f16, const float* w_f32, float eps, int hidden,
                                  int num_tokens, bool enable_prescale, half* out_scaled,
                                  float* inv_sx, cudaStream_t stream);

// RMSNorm (FP32 weight, eps=1e-5) on FP32 residual [width, hidden] for tail tokens [1..width-1]
// -> writes BOTH unscaled FP16 (for hidden_projection) AND pow2-prescaled FP16 + inv_sx (for LM head)!
void dflash2_final_norm_pack_tail(const float* residual_f32, const float* w_f32, float eps,
                                  int hidden, int width, half* out_unscaled_f16,
                                  half* out_scaled_f16, float* inv_sx, cudaStream_t stream);

// Batched version for B slots of stride `slot_width` (packs B * (slot_width - 1) draft tails contiguously!)
void dflash2_final_norm_pack_tail_batched(const float* residual_f32, const float* w_f32, float eps,
                                          int hidden, int batch_size, int slot_width,
                                          half* out_unscaled_f16, half* out_scaled_f16,
                                          float* inv_sx, cudaStream_t stream);

// NVFP4 token embedding lookup for DFlash2 draft block [width] -> FP32 residual [width, 6656].
// If apply_weightless_rmsnorm is true, applies Muse-Glimmer weightless RMSNorm (eps=1e-5).
void dflash2_embed_tokens_f32(const std::int32_t* token_ids, int width,
                              const Nvfp4EmbeddingMatrix& embed, bool apply_weightless_rmsnorm,
                              float rms_eps, float* residual_f32, cudaStream_t stream);

// Native Volta FP16 Tensor-Core HMMA small-T projection: out[T, N] = x[T, K] @ W[N, K]^T (FP16 -> FP16).
// Optimized for DFlash2 conv kernel_projection [1664, 6656] and selector hidden_projection [256, 6656].
void dflash2_fp16_linear_small_t(const half* x_f16, const half* w_f16, int n, int k, int num_tokens,
                                 half* out_f16, cudaStream_t stream);

// DFlash2 Dynamic Grouped Conv Prepare:
//   1. n = rmsnorm(residual_f32, norm_w, eps) -> n_f16 [width, 6656]
//   2. delta = n_f16 @ kernel_proj^T -> [width, 1664] (via Volta FP16 HMMA)
//   3. side-0 2-tap dynamic grouped conv on n_f16 -> pow2-prescaled prepared_f16 [width, 6656] + inv_sx!
//   When slot_width > 0, resets the 2-tap conv at every slot boundary (i % slot_width == 0).
void dflash2_dynamic_conv_prepare(const float* residual_f32, const float* norm_w_f32,
                                  const half* base_kernel_f16, const half* kernel_proj_f16,
                                  float eps, int width, half* n_scratch_f16,
                                  half* delta_scratch_f16, half* prepared_scaled_f16, float* inv_sx,
                                  cudaStream_t stream, int slot_width = 0);

// DFlash2 Dynamic Grouped Conv Finish + Residual Add:
//   residual_f32 += side-1 2-tap dynamic grouped conv(projected_f16, delta_scratch_f16, base_kernel_f16)
void dflash2_dynamic_conv_finish_add(const half* projected_f16, const half* delta_f16,
                                     const half* base_kernel_f16, int width, float* residual_f32,
                                     cudaStream_t stream, int slot_width = 0);

// Context KV Materialization (for newly committed tokens):
//   k_in, v_in are [num_tokens, 1024] FP16. Applies K RMSNorm + NeoX RoPE and appends to 2048 ring.
void dflash2_ctx_kv_norm_rope_append(const half* k_in, const half* v_in, const float* key_norm_w,
                                     float eps, float rope_theta, const std::int32_t* positions,
                                     int num_tokens, const DFlash2KvLayer& ring,
                                     cudaStream_t stream);

// Batched multi-slot Context KV Materialization: scatters `num_tokens` (skipping valid_mask[t]==0)
// into slot `slot_ids[t]`'s DFlash2 ring (`k_ring_slot0 + slot * slot_half_stride`) in ONE launch!
void dflash2_ctx_kv_batched_norm_rope_append(const half* k_in, const half* v_in,
                                             const float* key_norm_w, float eps, float rope_theta,
                                             const std::int32_t* positions,
                                             const std::int32_t* slot_ids,
                                             const std::int32_t* valid_mask, int num_tokens,
                                             half* k_ring_slot0, half* v_ring_slot0,
                                             std::int64_t slot_half_stride, cudaStream_t stream);

// Draft Block QK-Norm + NeoX RoPE (in-place or out-of-place on q [width, 32, 128] and k [width, 8, 128]).
void dflash2_block_qknorm_rope(const half* q_in, const half* k_in, const float* q_norm_w,
                               const float* k_norm_w, float eps, float rope_theta,
                               const std::int32_t* positions, int width, half* q_out, half* k_out,
                               cudaStream_t stream);

// Breakthrough Volta HMMA GQA-4 (32 Q / 8 KV) Non-Causal Block + 2048 Sliding Context Attention!
// Reads ctx_end from device memory (d_ctx_end) with fixed num_splits for 100% CUDA Graph safety!
void dflash2_gqa4_sliding_attention_prescale(const half* q, const half* block_k,
                                             const half* block_v, int width,
                                             const std::int32_t* positions,
                                             const std::int32_t* d_ctx_end, int num_splits,
                                             float attn_scale, const DFlash2KvLayer& ring,
                                             half* out_scaled, float* inv_sx, void* workspace,
                                             std::size_t workspace_bytes, cudaStream_t stream);

// Batched multi-slot Volta HMMA GQA-4 Attention for B slots of width `slot_width <= 8` (`B*W <= 16`)!
void dflash2_gqa4_batched_sliding_attention_prescale(
    const half* q, const half* block_k, const half* block_v, int batch_size, int slot_width,
    const std::int32_t* positions, const std::int32_t* d_slot_ids, int num_splits, float attn_scale,
    const half* k_ring_slot0, const half* v_ring_slot0, std::int64_t slot_half_stride,
    half* out_scaled, float* inv_sx, void* workspace, std::size_t workspace_bytes,
    cudaStream_t stream);

// Fast Volta LM Head + Top-16 Extraction for K draft positions (K <= 15).
//   Uses QPN-K64 HMMA output_head + parallel warp-merged Top-16 with optional output_multiplier.
void dflash2_lm_head_topk16(const half* x_scaled, const float* inv_sx, const Nvfp4Matrix& head,
                            int valid_vocab, float output_multiplier, int num_drafts,
                            std::int32_t* top_ids, float* top_scores, void* workspace,
                            std::size_t workspace_bytes, cudaStream_t stream);

// Device-resident control block for CUDA-Graph-safe greedy vs stochastic DFlash2 proposal!
struct DFlash2SampleControl {
    float temperature  = 0.0f; // <= 0 => exact greedy argmax; > 0 => stochastic Top-16 q(x) proposal!
    float top_p        = 1.0f;
    std::uint64_t seed = 0;
};

// 16-Warp Coherent-Path Candidate Selector Walk (native FP16 HBM2 codebooks!).
// Reads anchor_token & sample_ctrl from device memory for 100% CUDA Graph safety!
// If q_probs_out != nullptr and sample_ctrl->temperature > 0, writes the exact 16-element
// proposal distribution q[i, 0..15] used to sample draft_tokens_out[i].
void dflash2_candidate_selector_walk(const std::int32_t* cand_ids, const float* unary_scores,
                                     const half* projected_hidden_f16,
                                     const std::int32_t* d_anchor_token, const half* pred_cb_f16,
                                     const half* succ_cb_f16, int num_drafts,
                                     std::int32_t* draft_tokens_out, float* confidence_out,
                                     cudaStream_t stream,
                                     const DFlash2SampleControl* d_sample_ctrl = nullptr,
                                     float* q_probs_out                        = nullptr);

// Batched 16-Warp Selector Walk across B concurrent slots in ONE kernel launch (`grid = B`)!
void dflash2_candidate_selector_walk_batched(const std::int32_t* cand_ids, const float* unary_scores,
                                             const half* projected_hidden_f16,
                                             const std::int32_t* d_anchor_tokens,
                                             const half* pred_cb_f16, const half* succ_cb_f16,
                                             int batch_size, int eff_k,
                                             std::int32_t* draft_tokens_out, float* confidence_out,
                                             cudaStream_t stream,
                                             const DFlash2SampleControl* d_sample_ctrls = nullptr,
                                             float* q_probs_out                         = nullptr);

// High-throughput sliced NVFP4 linear for wide K=33280 feature_projection during prefill (T > 16)
// using at most 256 MiB workspace!
void dflash2_feature_projection_linear(const half* taps_scaled, const float* inv_sx,
                                       const Nvfp4Matrix& feat_proj, half* out_f16, int num_tokens,
                                       void* workspace, std::size_t workspace_bytes,
                                       cudaStream_t stream);

} // namespace ninfer::ops::muse_glimmer
