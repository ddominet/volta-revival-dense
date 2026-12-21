#pragma once

#include "ninfer/ops/muse_glimmer.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::muse_glimmer {

// MXFP8 weight stored in NInfer v4 row_split_k128_v1 layout:
//   - codes:  uint8_t [rows, cols]       (FP8 E4M3FN, contiguous row-major)
//   - scales: uint8_t [rows, cols / 32]  (UE8M0 power-of-2 scale per group of 32)
struct MxFp8Weight {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    int rows                   = 0;
    int cols                   = 0;
};

struct VisionLayerWeights {
    const float* norm1_w = nullptr; // [1536] FP32
    const float* norm1_b = nullptr; // [1536] FP32
    const float* norm2_w = nullptr; // [1536] FP32
    const float* norm2_b = nullptr; // [1536] FP32

    MxFp8Weight qkv;                  // [4608, 1536] MXFP8
    const float* qkv_bias = nullptr;  // [4608] FP32 (concatenated Q, K, V biases)

    MxFp8Weight out_proj;             // [1536, 1536] MXFP8
    const float* out_bias = nullptr;  // [1536] FP32

    Nvfp4Matrix fc1;                  // [8960, 1536] NVFP4 QPN-K64 prepacked
    const float* fc1_bias = nullptr;  // [8960] FP32

    MxFp8Weight fc2;                  // [1536, 8960] MXFP8
    const float* fc2_bias = nullptr;  // [1536] FP32

    bool is_full_attention = false;
};

struct VisionTowerWeights {
    static constexpr int kLayers       = 50;
    static constexpr int kHidden       = 1536;
    static constexpr int kIntermediate = 8960;
    static constexpr int kHeads        = 16;
    static constexpr int kHeadDim      = 96;
    static constexpr int kPatchSize    = 14;
    static constexpr int kPatchTemp    = 2;
    static constexpr int kPatchDim     = kPatchTemp * 3 * kPatchSize * kPatchSize; // 1176
    static constexpr int kPosGridSide  = 32;
    static constexpr int kMergeSize    = 2;
    static constexpr int kOutHidden    = kHidden * kMergeSize * kMergeSize; // 6144
    static constexpr int kProjHidden   = 4096;
    static constexpr int kTextHidden   = 6656;
    static constexpr float kLnEps      = 1.0e-5f;
    static constexpr float kRopeTheta  = 10000.0f;

    const half* patch_embed     = nullptr; // [1536, 1176] FP16 (converted from BF16 at load)
    const float* position_table = nullptr; // [1024, 1536] FP32 (converted from BF16 at load)
    const float* ln_pre_w       = nullptr; // [1536] FP32
    const float* ln_pre_b       = nullptr; // [1536] FP32
    const float* ln_post_w      = nullptr; // [1536] FP32
    const float* ln_post_b      = nullptr; // [1536] FP32

    VisionLayerWeights layers[kLayers];

    const half* adapter_fc1     = nullptr; // [4096, 6144] FP16
    const half* adapter_fc2     = nullptr; // [4096, 4096] FP16
    const half* projection      = nullptr; // [6656, 4096] FP16
};

// BF16 -> FP16 and BF16 -> FP32 one-time load conversion helpers.
void convert_bf16_to_fp16(const std::uint16_t* src, half* dst, std::size_t n, cudaStream_t stream);
void convert_bf16_to_fp32(const std::uint16_t* src, float* dst, std::size_t n, cudaStream_t stream);

// Coalesced MXFP8 (row_split_k128_v1: E4M3FN codes + UE8M0 scales) -> FP16 dequantizer.
void dequant_mxfp8_to_fp16(const MxFp8Weight& w, half* out_fp16, cudaStream_t stream);

// Runs the complete 50-layer Muse-Glimmer Vision Tower + 2x2 Pixel Shuffle + Adapter + Projection
// + perception_emb_norm (scaleless RMSNorm) for one image of patch grid (grid_h, grid_w).
// Inputs:
//   pixel_values_fp16_dev: [grid_h * grid_w, 1176] FP16 on device
//   w_fp16_stage:          reusable device scratch >= 8960 * 1536 * 2 bytes (26.25 MiB)
// Output:
//   out_text_embeds_dev:   [(grid_h / 2) * (grid_w / 2), 6656] FP16 on device
void run_muse_vision_tower(cublasHandle_t cublas, const VisionTowerWeights& weights,
                           const half* pixel_values_fp16_dev, int grid_h, int grid_w,
                           half* w_fp16_stage, half* out_text_embeds_dev, cudaStream_t stream);

// Scatters encoded vision embeddings [num_vis, hidden] (already perception_emb_norm-ed!) into
// `residual_f32` [num_tokens, hidden] at positions `vis_pos_dev[i]`, and recomputes layer-0
// pre-norm `x_scaled_f16` + `inv_sx` for those vision positions!
void scatter_vision_embeddings_and_prenorm(const half* vis_embeds_dev,
                                           const std::int32_t* vis_pos_dev, int num_vis,
                                           const float* layer0_input_norm, float rms_eps,
                                           bool enable_prescale, float* residual_f32,
                                           half* x_scaled_f16, float* inv_sx, int hidden,
                                           cudaStream_t stream);

} // namespace ninfer::ops::muse_glimmer
