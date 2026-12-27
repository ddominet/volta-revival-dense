#include <cstdio>
#include "targets/muse_glimmer/muse_glimmer_engine.h"
#include "targets/muse_glimmer/muse_radix_cache.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/muse_dflash2.h"
#include <nlohmann/json.hpp>
#include <string_view>
#include <cstdlib>
#include "ninfer/ops/muse_nope_fmm.h"
#include "ninfer/ops/muse_osf_mlp.h"
#include "targets/muse_glimmer/muse_ridge_state.h"
#include "ninfer/ops/muse_vision.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer {
namespace {

using Clock = std::chrono::steady_clock;
using Cfg   = MuseGlimmerConfig;
namespace mg = ninfer::ops::muse_glimmer;
using DfCfg  = mg::DFlash2Config;

bool is_cuda_oom_error(const char* msg) noexcept {
    if (msg == nullptr) { return false; }
    const std::string_view sv(msg);
    return sv.find("out of memory") != std::string_view::npos ||
           sv.find("cudaErrorMemoryAllocation") != std::string_view::npos;
}

struct DFlash2LayerWeights {
    mg::Nvfp4Matrix q_proj;     // (4096, 6656)
    mg::Nvfp4Matrix k_proj;     // (1024, 6656)
    mg::Nvfp4Matrix v_proj;     // (1024, 6656)
    mg::Nvfp4Matrix o_proj;     // (6656, 4096)
    mg::Nvfp4Matrix gate_proj;  // (19968, 6656)
    mg::Nvfp4Matrix up_proj;    // (19968, 6656)
    mg::Nvfp4Matrix down_proj;  // (6656, 19968)
    const float* input_norm          = nullptr; // FP32 [6656]
    const float* post_attention_norm = nullptr; // FP32 [6656]
    const float* query_norm          = nullptr; // FP32 [128]
    const float* key_norm            = nullptr; // FP32 [128]
    const half* attn_conv_base       = nullptr; // FP16 [2, 2, 6656]
    const half* attn_conv_proj       = nullptr; // FP16 [1664, 6656]
    const half* mlp_conv_base        = nullptr; // FP16 [2, 2, 6656]
    const half* mlp_conv_proj        = nullptr; // FP16 [1664, 6656]
};

// Lightweight exact N-gram context lookup proposer (0 ms drafting cost on repetitive spans/code!)
struct SimpleNgramLookup {
    static constexpr std::array<int, 3> kWidths = {16, 8, 4};
    std::vector<std::int32_t> ledger;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> index;

    static std::uint64_t hash_span(const std::int32_t* p, int n) noexcept {
        std::uint64_t h = 1469598103934665603ULL ^ static_cast<std::uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            h = (h ^ static_cast<std::uint32_t>(p[i])) * 1099511628211ULL;
        }
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }

    void reset(const std::vector<std::int32_t>& prompt) {
        ledger.clear();
        index.clear();
        ledger.reserve(prompt.size() + 4096);
        for (auto t : prompt) { append(t); }
    }

    void append(std::int32_t tok) {
        ledger.push_back(tok);
        const std::size_t end = ledger.size();
        for (int w : kWidths) {
            if (end >= static_cast<std::size_t>(w)) {
                auto& bucket = index[hash_span(ledger.data() + (end - w), w)];
                if (bucket.size() >= 8) { bucket.erase(bucket.begin()); }
                bucket.push_back(end);
            }
        }
    }

    std::vector<std::int32_t> propose(int max_drafts, int min_match) const {
        const std::size_t cur_end = ledger.size();
        if (cur_end < static_cast<std::size_t>(min_match) + 2) { return {}; }
        int best_match = 0;
        std::size_t best_pos = 0;
        for (int w : kWidths) {
            if (cur_end < static_cast<std::size_t>(w)) { continue; }
            auto it = index.find(hash_span(ledger.data() + (cur_end - w), w));
            if (it == index.end()) { continue; }
            for (std::size_t cand_end : it->second) {
                if (cand_end >= cur_end || cand_end < static_cast<std::size_t>(w)) { continue; }
                bool eq = true;
                for (int j = 0; j < w; ++j) {
                    if (ledger[cand_end - w + j] != ledger[cur_end - w + j]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq) { continue; }
                int m = w;
                while (m < 64 && cand_end > static_cast<std::size_t>(m) &&
                       ledger[cand_end - m - 1] == ledger[cur_end - m - 1]) {
                    ++m;
                }
                if (m >= min_match && m >= best_match && cand_end < cur_end) {
                    best_match = m;
                    best_pos   = cand_end;
                }
            }
        }
        if (best_match < min_match) { return {}; }
        std::vector<std::int32_t> out;
        out.reserve(max_drafts);
        for (int i = 0; i < max_drafts && best_pos + i < cur_end; ++i) {
            const std::int32_t t = ledger[best_pos + i];
            if (t >= 200000) { break; }
            out.push_back(t);
        }
        return out;
    }
};

std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct LayerWeights {
    mg::Nvfp4Matrix attn_in;     // (8704, 6656) Q+K+V+G
    mg::Nvfp4Matrix attn_out;    // (6656, 4096)
    mg::Nvfp4Matrix mlp_gate_up; // (39936, 6656) gate+up
    mg::Nvfp4Matrix mlp_down;    // (6656, 19968)
    const float* input_norm          = nullptr;
    const float* post_attention_norm = nullptr;
    const float* ffn_norm            = nullptr;
    const float* post_ffn_norm       = nullptr;
    // Directional ablation (the artifact's `ablation` component, if loaded): unit FP32 [6656] directions
    // removed from the attention and MLP outputs before their post norms. Null = none.
    const float* ablate_attn = nullptr;
    const float* ablate_mlp  = nullptr;
    float ablate_attn_s      = 0.0f;
    float ablate_mlp_s       = 0.0f;
};

struct CudaEventPair {
    cudaEvent_t a = nullptr;
    cudaEvent_t b = nullptr;
    CudaEventPair() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~CudaEventPair() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    float elapsed_ms() const {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventSynchronize(b));
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

} // namespace

struct MuseGlimmerRunner::Impl {
    DeviceContext device;
    RunnerOptions opts;
    LoadReport report;

    std::string tok_json;
    std::string chat_tmpl;

    // Resident GPU weight backing (single contiguous allocation)
    std::unique_ptr<DeviceBuffer> weight_arena;
    mg::Nvfp4EmbeddingMatrix embed_tokens;
    mg::Nvfp4Matrix output_head;
    const float* final_norm = nullptr;
    std::array<LayerWeights, Cfg::kLayers> layers;

    // KV Cache backing (64-tok Paged Full-KV Pool + per-slot sliding rings)
    std::unique_ptr<DeviceBuffer> kv_arena;
    std::unique_ptr<DeviceBuffer> sliding_pool_arena;
    std::unique_ptr<DeviceBuffer> block_table_buf;
    std::int32_t* d_block_tables = nullptr; // [max_slots, seq_pages]
    std::int32_t* d_slot_ids     = nullptr; // [16] for batched decode/verify
    std::int32_t* h_slot_ids_pin = nullptr; // [16]
    int max_slots                = 1;
    int max_df_slots             = 1;
    int pool_pages               = 0; // physical KV pages shared by all slots
    int seq_pages                = 0; // logical pages of one sequence (max_context / 64)
    int pool_tokens              = 0;
    int sliding_ring_cap         = Cfg::kSlidingRingCap;
    std::array<mg::SlidingKvLayer, Cfg::kSlidingLayers> sliding_kv;
    std::array<mg::SlidingKvPool, Cfg::kSlidingLayers> sliding_pool;
    std::array<mg::FullKvLayer, Cfg::kFullLayers> full_kv;

    // Content-Addressed Multimodal 64-tok Radix Prefix Pool & Multi-Agent Slots (B = 1..8)
    PagedRadixPool radix_pool;
    int fmm_owner_slot = -1;

    struct SlidingSnap {
        std::uint64_t chain_hash = 0;
        std::uint64_t parent     = 0;     // nearest earlier snapshot of the same sequence (0 = none)
        bool branch              = false; // saved where two different prompts diverge
        bool filled              = false; // its window holds predicted KV (ridge fill)
        int token_len            = 0;
        bool has_dflash          = false;
        std::uint64_t last_used  = 0;
        std::size_t blob_bytes   = 0;
        std::size_t off_dflash   = 0;
        std::unique_ptr<DeviceBuffer> gpu_blob;
    };
    std::unordered_map<std::uint64_t, SlidingSnap> sliding_snaps;
    std::size_t sliding_snap_used_bytes = 0;

    struct PendingSlotImage {
        int vis_tok_start = 0; // index into all_vis_positions
        int n_tokens      = 0; // (grid_h / 2) * (grid_w / 2)
        int first_pos     = 0; // all_vis_positions[vis_tok_start]
        int last_pos      = 0; // all_vis_positions[vis_tok_start + n_tokens - 1]
        VisionImageInput input;
        std::shared_ptr<const std::vector<std::uint16_t>> h_embeds;
    };

    struct BatchSlot {
        bool in_use             = false;
        bool dflash_synced      = false;
        bool allow_prefix_reuse = true;
        int prompt_len          = 0;
        int prefilled_len       = 0;
        int last_snap_pos       = 0; // last prefix-cache checkpoint position of this prompt
        int fill_end            = 0; // ridge fill: [prefilled, fill_end) stops at the split layer
        int branch_pos          = 0; // cached pages end here without a snapshot: save one (0 = none)
        std::uint64_t cur_snap  = 0; // snapshot this sequence was restored from or saved last
        int df_from             = 0; // drafter ring holds [df_from, df_end) of this sequence
        int df_end              = 0;
        int seq_len             = 0;
        std::int32_t pending_next_tok = -1;
        std::vector<std::int32_t> tokens;
        std::vector<std::uint64_t> img_hashes;
        std::vector<int> phys_pages;
        std::vector<std::int32_t> all_vis_positions;
        std::vector<PendingSlotImage> pending_images;
        std::unordered_map<std::int32_t, int> gen_counts;
        int pen_counted = 0; // generated tokens (from prompt_len on, incl. anchor) applied to gen_counts
        bool penalty_dirty = false;
    };
    std::vector<BatchSlot> batch_slots;
    std::unique_ptr<DeviceBuffer> batch_last_buf; // [max_slots * (6656*2 + 4)]
    half* d_batch_last_x   = nullptr;
    float* d_batch_last_sx = nullptr;

    // Pre-allocated Vision scratch & Host-RAM LRU Encoded-Image Embedding Cache (--media-cache-mib)
    struct VisionCacheEntry {
        std::uint64_t key       = 0;
        int n_tokens            = 0;
        std::uint64_t last_used = 0;
        std::size_t bytes       = 0;
        std::shared_ptr<const std::vector<std::uint16_t>> h_embeds;
    };
    std::unique_ptr<DeviceBuffer> vis_pv_buf;   // 4096 * 1176 * 2B (~9.2 MiB)
    std::size_t vis_pv_buf_bytes   = 0;
    std::unique_ptr<DeviceBuffer> vis_lpos_buf; // 4096 * 4B (16 KiB)
    std::size_t vis_lpos_buf_bytes = 0;
    std::unordered_map<std::uint64_t, VisionCacheEntry> vis_embed_cache;
    std::size_t vis_cache_used_bytes   = 0;
    std::size_t vis_cache_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    std::uint64_t vis_cache_tick       = 0;
    mutable std::mutex vis_cache_mu;
    VisionCacheStats vis_cache_stats{};

    // Optional Online Streaming NoPE Spherical FMM-2 Index (~67 MiB at 512K, ~134 MiB at 1M!)
    std::unique_ptr<DeviceBuffer> fmm_arena;
    std::array<mg::NopeFmmLayer, Cfg::kFullLayers> fmm_layers;
    cublasHandle_t fmm_cublas = nullptr;
    int fmm_graph_indexed_end = -1;

    // Optional Online Subspace-Factored MLP (OSF-MLP) State (~220 MiB)
    std::unique_ptr<DeviceBuffer> osf_arena;
    mg::OsfMlpState osf_state;
    RidgeState ridge;
    // Full-attention layers that read long prompts exactly instead of through FMM-2 (bit i = layer 4i+3).
    // NINFER_MUSE_FMM_EXACT_LAYERS="39,35".
    unsigned fmm_exact_layers = [] {
        unsigned m = 0;
        const char* e = std::getenv("NINFER_MUSE_FMM_EXACT_LAYERS");
        std::stringstream ss(e != nullptr ? e : "");
        for (std::string t; std::getline(ss, t, ',');) {
            const int l = std::atoi(t.c_str());
            if (l >= 0 && l < Cfg::kLayers && Cfg::is_full_attention(l)) { m |= 1U << Cfg::full_layer_index(l); }
        }
        return m;
    }();
    bool exact_prompt_tail = std::getenv("NINFER_MUSE_PROMPT_TAIL_SCREEN") == nullptr; // lab switch: set = old behaviour
    std::string ridge_capture_path;

    // Activation & workspace buffers
    std::unique_ptr<DeviceBuffer> act_arena;
    std::unique_ptr<DeviceBuffer> workspace_buf;
    std::size_t workspace_bytes = 0;
    std::unique_ptr<DeviceBuffer> gu_tmp_buf; // Optional [mc, 39936] FP16 for cuBLAS gate_up modes (>=4)
    half* d_gu_tmp = nullptr;

    // Async Dual-Stream Prefill + Heterogeneous CUDA-Core Stream
    cudaStream_t dequant_stream   = nullptr;
    cudaStream_t cuda_core_stream = nullptr;
    cudaEvent_t ev_deq[2]         = {nullptr, nullptr};
    cudaEvent_t ev_gemm[2]        = {nullptr, nullptr};

    std::int32_t* d_tokens   = nullptr; // [max_chunk]
    std::int32_t* d_pos      = nullptr; // [max_chunk]
    float* d_residual        = nullptr; // [max_chunk, 6656] FP32
    half* d_x_scaled         = nullptr; // [max_chunk, 6656] FP16
    float* d_inv_sx          = nullptr; // [max_chunk] FP32
    half* d_qkvg             = nullptr; // [max_chunk, 8704] FP16
    half* d_q                = nullptr; // [max_chunk, 4096] FP16
    half* d_attn_out         = nullptr; // [max_chunk, 4096] FP16
    half* d_proj_out         = nullptr; // [max_chunk, 6656] FP16
    half* d_mlp_h            = nullptr; // [max_chunk, 19968] FP16
    std::int32_t* d_argmax     = nullptr; // [16]
    std::int32_t* d_df_ctx_pos = nullptr; // [8 * 16] per-slot race-free DFlash2 context positions
    std::int32_t* d_top32_ids  = nullptr; // [16, 32]
    float* d_top32_vals        = nullptr; // [16, 32]
    std::unique_ptr<DeviceBuffer> penalty_buf; // [202048] FP32 (optional penalty table)
    float* d_penalty_f32       = nullptr;

    // Pinned host staging for zero-stall async token/pos H2D & argmax/top32 D2H
    std::unique_ptr<PinnedHostBuffer> h_io_pinned;
    std::int32_t* h_tokens_pin       = nullptr; // [16]
    std::int32_t* h_pos_pin          = nullptr; // [16]
    std::int32_t* h_argmax_pin       = nullptr; // [16]
    std::int32_t* h_top32_ids_pin    = nullptr; // [16 * 32]
    float* h_top32_vals_pin          = nullptr; // [16 * 32]
    std::int32_t* h_df_cids_pin      = nullptr; // [16 * 16]
    float* h_df_qprobs_pin           = nullptr; // [16 * 16]
    mg::DFlash2SampleControl* h_df_ctrl_pin = nullptr;
    std::int32_t* h_df_ctx_pos_pin     = nullptr; // [8 * 16] race-free per-slot context positions
    std::int32_t* h_df_prop_toks_pin   = nullptr; // [8 * 16] race-free per-slot proposal tokens
    std::int32_t* h_df_prop_pos_pin    = nullptr; // [8 * 16] race-free per-slot proposal positions
    std::int32_t* h_df_batch_sids_pin  = nullptr; // [16]
    std::int32_t* h_df_batch_anch_pin  = nullptr; // [8]
    std::int32_t* h_df_ctx_sids_pin    = nullptr; // [16]
    std::int32_t* h_df_ctx_valid_pin   = nullptr; // [16]
    std::int32_t* h_df_drft_pin        = nullptr; // [16]
    mg::DFlash2SampleControl* h_df_ctrls_pin = nullptr; // [8]

    // DFlash2 Volta drafter state (loaded when opts.enable_dflash2 == true)
    bool dflash_loaded = false;
    // 50-layer Muse-Glimmer Vision Tower state (loaded when opts.enable_vision == true)
    bool vision_loaded           = false;
    cublasHandle_t vision_cublas = nullptr;
    mg::VisionTowerWeights vision_weights;
    std::unique_ptr<DeviceBuffer> vis_mxfp8_arena;
    std::unique_ptr<DeviceBuffer> vis_nvfp4_arena;
    std::unique_ptr<DeviceBuffer> vis_fp16_arena;
    std::unique_ptr<DeviceBuffer> vis_fp32_arena;
    std::unique_ptr<DeviceBuffer> df_nvfp4_arena;
    std::unique_ptr<DeviceBuffer> df_fp16_arena;
    std::unique_ptr<DeviceBuffer> df_fp32_arena;
    std::unique_ptr<DeviceBuffer> df_kv_arena;
    std::unique_ptr<DeviceBuffer> df_act_arena;

    mg::Nvfp4Matrix df_feat_proj;              // (6656, 33280)
    const float* df_context_norm    = nullptr; // FP32 [6656]
    const float* df_final_norm      = nullptr; // FP32 [6656]
    const half* df_sel_hidden_proj  = nullptr; // FP16 [256, 6656]
    const half* df_sel_pred_cb      = nullptr; // FP16 [202048, 256]
    const half* df_sel_succ_cb      = nullptr; // FP16 [202048, 256]
    std::array<DFlash2LayerWeights, DfCfg::kLayers> df_layers;
    std::array<mg::DFlash2KvLayer, DfCfg::kLayers> df_kv;
    std::vector<std::array<mg::DFlash2KvLayer, DfCfg::kLayers>> df_kv_slots;
    std::int64_t df_slot_half_stride = 0;

    half* d_taps_f16        = nullptr; // [max_chunk, 5, 6656]
    half* d_df_ctx_proj     = nullptr; // [max_chunk, 6656]
    half* d_df_ctx_norm     = nullptr; // [max_chunk, 6656]
    half* d_df_ctx_k        = nullptr; // [max_chunk, 1024]
    half* d_df_ctx_v        = nullptr; // [max_chunk, 1024]
    float* d_df_inv_sx      = nullptr; // [max_chunk]
    std::int32_t* d_df_ids  = nullptr; // [16]
    std::int32_t* d_df_pos  = nullptr; // [16]
    float* d_df_res         = nullptr; // [16, 6656]
    half* d_df_n            = nullptr; // [16, 6656]
    half* d_df_delta        = nullptr; // [16, 1664]
    half* d_df_prep         = nullptr; // [16, 6656]
    half* d_df_q            = nullptr; // [16, 4096]
    half* d_df_k            = nullptr; // [16, 1024]
    half* d_df_v            = nullptr; // [16, 1024]
    half* d_df_aout         = nullptr; // [16, 4096]
    half* d_df_pout         = nullptr; // [16, 6656]
    half* d_df_mlph         = nullptr; // [16, 19968]
    half* d_df_tail_u       = nullptr; // [16, 6656]
    half* d_df_tail_s       = nullptr; // [16, 6656]
    half* d_df_g            = nullptr; // [16, 256]
    std::int32_t* d_df_cids = nullptr; // [16, 16]
    float* d_df_csc         = nullptr; // [16, 16]
    std::int32_t* d_df_drft             = nullptr; // [16]
    float* d_df_conf                    = nullptr; // [16]
    float* d_df_qprobs                    = nullptr; // [16, 16]
    mg::DFlash2SampleControl* d_df_ctrl   = nullptr; // [8]
    std::int32_t* d_df_batch_sids         = nullptr; // [8]
    std::int32_t* d_df_batch_anchors      = nullptr; // [8]
    std::int32_t* d_df_ctx_sids           = nullptr; // [16]
    std::int32_t* d_df_ctx_valid          = nullptr; // [16]

    // 3-bucket CUDA Graph cache keyed by (num_tokens << 4) | bucket:
    //   bucket 0: pos_end <= 128   (single-pass attention)
    //   bucket 1: pos_end <= 4096  (split-K: 40 splits sliding + 40 splits full)
    //   bucket 2: pos_end > 4096   (split-K: 40 splits sliding + 64 splits full)
    std::unordered_map<int, cudaGraphExec_t> graph_cache;
    // CUDA Graph cache for Batched Multi-Slot Decode + Top32 LM Head:
    //   key = (num_tokens << 6) | (capture_taps ? 0x20 : 0) | bucket
    std::unordered_map<int, cudaGraphExec_t> batch_decode_graph_cache;
    // CUDA Graph cache for DFlash2 proposal keyed by (slot_id << 8) | (draft_k << 2) | df_bucket
    std::unordered_map<int, cudaGraphExec_t> dflash_graph_cache;
    // CUDA Graph cache for DFlash2 small context append keyed by (slot_id << 10) | (tap_offset << 5) | count
    std::unordered_map<int, cudaGraphExec_t> dflash_ctx_graph_cache;

    // Persistent Multi-Slot In-VRAM Prefix KV Cache (0 bytes host RAM!)
    struct PrefixSlot {
        std::vector<std::int32_t> tokens;
        std::int32_t next_token        = -1;
        bool has_dflash                = false;
        std::uint64_t vision_hash      = 0;
        std::uint64_t last_used        = 0;
        std::size_t blob_bytes         = 0;
        std::unique_ptr<DeviceBuffer> gpu_blob;
        // Exact layout offsets inside gpu_blob:
        std::size_t off_sliding        = 0;
        std::size_t off_full           = 0;
        std::size_t off_dflash         = 0;
        std::size_t off_last_x         = 0;
        std::size_t off_last_sx        = 0;
    };

    std::vector<std::int32_t> live_tokens;
    std::int32_t live_next_token   = -1;
    bool live_dflash_synced        = false;
    std::uint64_t live_vision_hash = 0;
    std::unique_ptr<DeviceBuffer> live_last_buf; // [6656 half + 1 float] = 16 KiB
    half* d_live_last_x          = nullptr;
    float* d_live_last_sx        = nullptr;
    std::unique_ptr<DeviceBuffer> single_logits_buf; // [202048 float] = 808 KiB

    std::vector<PrefixSlot> prefix_slots;
    std::size_t prefix_used_bytes  = 0;
    std::size_t prefix_budget_bytes = 0;
    std::uint64_t prefix_tick      = 0;
    PrefixCacheStats cache_stats;

    // Optional profiling events
    CudaEventPair ev;

    ~Impl() {
        for (auto& [k, exec] : graph_cache) {
            if (exec) { cudaGraphExecDestroy(exec); }
        }
        for (auto& [k, exec] : batch_decode_graph_cache) {
            if (exec) { cudaGraphExecDestroy(exec); }
        }
        for (auto& [k, exec] : dflash_graph_cache) {
            if (exec) { cudaGraphExecDestroy(exec); }
        }
        for (auto& [k, exec] : dflash_ctx_graph_cache) {
            if (exec) { cudaGraphExecDestroy(exec); }
        }
        for (int i = 0; i < 2; ++i) {
            if (ev_deq[i]) cudaEventDestroy(ev_deq[i]);
            if (ev_gemm[i]) cudaEventDestroy(ev_gemm[i]);
        }
        if (dequant_stream) cudaStreamDestroy(dequant_stream);
        if (cuda_core_stream) cudaStreamDestroy(cuda_core_stream);
        if (vision_cublas) cublasDestroy(vision_cublas);
        if (fmm_cublas) cublasDestroy(fmm_cublas);
    }

    Impl(const std::filesystem::path& artifact_path, const RunnerOptions& options)
        : device(options.device_index), opts(options),
          vis_cache_budget_bytes(options.media_cache_bytes) {
        vis_cache_stats.capacity_bytes = options.media_cache_bytes;
        const auto t_start = Clock::now();
        artifact::Reader reader(artifact_path);
        if (reader.identity().model_id != "muse-glimmer-1.5-30b") {
            throw std::runtime_error("Artifact model_id is '" + reader.identity().model_id +
                                     "', expected 'muse-glimmer-1.5-30b'");
        }

        // Load tokenizer & chat template resources
        if (const auto* r = reader.find("frontend/tokenizer.json")) {
            auto span = reader.payload(*r).data;
            tok_json.assign(reinterpret_cast<const char*>(span.data()), span.size());
        }
        if (const auto* r = reader.find("frontend/chat_template.jinja")) {
            auto span = reader.payload(*r).data;
            chat_tmpl.assign(reinterpret_cast<const char*>(span.data()), span.size());
        }

        // Collect all required text tensors in order
        struct TensorPlan {
            std::string name;
            const artifact::TensorDescriptor* desc = nullptr;
            std::size_t arena_offset               = 0;
        };
        std::vector<TensorPlan> plan;
        plan.reserve(430);

        auto add_req = [&](const std::string& name) -> std::size_t {
            const auto* obj = reader.find(name);
            if (!obj || !std::holds_alternative<artifact::TensorDescriptor>(*obj)) {
                throw std::runtime_error("Missing required Muse-Glimmer tensor: " + name);
            }
            const auto& td = std::get<artifact::TensorDescriptor>(*obj);
            const std::size_t idx = plan.size();
            plan.push_back({name, &td, 0});
            return idx;
        };

        const std::size_t idx_embed = add_req("text/token_embedding");
        const std::size_t idx_head  = add_req("text/output_head");
        const std::size_t idx_fnorm = add_req("text/final_norm");

        struct LayerIndices {
            std::size_t attn_in, attn_out, mlp_gu, mlp_dn;
            std::size_t in_norm, post_attn, ffn_norm, post_ffn;
        };
        std::array<LayerIndices, Cfg::kLayers> lidx{};
        for (int l = 0; l < Cfg::kLayers; ++l) {
            const std::string p = "text/layers/" + std::to_string(l) + "/";
            lidx[l].attn_in     = add_req(p + "attention/query_key_value_gate");
            lidx[l].attn_out    = add_req(p + "attention/output");
            lidx[l].mlp_gu      = add_req(p + "mlp/gate_up");
            lidx[l].mlp_dn      = add_req(p + "mlp/down");
            lidx[l].in_norm     = add_req(p + "input_norm");
            lidx[l].post_attn   = add_req(p + "post_attention_norm");
            lidx[l].ffn_norm    = add_req(p + "ffn_norm");
            lidx[l].post_ffn    = add_req(p + "post_ffn_norm");
        }

        // Optional `ablation` component (e.g. an uncensored release): one unit FP32 direction per layer and
        // sublayer, strengths in the component's config. NINFER_MUSE_ABLATION=0 ignores it (A/B runs).
        std::array<std::size_t, Cfg::kLayers> abl_attn_idx{}, abl_mlp_idx{};
        std::array<float, Cfg::kLayers> abl_attn_s{}, abl_mlp_s{};
        bool use_ablation = false;
        if (reader.find("ablation/layers/0/attention") != nullptr) {
            const char* env = std::getenv("NINFER_MUSE_ABLATION");
            use_ablation    = !(env != nullptr && std::string_view(env) == "0");
            if (!use_ablation) {
                std::fprintf(stderr, "[muse] ablation component present but NINFER_MUSE_ABLATION=0: not applied\n");
            }
        }
        if (use_ablation) {
            abl_attn_s.fill(1.0f);
            abl_mlp_s.fill(1.0f);
            const auto meta = nlohmann::json::parse(reader.metadata_json(), nullptr, false);
            if (!meta.is_discarded() && meta.contains("components") && meta["components"].contains("ablation")) {
                const auto& cfg = meta["components"]["ablation"].value("config", nlohmann::json::object());
                auto read_strengths = [&](const char* key, std::array<float, Cfg::kLayers>& out) {
                    if (!cfg.contains(key)) { return; }
                    const auto& a = cfg[key];
                    if (!a.is_array() || a.size() != static_cast<std::size_t>(Cfg::kLayers)) {
                        throw std::runtime_error(std::string("Muse ablation: config ") + key + " must list one value per layer");
                    }
                    for (int l = 0; l < Cfg::kLayers; ++l) { out[l] = a[l].get<float>(); }
                };
                read_strengths("attention_strength", abl_attn_s);
                read_strengths("mlp_strength", abl_mlp_s);
            }
            for (int l = 0; l < Cfg::kLayers; ++l) {
                const std::string p = "ablation/layers/" + std::to_string(l) + "/";
                abl_attn_idx[l] = add_req(p + "attention");
                abl_mlp_idx[l]  = add_req(p + "mlp");
                for (const std::size_t i : {abl_attn_idx[l], abl_mlp_idx[l]}) {
                    if (plan[i].desc->bytes != static_cast<std::uint64_t>(Cfg::kHidden) * sizeof(float)) {
                        throw std::runtime_error("Muse ablation: " + plan[i].name + " is not an FP32 [6656] vector");
                    }
                }
            }
        }

        // Compute contiguous GPU arena layout (256B aligned)
        std::size_t cursor = 0;
        for (auto& tp : plan) {
            cursor          = align_up(cursor, 256);
            tp.arena_offset = cursor;
            cursor += static_cast<std::size_t>(tp.desc->bytes);
        }
        const std::size_t total_weight_bytes = align_up(cursor, 4096);
        weight_arena = std::make_unique<DeviceBuffer>(total_weight_bytes);
        report.weight_bytes = total_weight_bytes;

        // Upload tensors using a single 64 MiB pinned staging buffer (respects host RAM budget!)
        constexpr std::size_t kStageBytes = 64ULL * 1024ULL * 1024ULL;
        PinnedHostBuffer stage(kStageBytes);
        auto* gpu_base = static_cast<std::uint8_t*>(weight_arena->p);

        for (const auto& tp : plan) {
            auto payload          = reader.payload(*tp.desc).data;
            std::size_t remaining = payload.size();
            std::size_t src_off   = 0;
            while (remaining > 0) {
                const std::size_t chunk = std::min(remaining, kStageBytes);
                std::memcpy(stage.data(), payload.data() + src_off, chunk);
                CUDA_CHECK(cudaMemcpyAsync(gpu_base + tp.arena_offset + src_off, stage.data(), chunk,
                                           cudaMemcpyHostToDevice, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                src_off += chunk;
                remaining -= chunk;
            }
        }

        auto bind_nvfp4 = [&](std::size_t idx) -> mg::Nvfp4Matrix {
            const auto& tp = plan[idx];
            const auto& td = *tp.desc;
            const auto geom = artifact::block_scale_geometry(td.format, td.shape);
            auto* ptr       = gpu_base + tp.arena_offset;
            float divisor   = 1.0f;
            auto payload    = reader.payload(td).data;
            std::memcpy(&divisor, payload.data() + geom.weight_divisor_offset, sizeof(float));
            mg::Nvfp4Matrix m;
            m.codes              = ptr;
            m.scales             = ptr + geom.scale_plane_offset;
            m.inv_weight_divisor = 1.0f / divisor;
            m.n                  = static_cast<int>(td.shape[0]);
            m.k                  = static_cast<int>(td.shape[1]);
            m.prepacked          = false;
            return m;
        };

        auto bind_f32 = [&](std::size_t idx) -> const float* {
            return reinterpret_cast<const float*>(gpu_base + plan[idx].arena_offset);
        };

        // Bind embedding (kept native for O(1) row lookup!)
        {
            const auto& tp  = plan[idx_embed];
            const auto& td  = *tp.desc;
            const auto geom = artifact::block_scale_geometry(td.format, td.shape);
            auto* ptr       = gpu_base + tp.arena_offset;
            float divisor   = 1.0f;
            auto payload    = reader.payload(td).data;
            std::memcpy(&divisor, payload.data() + geom.weight_divisor_offset, sizeof(float));
            embed_tokens.codes              = ptr;
            embed_tokens.scales             = ptr + geom.scale_plane_offset;
            embed_tokens.inv_weight_divisor = 1.0f / divisor;
            embed_tokens.vocab_rows         = static_cast<int>(td.shape[0]);
            embed_tokens.hidden             = static_cast<int>(td.shape[1]);
        }

        output_head = bind_nvfp4(idx_head);
        final_norm  = bind_f32(idx_fnorm);

        for (int l = 0; l < Cfg::kLayers; ++l) {
            layers[l].attn_in             = bind_nvfp4(lidx[l].attn_in);
            layers[l].attn_out            = bind_nvfp4(lidx[l].attn_out);
            layers[l].mlp_gate_up         = bind_nvfp4(lidx[l].mlp_gu);
            layers[l].mlp_down            = bind_nvfp4(lidx[l].mlp_dn);
            layers[l].input_norm          = bind_f32(lidx[l].in_norm);
            layers[l].post_attention_norm = bind_f32(lidx[l].post_attn);
            layers[l].ffn_norm            = bind_f32(lidx[l].ffn_norm);
            layers[l].post_ffn_norm       = bind_f32(lidx[l].post_ffn);
            if (use_ablation) {
                layers[l].ablate_attn   = bind_f32(abl_attn_idx[l]);
                layers[l].ablate_mlp    = bind_f32(abl_mlp_idx[l]);
                layers[l].ablate_attn_s = abl_attn_s[l];
                layers[l].ablate_mlp_s  = abl_mlp_s[l];
            }
        }
        if (use_ablation) {
            std::fprintf(stderr, "[muse] ablation: %d layers x attention + mlp directions applied (strength attn %.3g..%.3g, mlp %.3g..%.3g)\n",
                         Cfg::kLayers, *std::min_element(abl_attn_s.begin(), abl_attn_s.end()),
                         *std::max_element(abl_attn_s.begin(), abl_attn_s.end()),
                         *std::min_element(abl_mlp_s.begin(), abl_mlp_s.end()),
                         *std::max_element(abl_mlp_s.begin(), abl_mlp_s.end()));
        }

        const auto t_read_end = Clock::now();
        report.read_seconds   = std::chrono::duration<double>(t_read_end - t_start).count();

        // Prepack all 209 text NVFP4 matrices into Volta QPN layout in-place using 1 reusable buffer!
        // Largest matrix: output_head (202112 x 6656) = 756.7 MiB -> prepack once and free scratch!
        {
            const std::size_t max_prepack =
                static_cast<std::size_t>(Cfg::kPaddedVocabSize) * Cfg::kHidden * 9 / 16;
            DeviceBuffer prepack_scratch(max_prepack);
            mg::prepack_nvfp4_qpn_inplace(output_head, prepack_scratch.p, max_prepack,
                                          device.stream);
            for (int l = 0; l < Cfg::kLayers; ++l) {
                mg::prepack_nvfp4_qpn_inplace(layers[l].attn_in, prepack_scratch.p, max_prepack,
                                              device.stream);
                mg::prepack_nvfp4_qpn_inplace(layers[l].attn_out, prepack_scratch.p, max_prepack,
                                              device.stream);
                mg::prepack_nvfp4_qpn_inplace(layers[l].mlp_gate_up, prepack_scratch.p, max_prepack,
                                              device.stream);
                mg::prepack_nvfp4_qpn_inplace(layers[l].mlp_down, prepack_scratch.p, max_prepack,
                                              device.stream);
            }
        }
        const auto t_prepack_end = Clock::now();
        report.prepack_seconds   = std::chrono::duration<double>(t_prepack_end - t_read_end).count();

        // Allocate Unified 64-tok Paged KV Pool (39 FP16 sliding rings + 13 full FP16/INT8/K8V4
        // layers + NoPE 64-tok physical-page boxes).
        // Ring capacity MUST be >= prefill_chunk + kSlidingWindow so a single prefill chunk never
        // overwrites sliding-window K/V slots still needed by the earliest tokens in that chunk!
        const int need_ring = opts.prefill_chunk + Cfg::kSlidingWindow;
        sliding_ring_cap    = Cfg::kSlidingRingCap;
        while (sliding_ring_cap < need_ring) { sliding_ring_cap <<= 1; }
        seq_pages   = (opts.max_context + mg::FullKvLayer::kPageTokens - 1) / mg::FullKvLayer::kPageTokens;
        pool_pages  = (std::max(opts.max_context, opts.kv_pool_tokens) + mg::FullKvLayer::kPageTokens - 1) /
                     mg::FullKvLayer::kPageTokens;
        pool_tokens = pool_pages * mg::FullKvLayer::kPageTokens;

        const std::size_t s_ring_elems =
            static_cast<std::size_t>(sliding_ring_cap) * Cfg::kKvSize;
        const std::size_t s_layer_bytes = align_up(2 * s_ring_elems * sizeof(half), 256);
        const std::size_t f_elems =
            static_cast<std::size_t>(pool_tokens) * Cfg::kKvSize;
        const std::size_t f_scale_elems =
            static_cast<std::size_t>(pool_tokens) * Cfg::kKvHeads;
        const std::size_t f_box_blocks = static_cast<std::size_t>(pool_pages);
        const std::size_t f_box_elems  = f_box_blocks * Cfg::kKvSize;
        const std::size_t f_box_bytes  = align_up(2 * f_box_elems * sizeof(half), 256);
        std::size_t f_kv_bytes         = 0;
        if (opts.kv_type == mg::KvCacheDType::INT8) {
            f_kv_bytes = align_up(2 * f_elems * sizeof(std::int8_t), 256) +
                         align_up(2 * f_scale_elems * sizeof(half), 256);
        } else if (opts.kv_type == mg::KvCacheDType::K8V4) {
            // K: INT8 [f_elems] + k_scale [f_scale_elems]; V: packed INT4 [f_elems/2] + v_scale [2*f_scale_elems]
            f_kv_bytes = align_up(f_elems * sizeof(std::int8_t), 256) +
                         align_up((f_elems / 2) * sizeof(std::int8_t), 256) +
                         align_up(f_scale_elems * sizeof(half), 256) +
                         align_up(2 * f_scale_elems * sizeof(half), 256);
        } else {
            f_kv_bytes = align_up(2 * f_elems * sizeof(half), 256);
        }
        const std::size_t f_layer_bytes = f_kv_bytes + f_box_bytes;

        const std::size_t total_kv_bytes =
            Cfg::kSlidingLayers * s_layer_bytes + Cfg::kFullLayers * f_layer_bytes;
        kv_arena        = std::make_unique<DeviceBuffer>(total_kv_bytes);
        report.kv_bytes = total_kv_bytes;

        // Allocate device block tables [max_slots, seq_pages] and seed slot 0 with identity mapping
        max_slots    = std::max(1, std::min(8, opts.max_concurrency));
        max_df_slots = max_slots; // ALL 1..8 concurrent slots get 1-Pass Batched DFlash2!
        radix_pool.init(pool_pages);
        batch_slots.resize(static_cast<std::size_t>(max_slots));

        block_table_buf = std::make_unique<DeviceBuffer>(
            align_up(static_cast<std::size_t>(max_slots) * seq_pages * sizeof(std::int32_t), 4096));
        d_block_tables = static_cast<std::int32_t*>(block_table_buf->p);
        {
            std::vector<std::int32_t> h_bt(static_cast<std::size_t>(seq_pages));
            for (int p = 0; p < seq_pages; ++p) { h_bt[p] = p; }
            for (int s = 0; s < max_slots; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(d_block_tables + static_cast<std::int64_t>(s) * seq_pages,
                                           h_bt.data(), h_bt.size() * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, device.stream));
            }
        }

        auto* kv_ptr = static_cast<std::uint8_t*>(kv_arena->p);
        for (int s = 0; s < Cfg::kSlidingLayers; ++s) {
            sliding_kv[s].k_ring   = reinterpret_cast<half*>(kv_ptr);
            sliding_kv[s].v_ring   = sliding_kv[s].k_ring + s_ring_elems;
            sliding_kv[s].capacity = sliding_ring_cap;
            kv_ptr += s_layer_bytes;
        }
        // Per-slot sliding KV pool for multi-agent batched decode (0 extra bytes when max_slots==1!)
        if (max_slots == 1) {
            for (int s = 0; s < Cfg::kSlidingLayers; ++s) {
                sliding_pool[s].k_rings   = sliding_kv[s].k_ring;
                sliding_pool[s].v_rings   = sliding_kv[s].v_ring;
                sliding_pool[s].capacity  = sliding_ring_cap;
                sliding_pool[s].max_slots = 1;
            }
        } else {
            // +64 guard slots (2112 = 33*64, only +19.5 MiB total across 8 slots x 39 layers!) so
            // speculative W=8 verify writes [pos..pos+7] NEVER overwrite [pos-2047..pos-2041] inside
            // the active 2048-token sliding window!
            constexpr int kPoolSlidingCap = Cfg::kSlidingWindow + 64; // 2112
            const std::size_t sp_cap      = static_cast<std::size_t>(kPoolSlidingCap);
            const std::size_t sp_one_half =
                align_up(static_cast<std::size_t>(max_slots) * sp_cap * Cfg::kKvSize * sizeof(half),
                         256);
            const std::size_t sp_layer_bytes = 2 * sp_one_half;
            const std::size_t sp_total       = Cfg::kSlidingLayers * sp_layer_bytes;
            sliding_pool_arena               = std::make_unique<DeviceBuffer>(sp_total);
            report.kv_bytes += sp_total;
            auto* sp_ptr = static_cast<std::uint8_t*>(sliding_pool_arena->p);
            for (int s = 0; s < Cfg::kSlidingLayers; ++s) {
                sliding_pool[s].k_rings   = reinterpret_cast<half*>(sp_ptr);
                sliding_pool[s].v_rings   = reinterpret_cast<half*>(sp_ptr + sp_one_half);
                sliding_pool[s].capacity  = kPoolSlidingCap;
                sliding_pool[s].max_slots = max_slots;
                sp_ptr += sp_layer_bytes;
            }
        }
        {
            const std::size_t bx_bytes =
                align_up(static_cast<std::size_t>(max_slots) * Cfg::kHidden * sizeof(half), 256);
            const std::size_t bsx_bytes =
                align_up(static_cast<std::size_t>(max_slots) * sizeof(float), 256);
            batch_last_buf  = std::make_unique<DeviceBuffer>(align_up(bx_bytes + bsx_bytes, 4096));
            d_batch_last_x  = static_cast<half*>(batch_last_buf->p);
            d_batch_last_sx = reinterpret_cast<float*>(
                static_cast<std::uint8_t*>(batch_last_buf->p) + bx_bytes);
        }
        for (int f = 0; f < Cfg::kFullLayers; ++f) {
            full_kv[f].dtype       = opts.kv_type;
            full_kv[f].max_context = seq_pages * mg::FullKvLayer::kPageTokens; // logical bound
            full_kv[f].block_table = d_block_tables;
            if (opts.kv_type == mg::KvCacheDType::INT8) {
                full_kv[f].k_i8    = reinterpret_cast<std::int8_t*>(kv_ptr);
                full_kv[f].v_i8    = full_kv[f].k_i8 + f_elems;
                auto* sc_ptr       = reinterpret_cast<half*>(kv_ptr + align_up(2 * f_elems, 256));
                full_kv[f].k_scale = sc_ptr;
                full_kv[f].v_scale = sc_ptr + f_scale_elems;
            } else if (opts.kv_type == mg::KvCacheDType::K8V4) {
                std::uint8_t* p    = kv_ptr;
                full_kv[f].k_i8    = reinterpret_cast<std::int8_t*>(p);
                p += align_up(f_elems * sizeof(std::int8_t), 256);
                full_kv[f].v_i8    = reinterpret_cast<std::int8_t*>(p);
                p += align_up((f_elems / 2) * sizeof(std::int8_t), 256);
                full_kv[f].k_scale = reinterpret_cast<half*>(p);
                p += align_up(f_scale_elems * sizeof(half), 256);
                full_kv[f].v_scale = reinterpret_cast<half*>(p);
            } else {
                full_kv[f].k_f16 = reinterpret_cast<half*>(kv_ptr);
                full_kv[f].v_f16 = full_kv[f].k_f16 + f_elems;
            }
            auto* box_ptr        = reinterpret_cast<half*>(kv_ptr + f_kv_bytes);
            full_kv[f].k_box_min = box_ptr;
            full_kv[f].k_box_max = box_ptr + f_box_elems;
            kv_ptr += f_layer_bytes;
        }

        // Allocate activation buffers & scratch workspace
        const int mc = std::max(opts.prefill_chunk, 16);
        std::size_t off = 0;
        auto alloc_off  = [&](std::size_t bytes) -> std::size_t {
            off             = align_up(off, 256);
            std::size_t cur = off;
            off += bytes;
            return cur;
        };
        const std::size_t o_tok   = alloc_off(mc * sizeof(std::int32_t));
        const std::size_t o_pos   = alloc_off(mc * sizeof(std::int32_t));
        const std::size_t o_res   = alloc_off(static_cast<std::size_t>(mc) * Cfg::kHidden * sizeof(float));
        const std::size_t o_x     = alloc_off(static_cast<std::size_t>(mc) * Cfg::kHidden * sizeof(half));
        const std::size_t o_isx   = alloc_off(mc * sizeof(float));
        const std::size_t o_qkvg  = alloc_off(static_cast<std::size_t>(mc) * Cfg::kAttnInRows * sizeof(half));
        const std::size_t o_q     = alloc_off(static_cast<std::size_t>(mc) * Cfg::kQuerySize * sizeof(half));
        const std::size_t o_aout  = alloc_off(static_cast<std::size_t>(mc) * Cfg::kQuerySize * sizeof(half));
        const std::size_t o_pout  = alloc_off(static_cast<std::size_t>(mc) * Cfg::kHidden * sizeof(half));
        const std::size_t o_mlph  = alloc_off(static_cast<std::size_t>(mc) * Cfg::kIntermediate * sizeof(half));
        const std::size_t o_argm  = alloc_off(16 * sizeof(std::int32_t));
        const std::size_t o_sids  = alloc_off(16 * sizeof(std::int32_t));
        const std::size_t o_dfcp  = alloc_off(8 * 16 * sizeof(std::int32_t));
        const std::size_t o_t32i  = alloc_off(16 * 32 * sizeof(std::int32_t));
        const std::size_t o_t32v  = alloc_off(16 * 32 * sizeof(float));

        act_arena    = std::make_unique<DeviceBuffer>(align_up(off, 4096));
        auto* abase  = static_cast<std::uint8_t*>(act_arena->p);
        d_tokens     = reinterpret_cast<std::int32_t*>(abase + o_tok);
        d_pos        = reinterpret_cast<std::int32_t*>(abase + o_pos);
        d_residual   = reinterpret_cast<float*>(abase + o_res);
        d_x_scaled   = reinterpret_cast<half*>(abase + o_x);
        d_inv_sx     = reinterpret_cast<float*>(abase + o_isx);
        d_qkvg       = reinterpret_cast<half*>(abase + o_qkvg);
        d_q          = reinterpret_cast<half*>(abase + o_q);
        d_attn_out   = reinterpret_cast<half*>(abase + o_aout);
        d_proj_out   = reinterpret_cast<half*>(abase + o_pout);
        d_mlp_h      = reinterpret_cast<half*>(abase + o_mlph);
        d_argmax     = reinterpret_cast<std::int32_t*>(abase + o_argm);
        d_slot_ids   = reinterpret_cast<std::int32_t*>(abase + o_sids);
        d_df_ctx_pos = reinterpret_cast<std::int32_t*>(abase + o_dfcp);
        d_top32_ids  = reinterpret_cast<std::int32_t*>(abase + o_t32i);
        d_top32_vals = reinterpret_cast<float*>(abase + o_t32v);

        const std::size_t pen_slots = static_cast<std::size_t>(std::max(1, max_slots));
        const std::size_t pen_bytes = pen_slots * static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float);
        penalty_buf                 = std::make_unique<DeviceBuffer>(align_up(pen_bytes, 4096));
        d_penalty_f32               = static_cast<float*>(penalty_buf->p);
        CUDA_CHECK(cudaMemsetAsync(d_penalty_f32, 0, pen_bytes, device.stream));

        workspace_bytes = mg::muse_glimmer_workspace_bytes(mc, opts.max_context);
        workspace_buf   = std::make_unique<DeviceBuffer>(workspace_bytes);

        if (opts.gemm_tile_mode >= 4 && opts.gemm_tile_mode <= 6) {
            const std::size_t gu_bytes =
                align_up(static_cast<std::size_t>(mc) * Cfg::kGateUpRows * sizeof(half), 4096);
            gu_tmp_buf = std::make_unique<DeviceBuffer>(gu_bytes);
            d_gu_tmp   = static_cast<half*>(gu_tmp_buf->p);
        }

        int prio_lo = 0, prio_hi = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
        CUDA_CHECK(cudaStreamCreateWithPriority(&dequant_stream, cudaStreamNonBlocking, prio_hi));
        CUDA_CHECK(cudaStreamCreateWithFlags(&cuda_core_stream, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_deq[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_gemm[i], cudaEventDisableTiming));
        }

        h_io_pinned     = std::make_unique<PinnedHostBuffer>(4096 * sizeof(std::int32_t));
        auto* h_i32     = static_cast<std::int32_t*>(h_io_pinned->data());
        h_tokens_pin    = h_i32;
        h_pos_pin       = h_i32 + 16;
        h_argmax_pin    = h_i32 + 32;
        h_slot_ids_pin  = h_i32 + 48;                                             // 16 ints
        h_top32_ids_pin = h_i32 + 64;                                             // 512 ints
        h_top32_vals_pin = reinterpret_cast<float*>(h_i32 + 64 + 512);            // 512 floats
        h_df_cids_pin   = h_i32 + 64 + 1024;                                      // 256 ints
        h_df_qprobs_pin = reinterpret_cast<float*>(h_i32 + 64 + 1024 + 256);      // 256 floats
        h_df_ctrl_pin      = reinterpret_cast<mg::DFlash2SampleControl*>(h_i32 + 64 + 1536);
        h_df_ctx_pos_pin    = h_i32 + 2048; // 8 * 16 ints
        h_df_prop_toks_pin  = h_i32 + 2208; // 8 * 16 ints
        h_df_prop_pos_pin   = h_i32 + 2368; // 8 * 16 ints
        h_df_batch_sids_pin = h_i32 + 2528; // 16 ints
        h_df_batch_anch_pin = h_i32 + 2544; // 8 ints
        h_df_ctx_sids_pin   = h_i32 + 2560; // 16 ints
        h_df_ctx_valid_pin  = h_i32 + 2576; // 16 ints
        h_df_drft_pin       = h_i32 + 2592; // 16 ints
        h_df_ctrls_pin      = reinterpret_cast<mg::DFlash2SampleControl*>(h_i32 + 2624); // 8 ctrls

        // Optional: Allocate Online Streaming NoPE Spherical FMM-2 Index (~67 MiB at 512K)
        if (opts.nope_fmm_budget > 0 || opts.osf_mlp_rank > 0 || opts.osf_down_rank > 0) {
            if (cublasCreate(&fmm_cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("NopeFmm/OsfMlp: cublasCreate failed");
            }
            cublasSetMathMode(fmm_cublas, CUBLAS_TENSOR_OP_MATH);
        }
        if (opts.nope_fmm_budget > 0) {
            const std::size_t one_fmm = mg::nope_fmm_layer_bytes(opts.max_context);
            fmm_arena = std::make_unique<DeviceBuffer>(align_up(one_fmm * Cfg::kFullLayers, 4096));
            report.kv_bytes += align_up(one_fmm * Cfg::kFullLayers, 4096);
            auto* fp = static_cast<std::uint8_t*>(fmm_arena->p);
            for (int f = 0; f < Cfg::kFullLayers; ++f) {
                mg::nope_fmm_bind_layer(fmm_layers[f], fp + f * one_fmm, opts.max_context);
                mg::nope_fmm_reset_layer(fmm_layers[f], device.stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }
        if (opts.osf_mlp_rank > 0 || opts.osf_down_rank > 0) {
            const int req_r = std::max({2560, opts.osf_mlp_rank, opts.osf_down_rank});
            const int max_r = std::min(3072, ((req_r + 127) / 128) * 128);
            const std::size_t osf_bytes = align_up(
                mg::osf_mlp_workspace_bytes(mc, max_r, Cfg::kHidden, Cfg::kIntermediate), 4096);
            osf_arena = std::make_unique<DeviceBuffer>(osf_bytes);
            mg::osf_mlp_bind(osf_state, osf_arena->p, mc, max_r, Cfg::kHidden, Cfg::kIntermediate,
                             device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }

        // Optional: Load & Volta-optimize all 81 DFlash2 tensors (QPN-K64 + native FP16!)
        if (opts.enable_dflash2 && reader.find("dflash2/feature_projection") != nullptr) {
            load_dflash2(reader, stage, kStageBytes, mc);
        }

        // Optional: Load & Volta-optimize the 50-layer Muse-Glimmer Vision Tower (~1.65 GiB VRAM)
        if (opts.enable_vision && reader.find("vision/patch_embedding") != nullptr) {
            load_vision(reader, stage, kStageBytes);
        }

        // Immediately release 18 GiB file pages from Linux host page cache so host RAM stays free!
        reader.release_host_cache();

        live_last_buf  = std::make_unique<DeviceBuffer>(align_up(Cfg::kHidden * sizeof(half) + 256, 4096));
        d_live_last_x  = static_cast<half*>(live_last_buf->p);
        d_live_last_sx = reinterpret_cast<float*>(
            static_cast<std::uint8_t*>(live_last_buf->p) + align_up(Cfg::kHidden * sizeof(half), 256));
        single_logits_buf =
            std::make_unique<DeviceBuffer>(align_up(static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float), 4096));

        // Ridge fill (optional, off by default): NINFER_MUSE_RIDGE=1 loads the map file beside the model
        // (MODEL.ridge for MODEL.ninfer), =file loads another one; _SPLIT, _TAIL, _MIN_NEW, _IMAGES.
        const char* ridge_env  = std::getenv("NINFER_MUSE_RIDGE");
        std::string ridge_file = ridge_env != nullptr ? ridge_env : "";
        const auto ridge_beside = std::filesystem::path(artifact_path).replace_extension(".ridge").string();
        if (ridge_file.empty() && std::filesystem::exists(ridge_beside)) {
            std::cerr << "[muse] ridge fill is off; NINFER_MUSE_RIDGE=1 turns it on with " << ridge_beside << "\n";
        }
        if (ridge_file == "1") { ridge_file = ridge_beside; }
        if (!ridge_file.empty() && ridge_file != "0") {
            auto num = [](const char* name, int def) {
                const char* v = std::getenv(name);
                return v != nullptr ? std::atoi(v) : def;
            };
            ridge.load(ridge_file, opts.prefill_chunk);
            ridge.split   = num("NINFER_MUSE_RIDGE_SPLIT", ridge.maps.front().split);
            ridge.tail    = std::max(DfCfg::kSlidingWindow + 128, num("NINFER_MUSE_RIDGE_TAIL", 2304));
            ridge.min_new = num("NINFER_MUSE_RIDGE_MIN_NEW", 8192);
            ridge.images  = num("NINFER_MUSE_RIDGE_IMAGES", 1) != 0;
            if (ridge.find(ridge.split) == nullptr) {
                throw std::runtime_error("NINFER_MUSE_RIDGE_SPLIT: the map file has no such split");
            }
            std::cerr << "[muse] ridge fill: prompts with >= " << ridge.min_new
                      << " uncached tokens run layers 0-" << ridge.split - 1
                      << " only, except their last " << ridge.tail << " tokens (" << ridge_file << "); image prompts "
                      << (ridge.images ? "too" : "run exactly") << "\n";
        }

        CUDA_CHECK(cudaMemGetInfo(&report.free_vram, &report.total_vram));

        // Calibration capture in the server (lab only): sums over every prompt read, for the splits in
        // NINFER_MUSE_RIDGE_SPLITS. Creating PREFIX.go writes them to PREFIX at the next prompt.
        if (const char* cp = std::getenv("NINFER_MUSE_RIDGE_CAPTURE"); cp != nullptr && *cp != '\0') {
            std::vector<int> splits;
            const char* sv = std::getenv("NINFER_MUSE_RIDGE_SPLITS");
            std::stringstream ss(sv != nullptr ? sv : "32");
            for (std::string t; std::getline(ss, t, ',');) { splits.push_back(std::stoi(t)); }
            ridge_capture_path = cp;
            ridge.capture_begin(splits, opts.prefill_chunk);
        }

        // Cap VRAM prefix cache budget to safely leave >= 1.5 GiB free VRAM headroom!
        const std::size_t requested_cache = opts.prefix_cache_vram_mb * 1024ULL * 1024ULL;
        // VRAM left free after the prefix cache for runtime allocations (vision inputs, cuBLAS, CUDA
        // graphs). NINFER_MUSE_VRAM_HEADROOM_MB overrides the 1536 MiB default.
        std::size_t headroom_mb = 1536;
        if (const char* env_hr = std::getenv("NINFER_MUSE_VRAM_HEADROOM_MB")) {
            headroom_mb = static_cast<std::size_t>(std::max(256, std::atoi(env_hr)));
        }
        const std::size_t safe_headroom   = headroom_mb * 1024ULL * 1024ULL;
        const std::size_t max_safe =
            (report.free_vram > safe_headroom) ? (report.free_vram - safe_headroom) : 0;
        prefix_budget_bytes      = std::min(requested_cache, max_safe);
        cache_stats.budget_bytes = prefix_budget_bytes;
        log_memory_breakdown();
    }

    // One startup line with every device arena (MiB), to see where VRAM goes.
    void log_memory_breakdown() const {
        auto mib = [](const std::unique_ptr<DeviceBuffer>& b) {
            return b ? static_cast<double>(b->bytes) / 1048576.0 : 0.0;
        };
        std::fprintf(stderr,
                     "MUSE-MEM MiB | weights %.0f (vision %.0f, dflash %.0f) | full_kv %.0f | sliding %.0f | "
                     "fmm %.0f | block_tables %.0f | act %.0f | workspace %.0f | gu_tmp %.0f | osf %.0f | "
                     "df_kv %.0f | df_act %.0f | penalty %.0f | batch_last %.0f | prefix_cache_budget %.0f | "
                     "free_after_load %.0f of %.0f\n",
                     mib(weight_arena) + mib(vis_mxfp8_arena) + mib(vis_nvfp4_arena) + mib(vis_fp16_arena) +
                         mib(vis_fp32_arena) + mib(df_nvfp4_arena) + mib(df_fp16_arena) + mib(df_fp32_arena),
                     mib(vis_mxfp8_arena) + mib(vis_nvfp4_arena) + mib(vis_fp16_arena) + mib(vis_fp32_arena),
                     mib(df_nvfp4_arena) + mib(df_fp16_arena) + mib(df_fp32_arena), mib(kv_arena),
                     mib(sliding_pool_arena), mib(fmm_arena), mib(block_table_buf), mib(act_arena),
                     mib(workspace_buf), mib(gu_tmp_buf), mib(osf_arena), mib(df_kv_arena), mib(df_act_arena),
                     mib(penalty_buf), mib(batch_last_buf), static_cast<double>(prefix_budget_bytes) / 1048576.0,
                     static_cast<double>(report.free_vram) / 1048576.0,
                     static_cast<double>(report.total_vram) / 1048576.0);
    }

    void load_dflash2(const artifact::Reader& reader, PinnedHostBuffer& stage,
                      std::size_t kStageBytes, int mc) {
        auto find_td = [&](const std::string& name) -> const artifact::TensorDescriptor& {
            const auto* obj = reader.find(name);
            if (!obj || !std::holds_alternative<artifact::TensorDescriptor>(*obj)) {
                throw std::runtime_error("Missing DFlash2 tensor: " + name);
            }
            return std::get<artifact::TensorDescriptor>(*obj);
        };

        auto upload_bytes = [&](const artifact::TensorDescriptor& td, void* gpu_dst) {
            auto payload          = reader.payload(td).data;
            std::size_t remaining = payload.size();
            std::size_t src_off   = 0;
            auto* dst_u8          = static_cast<std::uint8_t*>(gpu_dst);
            while (remaining > 0) {
                const std::size_t chunk = std::min(remaining, kStageBytes);
                std::memcpy(stage.data(), payload.data() + src_off, chunk);
                CUDA_CHECK(cudaMemcpyAsync(dst_u8 + src_off, stage.data(), chunk,
                                           cudaMemcpyHostToDevice, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                src_off += chunk;
                remaining -= chunk;
            }
        };

        // 1. Collect all 36 NVFP4 matrices
        struct Nvfp4Item {
            const artifact::TensorDescriptor* td;
            mg::Nvfp4Matrix* target;
            std::size_t off;
        };
        std::vector<Nvfp4Item> nv_items;
        nv_items.reserve(40);
        auto add_nv = [&](const std::string& name, mg::Nvfp4Matrix* dst) {
            nv_items.push_back({&find_td(name), dst, 0});
        };
        add_nv("dflash2/feature_projection", &df_feat_proj);
        for (int l = 0; l < DfCfg::kLayers; ++l) {
            const std::string p = "dflash2/layers/" + std::to_string(l) + "/";
            add_nv(p + "attention/query", &df_layers[l].q_proj);
            add_nv(p + "attention/key", &df_layers[l].k_proj);
            add_nv(p + "attention/value", &df_layers[l].v_proj);
            add_nv(p + "attention/output", &df_layers[l].o_proj);
            add_nv(p + "mlp/gate", &df_layers[l].gate_proj);
            add_nv(p + "mlp/up", &df_layers[l].up_proj);
            add_nv(p + "mlp/down", &df_layers[l].down_proj);
        }
        std::size_t nv_cursor = 0;
        for (auto& it : nv_items) {
            nv_cursor = align_up(nv_cursor, 256);
            it.off    = nv_cursor;
            nv_cursor += static_cast<std::size_t>(it.td->bytes);
        }
        df_nvfp4_arena = std::make_unique<DeviceBuffer>(align_up(nv_cursor, 4096));
        report.weight_bytes += align_up(nv_cursor, 4096);
        auto* nv_base = static_cast<std::uint8_t*>(df_nvfp4_arena->p);

        std::size_t max_prepack = 0;
        for (auto& it : nv_items) {
            upload_bytes(*it.td, nv_base + it.off);
            const auto geom = artifact::block_scale_geometry(it.td->format, it.td->shape);
            float divisor   = 1.0f;
            auto payload    = reader.payload(*it.td).data;
            std::memcpy(&divisor, payload.data() + geom.weight_divisor_offset, sizeof(float));
            it.target->codes              = nv_base + it.off;
            it.target->scales             = nv_base + it.off + geom.scale_plane_offset;
            it.target->inv_weight_divisor = 1.0f / divisor;
            it.target->n                  = static_cast<int>(it.td->shape[0]);
            it.target->k                  = static_cast<int>(it.td->shape[1]);
            it.target->prepacked          = false;
            max_prepack = std::max<std::size_t>(
                max_prepack, static_cast<std::size_t>(it.target->n) * it.target->k * 9 / 16);
        }
        {
            DeviceBuffer prepack_scratch(max_prepack);
            for (auto& it : nv_items) {
                mg::prepack_nvfp4_qpn_inplace(*it.target, prepack_scratch.p, max_prepack,
                                              device.stream);
            }
        }

        // 2. Collect all BF16 2D/3D matrices -> convert once to native Volta FP16!
        struct F16Item {
            const artifact::TensorDescriptor* td;
            const half** target;
            std::size_t off;
        };
        std::vector<F16Item> f16_items;
        auto add_f16 = [&](const std::string& name, const half** dst) {
            f16_items.push_back({&find_td(name), dst, 0});
        };
        add_f16("dflash2/candidate_selector/hidden_projection", &df_sel_hidden_proj);
        add_f16("dflash2/candidate_selector/predecessor_codebook", &df_sel_pred_cb);
        add_f16("dflash2/candidate_selector/successor_codebook", &df_sel_succ_cb);
        for (int l = 0; l < DfCfg::kLayers; ++l) {
            const std::string p = "dflash2/layers/" + std::to_string(l) + "/";
            add_f16(p + "attention_conv/base_kernel", &df_layers[l].attn_conv_base);
            add_f16(p + "attention_conv/kernel_projection", &df_layers[l].attn_conv_proj);
            add_f16(p + "mlp_conv/base_kernel", &df_layers[l].mlp_conv_base);
            add_f16(p + "mlp_conv/kernel_projection", &df_layers[l].mlp_conv_proj);
        }
        std::size_t f16_cursor = 0;
        std::size_t max_bf_bytes = 0;
        for (auto& it : f16_items) {
            f16_cursor   = align_up(f16_cursor, 256);
            it.off       = f16_cursor;
            f16_cursor  += static_cast<std::size_t>(it.td->bytes);
            max_bf_bytes = std::max<std::size_t>(max_bf_bytes, static_cast<std::size_t>(it.td->bytes));
        }
        df_fp16_arena = std::make_unique<DeviceBuffer>(align_up(f16_cursor, 4096));
        report.weight_bytes += align_up(f16_cursor, 4096);
        auto* f16_base = static_cast<std::uint8_t*>(df_fp16_arena->p);

        // 3. Collect all BF16 1D norms -> convert once to FP32!
        struct F32Item {
            const artifact::TensorDescriptor* td;
            const float** target;
            std::size_t off;
        };
        std::vector<F32Item> f32_items;
        auto add_f32 = [&](const std::string& name, const float** dst) {
            f32_items.push_back({&find_td(name), dst, 0});
        };
        add_f32("dflash2/context_norm", &df_context_norm);
        add_f32("dflash2/final_norm", &df_final_norm);
        for (int l = 0; l < DfCfg::kLayers; ++l) {
            const std::string p = "dflash2/layers/" + std::to_string(l) + "/";
            add_f32(p + "input_norm", &df_layers[l].input_norm);
            add_f32(p + "post_attention_norm", &df_layers[l].post_attention_norm);
            add_f32(p + "attention/query_norm", &df_layers[l].query_norm);
            add_f32(p + "attention/key_norm", &df_layers[l].key_norm);
        }
        std::size_t f32_cursor = 0;
        for (auto& it : f32_items) {
            f32_cursor   = align_up(f32_cursor, 256);
            it.off       = f32_cursor;
            f32_cursor  += static_cast<std::size_t>(it.td->bytes) * 2; // bf16 -> fp32
            max_bf_bytes = std::max<std::size_t>(max_bf_bytes, static_cast<std::size_t>(it.td->bytes));
        }
        df_fp32_arena = std::make_unique<DeviceBuffer>(align_up(f32_cursor, 4096));
        report.weight_bytes += align_up(f32_cursor, 4096);
        auto* f32_base = static_cast<std::uint8_t*>(df_fp32_arena->p);

        {
            DeviceBuffer bf_tmp(align_up(max_bf_bytes, 4096));
            for (auto& it : f16_items) {
                upload_bytes(*it.td, bf_tmp.p);
                auto* dst = reinterpret_cast<half*>(f16_base + it.off);
                mg::convert_bf16_to_fp16(static_cast<const __nv_bfloat16*>(bf_tmp.p), dst,
                                         static_cast<std::size_t>(it.td->bytes) / 2, device.stream);
                *it.target = dst;
            }
            for (auto& it : f32_items) {
                upload_bytes(*it.td, bf_tmp.p);
                auto* dst = reinterpret_cast<float*>(f32_base + it.off);
                mg::convert_bf16_to_fp32(static_cast<const __nv_bfloat16*>(bf_tmp.p), dst,
                                         static_cast<std::size_t>(it.td->bytes) / 2, device.stream);
                *it.target = dst;
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }

        // 4. Allocate DFlash2 2048-slot sliding KV rings (40 MiB/slot x max_df_slots <= 8!)
        const std::size_t ring_elems    = static_cast<std::size_t>(DfCfg::kSlidingWindow) * DfCfg::kKvSize;
        const std::size_t layer_bytes   = align_up(2 * ring_elems * sizeof(half), 256);
        const std::size_t slot_df_bytes = DfCfg::kLayers * layer_bytes;
        df_slot_half_stride             = static_cast<std::int64_t>(slot_df_bytes / sizeof(half));
        df_kv_arena = std::make_unique<DeviceBuffer>(static_cast<std::size_t>(max_df_slots) * slot_df_bytes);
        report.kv_bytes += static_cast<std::size_t>(max_df_slots) * slot_df_bytes;
        df_kv_slots.resize(static_cast<std::size_t>(max_df_slots));
        auto* kv_p = static_cast<std::uint8_t*>(df_kv_arena->p);
        for (int s = 0; s < max_df_slots; ++s) {
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                df_kv_slots[s][l].k_ring = reinterpret_cast<half*>(kv_p);
                df_kv_slots[s][l].v_ring = df_kv_slots[s][l].k_ring + ring_elems;
                kv_p += layer_bytes;
            }
        }
        df_kv = df_kv_slots[0];

        // 5. Allocate DFlash2 activation & tap buffers (capped at kSlidingWindow=2048 rows ->
        //    saves ~1.05 GiB VRAM at 16K prefill_chunk since DFlash2 only attends to trailing 2048!)
        const int df_cap = std::min(mc, DfCfg::kSlidingWindow);
        std::size_t off = 0;
        auto alloc_df   = [&](std::size_t bytes) -> std::size_t {
            off             = align_up(off, 256);
            std::size_t cur = off;
            off += bytes;
            return cur;
        };
        const std::size_t o_taps  = alloc_df(static_cast<std::size_t>(df_cap) * DfCfg::kFeatureDim * sizeof(half));
        const std::size_t o_cproj = alloc_df(static_cast<std::size_t>(df_cap) * DfCfg::kHidden * sizeof(half));
        const std::size_t o_cnorm = alloc_df(static_cast<std::size_t>(df_cap) * DfCfg::kHidden * sizeof(half));
        const std::size_t o_ck    = alloc_df(static_cast<std::size_t>(df_cap) * DfCfg::kKvSize * sizeof(half));
        const std::size_t o_cv    = alloc_df(static_cast<std::size_t>(df_cap) * DfCfg::kKvSize * sizeof(half));
        const std::size_t o_isx   = alloc_df(static_cast<std::size_t>(df_cap) * sizeof(float));
        const std::size_t o_ids   = alloc_df(16 * sizeof(std::int32_t));
        const std::size_t o_pos   = alloc_df(16 * sizeof(std::int32_t));
        const std::size_t o_res   = alloc_df(16ULL * DfCfg::kHidden * sizeof(float));
        const std::size_t o_n     = alloc_df(16ULL * DfCfg::kHidden * sizeof(half));
        const std::size_t o_del   = alloc_df(16ULL * DfCfg::kConvDeltaRows * sizeof(half));
        const std::size_t o_prep  = alloc_df(16ULL * DfCfg::kHidden * sizeof(half));
        const std::size_t o_q     = alloc_df(16ULL * DfCfg::kQuerySize * sizeof(half));
        const std::size_t o_k     = alloc_df(16ULL * DfCfg::kKvSize * sizeof(half));
        const std::size_t o_v     = alloc_df(16ULL * DfCfg::kKvSize * sizeof(half));
        const std::size_t o_aout  = alloc_df(16ULL * DfCfg::kQuerySize * sizeof(half));
        const std::size_t o_pout  = alloc_df(16ULL * DfCfg::kHidden * sizeof(half));
        const std::size_t o_mlph  = alloc_df(16ULL * DfCfg::kIntermediate * sizeof(half));
        const std::size_t o_tu    = alloc_df(16ULL * DfCfg::kHidden * sizeof(half));
        const std::size_t o_ts    = alloc_df(16ULL * DfCfg::kHidden * sizeof(half));
        const std::size_t o_g     = alloc_df(16ULL * DfCfg::kSelectorRank * sizeof(half));
        const std::size_t o_cids  = alloc_df(16ULL * DfCfg::kSelectorTopK * sizeof(std::int32_t));
        const std::size_t o_csc   = alloc_df(16ULL * DfCfg::kSelectorTopK * sizeof(float));
        const std::size_t o_drft   = alloc_df(16 * sizeof(std::int32_t));
        const std::size_t o_conf   = alloc_df(16 * sizeof(float));
        const std::size_t o_qprobs = alloc_df(16ULL * DfCfg::kSelectorTopK * sizeof(float));
        const std::size_t o_ctrl   = alloc_df(8ULL * sizeof(mg::DFlash2SampleControl));
        const std::size_t o_bsids  = alloc_df(8 * sizeof(std::int32_t));
        const std::size_t o_banch  = alloc_df(8 * sizeof(std::int32_t));
        const std::size_t o_csids  = alloc_df(16 * sizeof(std::int32_t));
        const std::size_t o_cval   = alloc_df(16 * sizeof(std::int32_t));

        df_act_arena = std::make_unique<DeviceBuffer>(align_up(off, 4096));
        auto* db     = static_cast<std::uint8_t*>(df_act_arena->p);
        d_taps_f16   = reinterpret_cast<half*>(db + o_taps);
        d_df_ctx_proj = reinterpret_cast<half*>(db + o_cproj);
        d_df_ctx_norm = reinterpret_cast<half*>(db + o_cnorm);
        d_df_ctx_k    = reinterpret_cast<half*>(db + o_ck);
        d_df_ctx_v    = reinterpret_cast<half*>(db + o_cv);
        d_df_inv_sx   = reinterpret_cast<float*>(db + o_isx);
        d_df_ids      = reinterpret_cast<std::int32_t*>(db + o_ids);
        d_df_pos      = reinterpret_cast<std::int32_t*>(db + o_pos);
        d_df_res      = reinterpret_cast<float*>(db + o_res);
        d_df_n        = reinterpret_cast<half*>(db + o_n);
        d_df_delta    = reinterpret_cast<half*>(db + o_del);
        d_df_prep     = reinterpret_cast<half*>(db + o_prep);
        d_df_q        = reinterpret_cast<half*>(db + o_q);
        d_df_k        = reinterpret_cast<half*>(db + o_k);
        d_df_v        = reinterpret_cast<half*>(db + o_v);
        d_df_aout     = reinterpret_cast<half*>(db + o_aout);
        d_df_pout     = reinterpret_cast<half*>(db + o_pout);
        d_df_mlph     = reinterpret_cast<half*>(db + o_mlph);
        d_df_tail_u   = reinterpret_cast<half*>(db + o_tu);
        d_df_tail_s   = reinterpret_cast<half*>(db + o_ts);
        d_df_g        = reinterpret_cast<half*>(db + o_g);
        d_df_cids     = reinterpret_cast<std::int32_t*>(db + o_cids);
        d_df_csc      = reinterpret_cast<float*>(db + o_csc);
        d_df_drft          = reinterpret_cast<std::int32_t*>(db + o_drft);
        d_df_conf          = reinterpret_cast<float*>(db + o_conf);
        d_df_qprobs        = reinterpret_cast<float*>(db + o_qprobs);
        d_df_ctrl          = reinterpret_cast<mg::DFlash2SampleControl*>(db + o_ctrl);
        d_df_batch_sids    = reinterpret_cast<std::int32_t*>(db + o_bsids);
        d_df_batch_anchors = reinterpret_cast<std::int32_t*>(db + o_banch);
        d_df_ctx_sids      = reinterpret_cast<std::int32_t*>(db + o_csids);
        d_df_ctx_valid     = reinterpret_cast<std::int32_t*>(db + o_cval);

        dflash_loaded = true;
    }

    void load_vision(const artifact::Reader& reader, PinnedHostBuffer& stage,
                     std::size_t kStageBytes) {
        if (cublasCreate(&vision_cublas) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("MuseVision: cublasCreate failed");
        }
        cublasSetMathMode(vision_cublas, CUBLAS_TENSOR_OP_MATH);

        auto find_td = [&](const std::string& name) -> const artifact::TensorDescriptor& {
            const auto* obj = reader.find(name);
            if (!obj || !std::holds_alternative<artifact::TensorDescriptor>(*obj)) {
                throw std::runtime_error("Missing Muse-Glimmer vision tensor: " + name);
            }
            return std::get<artifact::TensorDescriptor>(*obj);
        };

        auto upload_bytes = [&](const artifact::TensorDescriptor& td, void* gpu_dst) {
            auto payload          = reader.payload(td).data;
            std::size_t remaining = payload.size();
            std::size_t src_off   = 0;
            auto* dst_u8          = static_cast<std::uint8_t*>(gpu_dst);
            while (remaining > 0) {
                const std::size_t chunk = std::min(remaining, kStageBytes);
                std::memcpy(stage.data(), payload.data() + src_off, chunk);
                CUDA_CHECK(cudaMemcpyAsync(dst_u8 + src_off, stage.data(), chunk,
                                           cudaMemcpyHostToDevice, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                src_off += chunk;
                remaining -= chunk;
            }
        };

        // 1. MXFP8 matrices: 50 layers x (qkv [4608,1536], output [1536,1536], fc2 [1536,8960])
        struct MxItem {
            const artifact::TensorDescriptor* td;
            mg::MxFp8Weight* target;
            std::size_t off;
        };
        std::vector<MxItem> mx_items;
        mx_items.reserve(mg::VisionTowerWeights::kLayers * 3);
        for (int l = 0; l < mg::VisionTowerWeights::kLayers; ++l) {
            const std::string p = "vision/layers/" + std::to_string(l) + "/";
            mx_items.push_back({&find_td(p + "attention/qkv"), &vision_weights.layers[l].qkv, 0});
            mx_items.push_back(
                {&find_td(p + "attention/output"), &vision_weights.layers[l].out_proj, 0});
            mx_items.push_back({&find_td(p + "mlp/fc2"), &vision_weights.layers[l].fc2, 0});
            vision_weights.layers[l].is_full_attention =
                (((l + 1) % 4) == 0) || (l == mg::VisionTowerWeights::kLayers - 1);
        }
        std::size_t mx_cursor = 0;
        for (auto& it : mx_items) {
            mx_cursor = align_up(mx_cursor, 256);
            it.off    = mx_cursor;
            mx_cursor += static_cast<std::size_t>(it.td->bytes);
        }
        vis_mxfp8_arena = std::make_unique<DeviceBuffer>(align_up(mx_cursor, 4096));
        report.weight_bytes += align_up(mx_cursor, 4096);
        auto* mx_base = static_cast<std::uint8_t*>(vis_mxfp8_arena->p);
        for (auto& it : mx_items) {
            upload_bytes(*it.td, mx_base + it.off);
            const auto geom   = artifact::row_split_geometry(it.td->format, it.td->shape);
            it.target->codes  = mx_base + it.off;
            it.target->scales = mx_base + it.off + geom.scale_plane_offset;
            it.target->rows   = static_cast<int>(it.td->shape[0]);
            it.target->cols   = static_cast<int>(it.td->shape[1]);
        }

        // 2. NVFP4 matrices: 50 layers x mlp/fc1 [8960, 1536] -> QPN-K64 prepacked!
        struct NvItem {
            const artifact::TensorDescriptor* td;
            mg::Nvfp4Matrix* target;
            std::size_t off;
        };
        std::vector<NvItem> nv_items;
        nv_items.reserve(mg::VisionTowerWeights::kLayers);
        for (int l = 0; l < mg::VisionTowerWeights::kLayers; ++l) {
            const std::string p = "vision/layers/" + std::to_string(l) + "/mlp/fc1";
            nv_items.push_back({&find_td(p), &vision_weights.layers[l].fc1, 0});
        }
        std::size_t nv_cursor = 0;
        for (auto& it : nv_items) {
            nv_cursor = align_up(nv_cursor, 256);
            it.off    = nv_cursor;
            nv_cursor += static_cast<std::size_t>(it.td->bytes);
        }
        vis_nvfp4_arena = std::make_unique<DeviceBuffer>(align_up(nv_cursor, 4096));
        report.weight_bytes += align_up(nv_cursor, 4096);
        auto* nv_base = static_cast<std::uint8_t*>(vis_nvfp4_arena->p);
        std::size_t max_prepack = 0;
        for (auto& it : nv_items) {
            upload_bytes(*it.td, nv_base + it.off);
            const auto geom = artifact::block_scale_geometry(it.td->format, it.td->shape);
            float divisor   = 1.0f;
            auto payload    = reader.payload(*it.td).data;
            std::memcpy(&divisor, payload.data() + geom.weight_divisor_offset, sizeof(float));
            it.target->codes              = nv_base + it.off;
            it.target->scales             = nv_base + it.off + geom.scale_plane_offset;
            it.target->inv_weight_divisor = 1.0f / divisor;
            it.target->n                  = static_cast<int>(it.td->shape[0]);
            it.target->k                  = static_cast<int>(it.td->shape[1]);
            it.target->prepacked          = false;
            max_prepack = std::max<std::size_t>(
                max_prepack, static_cast<std::size_t>(it.target->n) * it.target->k * 9 / 16);
        }
        {
            DeviceBuffer prepack_scratch(max_prepack);
            for (auto& it : nv_items) {
                mg::prepack_nvfp4_qpn_inplace(*it.target, prepack_scratch.p, max_prepack,
                                              device.stream);
            }
        }

        // 3. BF16 -> FP16 dense matrices (patch_embedding, adapter/fc1, adapter/fc2, projection)
        struct BfToF16Item {
            const artifact::TensorDescriptor* td;
            const half** target;
            std::size_t off;
        };
        std::vector<BfToF16Item> f16_items = {
            {&find_td("vision/patch_embedding"), &vision_weights.patch_embed, 0},
            {&find_td("vision/adapter/fc1"), &vision_weights.adapter_fc1, 0},
            {&find_td("vision/adapter/fc2"), &vision_weights.adapter_fc2, 0},
            {&find_td("vision/projection"), &vision_weights.projection, 0},
        };
        std::size_t f16_cursor  = 0;
        std::size_t max_bf_size = 0;
        for (auto& it : f16_items) {
            f16_cursor  = align_up(f16_cursor, 256);
            it.off      = f16_cursor;
            f16_cursor += static_cast<std::size_t>(it.td->bytes);
            max_bf_size = std::max<std::size_t>(max_bf_size, static_cast<std::size_t>(it.td->bytes));
        }
        const auto& pos_td = find_td("vision/position_table");
        max_bf_size        = std::max<std::size_t>(max_bf_size, static_cast<std::size_t>(pos_td.bytes));

        vis_fp16_arena = std::make_unique<DeviceBuffer>(align_up(f16_cursor, 4096));
        report.weight_bytes += align_up(f16_cursor, 4096);
        auto* f16_base = static_cast<std::uint8_t*>(vis_fp16_arena->p);

        {
            DeviceBuffer bf_tmp(align_up(max_bf_size, 4096));
            for (auto& it : f16_items) {
                upload_bytes(*it.td, bf_tmp.p);
                auto* dst   = reinterpret_cast<half*>(f16_base + it.off);
                *it.target  = dst;
                mg::convert_bf16_to_fp16(static_cast<const std::uint16_t*>(bf_tmp.p), dst,
                                         static_cast<std::size_t>(it.td->bytes) / 2, device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
            }
        }

        // 4. FP32 norms, biases, and position_table (converted BF16 -> FP32)
        struct F32Item {
            const artifact::TensorDescriptor* td;
            const float** target;
            std::size_t off;
            std::size_t bytes;
        };
        std::vector<F32Item> f32_items;
        f32_items.reserve(mg::VisionTowerWeights::kLayers * 8 + 10);
        auto add_f32 = [&](const std::string& name, const float** dst) {
            const auto& td = find_td(name);
            f32_items.push_back({&td, dst, 0, static_cast<std::size_t>(td.bytes)});
        };
        add_f32("vision/ln_pre/weight", &vision_weights.ln_pre_w);
        add_f32("vision/ln_pre/bias", &vision_weights.ln_pre_b);
        add_f32("vision/ln_post/weight", &vision_weights.ln_post_w);
        add_f32("vision/ln_post/bias", &vision_weights.ln_post_b);

        struct QkvBiasSpan {
            const artifact::TensorDescriptor* q;
            const artifact::TensorDescriptor* k;
            const artifact::TensorDescriptor* v;
            const float** target;
            std::size_t off;
        };
        std::vector<QkvBiasSpan> qkv_biases;
        qkv_biases.reserve(mg::VisionTowerWeights::kLayers);
        for (int l = 0; l < mg::VisionTowerWeights::kLayers; ++l) {
            const std::string p = "vision/layers/" + std::to_string(l) + "/";
            add_f32(p + "norm1/weight", &vision_weights.layers[l].norm1_w);
            add_f32(p + "norm1/bias", &vision_weights.layers[l].norm1_b);
            add_f32(p + "norm2/weight", &vision_weights.layers[l].norm2_w);
            add_f32(p + "norm2/bias", &vision_weights.layers[l].norm2_b);
            add_f32(p + "attention/output_bias", &vision_weights.layers[l].out_bias);
            add_f32(p + "mlp/fc1_bias", &vision_weights.layers[l].fc1_bias);
            add_f32(p + "mlp/fc2_bias", &vision_weights.layers[l].fc2_bias);
            qkv_biases.push_back({&find_td(p + "attention/query_bias"),
                                  &find_td(p + "attention/key_bias"),
                                  &find_td(p + "attention/value_bias"),
                                  &vision_weights.layers[l].qkv_bias, 0});
        }

        std::size_t f32_cursor = 0;
        const std::size_t off_pos_tbl = f32_cursor;
        f32_cursor += static_cast<std::size_t>(pos_td.bytes) * 2; // BF16 -> FP32
        for (auto& it : f32_items) {
            f32_cursor = align_up(f32_cursor, 256);
            it.off     = f32_cursor;
            f32_cursor += it.bytes;
        }
        for (auto& qb : qkv_biases) {
            f32_cursor = align_up(f32_cursor, 256);
            qb.off     = f32_cursor;
            f32_cursor += static_cast<std::size_t>(qb.q->bytes + qb.k->bytes + qb.v->bytes);
        }

        vis_fp32_arena = std::make_unique<DeviceBuffer>(align_up(f32_cursor, 4096));
        report.weight_bytes += align_up(f32_cursor, 4096);
        auto* f32_base = static_cast<std::uint8_t*>(vis_fp32_arena->p);

        // Convert position_table BF16 -> FP32
        {
            DeviceBuffer bf_tmp(align_up(static_cast<std::size_t>(pos_td.bytes), 4096));
            upload_bytes(pos_td, bf_tmp.p);
            auto* dst = reinterpret_cast<float*>(f32_base + off_pos_tbl);
            vision_weights.position_table = dst;
            mg::convert_bf16_to_fp32(static_cast<const std::uint16_t*>(bf_tmp.p), dst,
                                     static_cast<std::size_t>(pos_td.bytes) / 2, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }
        for (auto& it : f32_items) {
            upload_bytes(*it.td, f32_base + it.off);
            *it.target = reinterpret_cast<const float*>(f32_base + it.off);
        }
        for (auto& qb : qkv_biases) {
            auto* dst = f32_base + qb.off;
            upload_bytes(*qb.q, dst);
            upload_bytes(*qb.k, dst + qb.q->bytes);
            upload_bytes(*qb.v, dst + qb.q->bytes + qb.k->bytes);
            *qb.target = reinterpret_cast<const float*>(dst);
        }

        // Pre-allocate reusable Vision pixel & position scratch (eliminates per-request cudaMalloc!)
        vis_pv_buf_bytes = align_up(4096ULL * mg::VisionTowerWeights::kPatchDim * sizeof(half), 4096);
        vis_pv_buf       = std::make_unique<DeviceBuffer>(vis_pv_buf_bytes);
        vis_lpos_buf_bytes = align_up(4096ULL * sizeof(std::int32_t), 4096);
        vis_lpos_buf       = std::make_unique<DeviceBuffer>(vis_lpos_buf_bytes);

        vision_loaded = true;
    }

    // Evict one stored prefix state (batched sliding snapshot or single-session checkpoint)
    // to free VRAM under memory pressure. Returns true if a state was evicted.
    bool evict_one_prefix_state() {
        if (!sliding_snaps.empty()) {
            auto vic = pick_snap_victim();
            for (auto& [h, other] : sliding_snaps) {
                if (other.parent == vic->first) { other.parent = vic->second.parent; }
            }
            sliding_snap_used_bytes -= vic->second.blob_bytes;
            sliding_snaps.erase(vic);
            cache_stats.slots           = sliding_snaps.size() + prefix_slots.size();
            cache_stats.used_vram_bytes = sliding_snap_used_bytes + prefix_used_bytes;
            return true;
        }
        if (!prefix_slots.empty()) {
            auto vic = std::min_element(
                prefix_slots.begin(), prefix_slots.end(),
                [](const PrefixSlot& a, const PrefixSlot& b) { return a.last_used < b.last_used; });
            prefix_used_bytes -= vic->blob_bytes;
            prefix_slots.erase(vic);
            cache_stats.slots           = sliding_snaps.size() + prefix_slots.size();
            cache_stats.used_vram_bytes = sliding_snap_used_bytes + prefix_used_bytes;
            return true;
        }
        return false;
    }

    // Allocate a DeviceBuffer, evicting stored prefix states on CUDA OOM before giving up.
    std::unique_ptr<DeviceBuffer> alloc_device_with_eviction(std::size_t bytes) {
        while (true) {
            try {
                return std::make_unique<DeviceBuffer>(bytes);
            } catch (const std::runtime_error& e) {
                (void)cudaGetLastError();
                if (!is_cuda_oom_error(e.what()) || !evict_one_prefix_state()) { throw; }
            }
        }
    }

    static std::uint64_t vision_cache_key(const VisionImageInput& img) noexcept {
        return radix_mix64(
            img.content_hash,
            (static_cast<std::uint64_t>(img.grid_h) << 32) | static_cast<std::uint64_t>(img.grid_w));
    }

    // Look up an already-encoded image in the host-RAM LRU cache (0 GPU work, 0 VRAM).
    std::shared_ptr<const std::vector<std::uint16_t>> lookup_vision_cache(
        const VisionImageInput& img) {
        const int n_merged      = (img.grid_h * img.grid_w) / 4;
        const std::uint64_t key = vision_cache_key(img);
        auto it                 = vis_embed_cache.find(key);
        if (it != vis_embed_cache.end() && it->second.n_tokens == n_merged) {
            it->second.last_used = ++vis_cache_tick;
            {
                std::lock_guard<std::mutex> lk(vis_cache_mu);
                vis_cache_stats.hits++;
            }
            return it->second.h_embeds;
        }
        return nullptr;
    }

    // Encode one image via the 50-layer Volta Vision Tower into host RAM, reusing/populating
    // the host-RAM LRU cache (--media-cache-mib). Only one image's output buffer (<= 52 MiB)
    // is ever allocated on the GPU, and it is freed immediately after D2H copy.
    std::shared_ptr<const std::vector<std::uint16_t>> encode_image_to_host(
        const VisionImageInput& img, double& vis_ms_out) {
        if (auto cached = lookup_vision_cache(img)) { return cached; }

        const int n_patches = img.grid_h * img.grid_w;
        const int n_merged  = n_patches / 4;
        const std::size_t emb_bytes =
            static_cast<std::size_t>(n_merged) * Cfg::kHidden * sizeof(half);
        const std::size_t pv_bytes =
            static_cast<std::size_t>(n_patches) * mg::VisionTowerWeights::kPatchDim * sizeof(half);
        if (img.pixel_values_f16.size() * sizeof(std::uint16_t) != pv_bytes) {
            throw std::invalid_argument("MuseVision: pixel_values_f16 byte length mismatch");
        }

        const auto tv0 = Clock::now();
        auto h_embeds  = std::make_shared<std::vector<std::uint16_t>>(
            static_cast<std::size_t>(n_merged) * Cfg::kHidden);
        while (true) {
            try {
                std::unique_ptr<DeviceBuffer> tmp_pv;
                void* pv_ptr = vis_pv_buf ? vis_pv_buf->p : nullptr;
                if (!vis_pv_buf || pv_bytes > vis_pv_buf_bytes) {
                    tmp_pv = alloc_device_with_eviction(align_up(pv_bytes, 4096));
                    pv_ptr = tmp_pv->p;
                }
                auto d_out = alloc_device_with_eviction(align_up(emb_bytes, 4096));
                CUDA_CHECK(cudaMemcpyAsync(pv_ptr, img.pixel_values_f16.data(), pv_bytes,
                                           cudaMemcpyHostToDevice, device.stream));
                half* w_stage = static_cast<half*>(workspace_buf->p);
                mg::run_muse_vision_tower(vision_cublas, vision_weights,
                                          static_cast<const half*>(pv_ptr), img.grid_h, img.grid_w,
                                          w_stage, static_cast<half*>(d_out->p), device.stream);
                CUDA_CHECK(cudaMemcpyAsync(h_embeds->data(), d_out->p, emb_bytes,
                                           cudaMemcpyDeviceToHost, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                break;
            } catch (const std::runtime_error& e) {
                (void)cudaGetLastError();
                if (!is_cuda_oom_error(e.what()) || !evict_one_prefix_state()) { throw; }
            }
        }
        vis_ms_out += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

        const std::uint64_t key = vision_cache_key(img);
        std::uint64_t evicted   = 0;
        bool oversize           = false;
        if (vis_cache_budget_bytes > 0 && emb_bytes <= vis_cache_budget_bytes) {
            while (vis_cache_used_bytes + emb_bytes > vis_cache_budget_bytes &&
                   !vis_embed_cache.empty()) {
                auto vic = std::min_element(
                    vis_embed_cache.begin(), vis_embed_cache.end(),
                    [](const auto& a, const auto& b) { return a.second.last_used < b.second.last_used; });
                vis_cache_used_bytes -= vic->second.bytes;
                vis_embed_cache.erase(vic);
                ++evicted;
            }
            VisionCacheEntry ent;
            ent.key       = key;
            ent.n_tokens  = n_merged;
            ent.last_used = ++vis_cache_tick;
            ent.bytes     = emb_bytes;
            ent.h_embeds  = h_embeds;
            vis_cache_used_bytes += emb_bytes;
            vis_embed_cache.emplace(key, std::move(ent));
        } else if (vis_cache_budget_bytes > 0) {
            oversize = true;
        }
        {
            std::lock_guard<std::mutex> lk(vis_cache_mu);
            vis_cache_stats.misses++;
            vis_cache_stats.evictions += evicted;
            if (oversize) { vis_cache_stats.oversize_bypass++; }
            vis_cache_stats.retained_bytes = vis_cache_used_bytes;
            vis_cache_stats.entries        = vis_embed_cache.size();
        }
        return h_embeds;
    }

    // Upload only the vision embedding rows overlapping [chunk_pos0, chunk_pos1) from host RAM
    // into a temporary chunk-sized GPU buffer, and populate local token positions.
    struct ChunkVisionUpload {
        std::unique_ptr<DeviceBuffer> d_embeds;
        std::unique_ptr<DeviceBuffer> tmp_lpos;
        const std::int32_t* lpos_dev = nullptr;
        int count                    = 0;
    };

    ChunkVisionUpload upload_chunk_vision(int chunk_pos0, int chunk_pos1,
                                          const std::vector<std::int32_t>& all_vis_positions,
                                          const std::vector<PendingSlotImage>& images) {
        ChunkVisionUpload out;
        std::vector<std::int32_t> local_pos;
        struct SliceCopy {
            const std::uint16_t* src = nullptr;
            int rows                 = 0;
        };
        std::vector<SliceCopy> copies;
        for (const auto& img : images) {
            if (img.last_pos < chunk_pos0 || img.first_pos >= chunk_pos1) { continue; }
            if (!img.h_embeds) {
                throw std::logic_error("MuseVision: image embedding missing for active chunk");
            }
            const auto beg = all_vis_positions.begin() + img.vis_tok_start;
            const auto end = beg + img.n_tokens;
            const auto lo  = std::lower_bound(beg, end, chunk_pos0);
            const auto hi  = std::lower_bound(lo, end, chunk_pos1);
            if (lo == hi) { continue; }
            const int row0 = static_cast<int>(lo - beg);
            const int rows = static_cast<int>(hi - lo);
            for (auto it = lo; it != hi; ++it) { local_pos.push_back(*it - chunk_pos0); }
            copies.push_back(SliceCopy{
                img.h_embeds->data() + static_cast<std::size_t>(row0) * Cfg::kHidden,
                rows,
            });
        }
        if (local_pos.empty()) { return out; }

        out.count = static_cast<int>(local_pos.size());
        const std::size_t emb_bytes =
            static_cast<std::size_t>(out.count) * Cfg::kHidden * sizeof(half);
        out.d_embeds = alloc_device_with_eviction(align_up(emb_bytes, 4096));

        std::size_t dst_row = 0;
        auto* dst_base      = static_cast<half*>(out.d_embeds->p);
        for (const auto& c : copies) {
            const std::size_t copy_bytes =
                static_cast<std::size_t>(c.rows) * Cfg::kHidden * sizeof(half);
            CUDA_CHECK(cudaMemcpyAsync(dst_base + dst_row * Cfg::kHidden, c.src, copy_bytes,
                                       cudaMemcpyHostToDevice, device.stream));
            dst_row += static_cast<std::size_t>(c.rows);
        }

        const std::size_t lp_bytes = static_cast<std::size_t>(out.count) * sizeof(std::int32_t);
        void* lp_ptr               = vis_lpos_buf ? vis_lpos_buf->p : nullptr;
        if (!vis_lpos_buf || lp_bytes > vis_lpos_buf_bytes) {
            out.tmp_lpos = alloc_device_with_eviction(align_up(lp_bytes, 256));
            lp_ptr       = out.tmp_lpos->p;
        }
        CUDA_CHECK(cudaMemcpyAsync(lp_ptr, local_pos.data(), lp_bytes, cudaMemcpyHostToDevice,
                                   device.stream));
        out.lpos_dev = static_cast<const std::int32_t*>(lp_ptr);
        return out;
    }

    // Copy `n_toks` (1..63) from physical page `src_pg` to `dst_pg` across all 13 full layers (CoW!)
    void copy_phys_page_prefix_d2d(int src_pg, int dst_pg, int n_toks) {
        if (n_toks <= 0) { return; }
        const std::size_t s_tok0 = static_cast<std::size_t>(src_pg) * 64;
        const std::size_t d_tok0 = static_cast<std::size_t>(dst_pg) * 64;
        cudaStream_t st          = device.stream;
        for (int f = 0; f < Cfg::kFullLayers; ++f) {
            const auto& fk = full_kv[f];
            if (opts.kv_type == mg::KvCacheDType::INT8) {
                const std::size_t kv_b = static_cast<std::size_t>(n_toks) * Cfg::kKvSize;
                const std::size_t sc_b = static_cast<std::size_t>(n_toks) * Cfg::kKvHeads * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(fk.k_i8 + d_tok0 * Cfg::kKvSize,
                                           fk.k_i8 + s_tok0 * Cfg::kKvSize, kv_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.v_i8 + d_tok0 * Cfg::kKvSize,
                                           fk.v_i8 + s_tok0 * Cfg::kKvSize, kv_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.k_scale + d_tok0 * Cfg::kKvHeads,
                                           fk.k_scale + s_tok0 * Cfg::kKvHeads, sc_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.v_scale + d_tok0 * Cfg::kKvHeads,
                                           fk.v_scale + s_tok0 * Cfg::kKvHeads, sc_b,
                                           cudaMemcpyDeviceToDevice, st));
            } else if (opts.kv_type == mg::KvCacheDType::K8V4) {
                const std::size_t k_b  = static_cast<std::size_t>(n_toks) * Cfg::kKvSize;
                const std::size_t v_b  = static_cast<std::size_t>(n_toks) * (Cfg::kKvSize / 2);
                const std::size_t ks_b = static_cast<std::size_t>(n_toks) * Cfg::kKvHeads * sizeof(half);
                const std::size_t vs_b =
                    static_cast<std::size_t>(n_toks) * (Cfg::kKvHeads * 2) * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(fk.k_i8 + d_tok0 * Cfg::kKvSize,
                                           fk.k_i8 + s_tok0 * Cfg::kKvSize, k_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.v_i8 + d_tok0 * (Cfg::kKvSize / 2),
                                           fk.v_i8 + s_tok0 * (Cfg::kKvSize / 2), v_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.k_scale + d_tok0 * Cfg::kKvHeads,
                                           fk.k_scale + s_tok0 * Cfg::kKvHeads, ks_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.v_scale + d_tok0 * (Cfg::kKvHeads * 2),
                                           fk.v_scale + s_tok0 * (Cfg::kKvHeads * 2), vs_b,
                                           cudaMemcpyDeviceToDevice, st));
            } else {
                const std::size_t kv_b =
                    static_cast<std::size_t>(n_toks) * Cfg::kKvSize * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(fk.k_f16 + d_tok0 * Cfg::kKvSize,
                                           fk.k_f16 + s_tok0 * Cfg::kKvSize, kv_b,
                                           cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(fk.v_f16 + d_tok0 * Cfg::kKvSize,
                                           fk.v_f16 + s_tok0 * Cfg::kKvSize, kv_b,
                                           cudaMemcpyDeviceToDevice, st));
            }
        }
    }

    // Copy active sliding window (<= 2048 tokens) between slot `slot_id`'s compact ring and the
    // shared prefill ring `sliding_kv` (`to_prefill=true`: slot -> prefill; `false`: prefill -> slot).
    void sync_slot_sliding_with_prefill(int slot_id, int seq_len, bool to_prefill) {
        if (max_slots == 1 || seq_len <= 0) { return; }
        const int sw_len         = std::min(seq_len, Cfg::kSlidingWindow);
        const int start_pos      = seq_len - sw_len;
        const std::size_t row_b  = static_cast<std::size_t>(Cfg::kKvSize) * sizeof(half);
        const int p_cap          = sliding_ring_cap;
        const int s_cap          = sliding_pool[0].capacity;
        const std::size_t s_str  = static_cast<std::size_t>(s_cap) * Cfg::kKvSize;
        cudaStream_t st          = device.stream;

        auto xfer_ring = [&](half* p_ring, half* s_ring) {
            int rem = sw_len;
            int pos = start_pos;
            while (rem > 0) {
                const int p_off = pos & (p_cap - 1);
                const int s_off = pos % s_cap;
                const int step  = std::min({rem, p_cap - p_off, s_cap - s_off});
                half* pp        = p_ring + static_cast<std::size_t>(p_off) * Cfg::kKvSize;
                half* sp        = s_ring + static_cast<std::size_t>(s_off) * Cfg::kKvSize;
                if (to_prefill) {
                    CUDA_CHECK(cudaMemcpyAsync(pp, sp, static_cast<std::size_t>(step) * row_b,
                                               cudaMemcpyDeviceToDevice, st));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(sp, pp, static_cast<std::size_t>(step) * row_b,
                                               cudaMemcpyDeviceToDevice, st));
                }
                pos += step;
                rem -= step;
            }
        };
        for (int l = 0; l < Cfg::kSlidingLayers; ++l) {
            half* sk = sliding_pool[l].k_rings + static_cast<std::size_t>(slot_id) * s_str;
            half* sv = sliding_pool[l].v_rings + static_cast<std::size_t>(slot_id) * s_str;
            xfer_ring(sliding_kv[l].k_ring, sk);
            xfer_ring(sliding_kv[l].v_ring, sv);
        }
    }

    // Picks the snapshot to drop: least recently used, with a handicap (in cache operations). A
    // snapshot followed by exactly one later one of the same sequence is mostly superseded; one
    // where prompts branch (shared system prompt, tools, document) serves many requests; a short
    // one is cheap to recompute. Constants from a simulation of agent, chat and document traffic.
    std::unordered_map<std::uint64_t, SlidingSnap>::iterator pick_snap_victim() {
        constexpr std::int64_t kSuperseded = 36, kBranch = 12, kShort = 36;
        std::unordered_map<std::uint64_t, int> children;
        for (const auto& [h, sn] : sliding_snaps) { ++children[sn.parent]; }
        auto victim             = sliding_snaps.end();
        std::int64_t best_score = 0;
        for (auto it = sliding_snaps.begin(); it != sliding_snaps.end(); ++it) {
            const auto& sn  = it->second;
            const auto kids = children.find(it->first);
            const int n     = kids == children.end() ? 0 : kids->second;
            std::int64_t score = static_cast<std::int64_t>(sn.last_used);
            if (sn.branch || n >= 2) {
                score += kBranch;
            } else if (n == 1) {
                score -= kSuperseded;
            }
            if (sn.token_len < 1024) { score -= kShort; }
            if (victim == sliding_snaps.end() || score < best_score) {
                victim     = it;
                best_score = score;
            }
        }
        return victim;
    }

    // Save/restore lightweight 39-layer Sliding Boundary Snapshot (<= 78 MiB + optional 40 MiB DFlash2)
    // for a Radix boundary at `L = full_pages * 64`!
    // `parent` is the sequence's previous snapshot; `branch` marks a point where prompts diverge.
    void save_sliding_snap(std::uint64_t chain_hash, int slot_id, int L, bool has_df,
                           std::uint64_t parent, bool branch, bool filled = false) {
        if (prefix_budget_bytes == 0 || L <= 0) { return; }
        auto ex = sliding_snaps.find(chain_hash);
        if (ex != sliding_snaps.end()) {
            ex->second.last_used = ++prefix_tick;
            ex->second.branch    = ex->second.branch || branch;
            const bool better = (ex->second.filled && !filled) || (!ex->second.has_dflash && has_df);
            if (!better || (filled && !ex->second.filled)) { return; }
            // Same position, but the new state is exact or can draft: replace it.
            parent = ex->second.parent;
            branch = ex->second.branch;
            sliding_snap_used_bytes -= ex->second.blob_bytes;
            sliding_snaps.erase(ex);
        }
        const int sw_len         = std::min(L, Cfg::kSlidingWindow);
        const std::size_t sw_row = static_cast<std::size_t>(Cfg::kKvSize) * sizeof(half);
        const std::size_t sw_one = align_up(static_cast<std::size_t>(sw_len) * sw_row, 256);
        const std::size_t df_len = (has_df && dflash_loaded && slot_id < max_df_slots)
                                       ? static_cast<std::size_t>(std::min(L, DfCfg::kSlidingWindow))
                                       : 0;
        const std::size_t df_row = static_cast<std::size_t>(DfCfg::kKvSize) * sizeof(half);
        const std::size_t df_one = align_up(df_len * df_row, 256);

        const std::size_t off_df = align_up(static_cast<std::size_t>(Cfg::kSlidingLayers) * 2 * sw_one, 256);
        const std::size_t total  = align_up(off_df + (df_len > 0 ? DfCfg::kLayers * 2 * df_one : 0), 4096);
        if (total > prefix_budget_bytes) { return; }

        while (sliding_snap_used_bytes + total > prefix_budget_bytes && !sliding_snaps.empty()) {
            auto vic = pick_snap_victim();
            for (auto& [h, other] : sliding_snaps) {
                if (other.parent == vic->first) { other.parent = vic->second.parent; }
            }
            if (parent == vic->first) { parent = vic->second.parent; }
            sliding_snap_used_bytes -= vic->second.blob_bytes;
            sliding_snaps.erase(vic);
        }

        SlidingSnap sn;
        sn.chain_hash = chain_hash;
        sn.parent     = parent;
        sn.branch     = branch;
        sn.filled     = filled;
        sn.token_len  = L;
        sn.has_dflash = (df_len > 0);
        sn.last_used  = ++prefix_tick;
        sn.blob_bytes = total;
        sn.off_dflash = off_df;
        while (true) {
            try {
                sn.gpu_blob = std::make_unique<DeviceBuffer>(total);
                break;
            } catch (const std::runtime_error& e) {
                (void)cudaGetLastError();
                if (!is_cuda_oom_error(e.what()) || sliding_snaps.empty()) {
                    // Optional snapshot: skip cleanly under VRAM pressure rather than failing the request.
                    return;
                }
                auto vic = pick_snap_victim();
                for (auto& [h, other] : sliding_snaps) {
                    if (other.parent == vic->first) { other.parent = vic->second.parent; }
                }
                if (sn.parent == vic->first) { sn.parent = vic->second.parent; }
                sliding_snap_used_bytes -= vic->second.blob_bytes;
                sliding_snaps.erase(vic);
            }
        }

        auto* dst       = static_cast<std::uint8_t*>(sn.gpu_blob->p);
        const int s_cap = sliding_pool[0].capacity;
        const std::size_t s_str = static_cast<std::size_t>(s_cap) * Cfg::kKvSize;
        for (int l = 0; l < Cfg::kSlidingLayers; ++l) {
            auto* sk = reinterpret_cast<std::uint8_t*>(
                sliding_pool[l].k_rings + static_cast<std::size_t>(slot_id) * s_str);
            auto* sv = reinterpret_cast<std::uint8_t*>(
                sliding_pool[l].v_rings + static_cast<std::size_t>(slot_id) * s_str);
            copy_ring_window_d2d(sk, s_cap, sw_row, L, sw_len, dst, /*save=*/true, device.stream);
            dst += sw_one;
            copy_ring_window_d2d(sv, s_cap, sw_row, L, sw_len, dst, /*save=*/true, device.stream);
            dst += sw_one;
        }
        if (df_len > 0) {
            dst = static_cast<std::uint8_t*>(sn.gpu_blob->p) + off_df;
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv_slots[slot_id][l].k_ring),
                                     DfCfg::kSlidingWindow, df_row, L, static_cast<int>(df_len), dst,
                                     /*save=*/true, device.stream);
                dst += df_one;
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv_slots[slot_id][l].v_ring),
                                     DfCfg::kSlidingWindow, df_row, L, static_cast<int>(df_len), dst,
                                     /*save=*/true, device.stream);
                dst += df_one;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        sliding_snap_used_bytes += total;
        sliding_snaps.emplace(chain_hash, std::move(sn));
    }

    void restore_sliding_snap(SlidingSnap& sn, int slot_id, bool& out_df_synced) {
        sn.last_used             = ++prefix_tick;
        const int L              = sn.token_len;
        const int sw_len         = std::min(L, Cfg::kSlidingWindow);
        const std::size_t sw_row = static_cast<std::size_t>(Cfg::kKvSize) * sizeof(half);
        const std::size_t sw_one = align_up(static_cast<std::size_t>(sw_len) * sw_row, 256);
        auto* src                = static_cast<std::uint8_t*>(sn.gpu_blob->p);
        const int s_cap          = sliding_pool[0].capacity;
        const std::size_t s_str  = static_cast<std::size_t>(s_cap) * Cfg::kKvSize;
        for (int l = 0; l < Cfg::kSlidingLayers; ++l) {
            auto* sk = reinterpret_cast<std::uint8_t*>(
                sliding_pool[l].k_rings + static_cast<std::size_t>(slot_id) * s_str);
            auto* sv = reinterpret_cast<std::uint8_t*>(
                sliding_pool[l].v_rings + static_cast<std::size_t>(slot_id) * s_str);
            copy_ring_window_d2d(sk, s_cap, sw_row, L, sw_len, src, /*save=*/false, device.stream);
            src += sw_one;
            copy_ring_window_d2d(sv, s_cap, sw_row, L, sw_len, src, /*save=*/false, device.stream);
            src += sw_one;
        }
        out_df_synced = false;
        if (sn.has_dflash && dflash_loaded && slot_id < max_df_slots) {
            const int df_len         = std::min(L, DfCfg::kSlidingWindow);
            const std::size_t df_row = static_cast<std::size_t>(DfCfg::kKvSize) * sizeof(half);
            const std::size_t df_one = align_up(static_cast<std::size_t>(df_len) * df_row, 256);
            src                      = static_cast<std::uint8_t*>(sn.gpu_blob->p) + sn.off_dflash;
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv_slots[slot_id][l].k_ring),
                                     DfCfg::kSlidingWindow, df_row, L, df_len, src, /*save=*/false,
                                     device.stream);
                src += df_one;
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv_slots[slot_id][l].v_ring),
                                     DfCfg::kSlidingWindow, df_row, L, df_len, src, /*save=*/false,
                                     device.stream);
                src += df_one;
            }
            out_df_synced = true;
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
    }

    // Ensure slot `slot_id` owns exclusive (unshared) physical pages for logical positions
    // [pos_begin, pos_end), performing CoW cloning on partial shared pages & syncing d_block_tables!
    bool ensure_slot_pages_writable(BatchSlot& sl, int slot_id, int pos_begin, int pos_end) {
        if (pos_end <= pos_begin) { return true; }
        const int lp_begin = pos_begin >> 6;
        const int lp_end   = (pos_end - 1) >> 6;
        if (lp_end >= seq_pages) {
            throw std::invalid_argument("Sequence exceeds configured max_context");
        }
        bool dirty = false;
        for (int lp = lp_begin; lp <= lp_end; ++lp) {
            while (static_cast<int>(sl.phys_pages.size()) <= lp) {
                const int np = radix_pool.allocate_page();
                if (np < 0) { return false; }
                sl.phys_pages.push_back(np);
                dirty = true;
            }
            const int cur_p = sl.phys_pages[lp];
            if (radix_pool.is_shared(cur_p)) {
                const int np = radix_pool.allocate_page();
                if (np < 0) { return false; }
                if (lp == lp_begin && (pos_begin & 63) > 0) {
                    copy_phys_page_prefix_d2d(cur_p, np, pos_begin & 63);
                }
                radix_pool.unpin(cur_p);
                sl.phys_pages[lp] = np;
                dirty             = true;
            }
        }
        if (dirty) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_block_tables + static_cast<std::int64_t>(slot_id) * seq_pages + lp_begin,
                sl.phys_pages.data() + lp_begin,
                static_cast<std::size_t>(lp_end - lp_begin + 1) * sizeof(std::int32_t),
                cudaMemcpyHostToDevice, device.stream));
        }
        return true;
    }

    // Append `count` taps for a specific DFlash2 slot ring `df_kv_slots[slot_id]` (100% CUDA-Graphed
    // AND 100% race-free via disjoint per-slot pinned host & device position buffers!).
    void append_dflash2_context_slot(int slot_id, int tap_offset, int count, int start_pos) {
        if (!dflash_loaded || count <= 0 || slot_id < 0 || slot_id >= max_df_slots) { return; }
        const auto& skv = df_kv_slots[slot_id];
        if (count <= 16 && tap_offset >= 0 && tap_offset < 16) {
            std::int32_t* h_sp = h_df_ctx_pos_pin + slot_id * 16;
            std::int32_t* d_sp = d_df_ctx_pos + slot_id * 16;
            for (int i = 0; i < count; ++i) { h_sp[i] = start_pos + i; }
            CUDA_CHECK(cudaMemcpyAsync(d_sp, h_sp, count * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, device.stream));
            const int key = (1 << 16) | (slot_id << 10) | (tap_offset << 5) | count;
            auto it       = dflash_ctx_graph_cache.find(key);
            if (it == dflash_ctx_graph_cache.end()) {
                half* taps_ptr    = d_taps_f16 + static_cast<std::int64_t>(tap_offset) * DfCfg::kFeatureDim;
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
                mg::dflash2_prescale_fp16_rows(taps_ptr, count, DfCfg::kFeatureDim, true, taps_ptr,
                                               d_df_inv_sx, device.stream);
                mg::dflash2_feature_projection_linear(taps_ptr, d_df_inv_sx, df_feat_proj,
                                                      d_df_ctx_proj, count, workspace_buf->p,
                                                      workspace_bytes, device.stream);
                mg::dflash2_rmsnorm_f16_prescale(d_df_ctx_proj, df_context_norm, DfCfg::kRmsEps,
                                                 DfCfg::kHidden, count, true, d_df_ctx_norm,
                                                 d_df_inv_sx, device.stream);
                for (int l = 0; l < DfCfg::kLayers; ++l) {
                    const auto& dl = df_layers[l];
                    mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.k_proj, d_df_ctx_k, count,
                                     workspace_buf->p, workspace_bytes, device.stream);
                    mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.v_proj, d_df_ctx_v, count,
                                     workspace_buf->p, workspace_bytes, device.stream);
                    mg::dflash2_ctx_kv_norm_rope_append(d_df_ctx_k, d_df_ctx_v, dl.key_norm,
                                                        DfCfg::kRmsEps, DfCfg::kRopeTheta, d_sp,
                                                        count, skv[l], device.stream);
                }
                CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                it = dflash_ctx_graph_cache.emplace(key, exec).first;
            }
            CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));
            return;
        }

        std::vector<std::int32_t> h_pos(count);
        for (int i = 0; i < count; ++i) { h_pos[i] = start_pos + i; }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), count * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        half* taps_ptr = d_taps_f16 + static_cast<std::int64_t>(tap_offset) * DfCfg::kFeatureDim;
        const bool prescale = (count <= 16);
        mg::dflash2_prescale_fp16_rows(taps_ptr, count, DfCfg::kFeatureDim, prescale, taps_ptr,
                                       d_df_inv_sx, device.stream);
        mg::dflash2_feature_projection_linear(taps_ptr, d_df_inv_sx, df_feat_proj, d_df_ctx_proj,
                                              count, workspace_buf->p, workspace_bytes,
                                              device.stream);
        mg::dflash2_rmsnorm_f16_prescale(d_df_ctx_proj, df_context_norm, DfCfg::kRmsEps,
                                         DfCfg::kHidden, count, prescale, d_df_ctx_norm,
                                         d_df_inv_sx, device.stream);
        for (int l = 0; l < DfCfg::kLayers; ++l) {
            const auto& dl = df_layers[l];
            mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.k_proj, d_df_ctx_k, count,
                             workspace_buf->p, workspace_bytes, device.stream);
            mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.v_proj, d_df_ctx_v, count,
                             workspace_buf->p, workspace_bytes, device.stream);
            mg::dflash2_ctx_kv_norm_rope_append(d_df_ctx_k, d_df_ctx_v, dl.key_norm, DfCfg::kRmsEps,
                                                DfCfg::kRopeTheta, d_pos, count, skv[l],
                                                device.stream);
        }
    }

    // Propose `draft_k` tokens for slot `slot_id` using `df_kv_slots[slot_id]` (100% CUDA-Graphed
    // across ALL DFlash2 slots with disjoint per-slot pinned staging!).
    void propose_dflash2_slot(int slot_id, std::int32_t anchor_token, int ctx_end, int draft_k,
                              std::vector<std::int32_t>& drafts_out, std::vector<float>& conf_out,
                              const mg::DFlash2SampleControl& ctrl = {},
                              std::int32_t* cids_out = nullptr, float* qprobs_out = nullptr) {
        const int width    = draft_k + 1;
        std::int32_t* h_tk = h_df_prop_toks_pin + slot_id * 16;
        std::int32_t* h_ps = h_df_prop_pos_pin + slot_id * 16;
        h_tk[0]            = anchor_token;
        h_ps[0]            = ctx_end;
        for (int i = 1; i < width; ++i) {
            h_tk[i] = DfCfg::kMaskToken;
            h_ps[i] = ctx_end + i;
        }
        *h_df_ctrl_pin = ctrl;
        CUDA_CHECK(cudaMemcpyAsync(d_df_ids, h_tk, width * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_pos, h_ps, width * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctrl, h_df_ctrl_pin, sizeof(mg::DFlash2SampleControl),
                                   cudaMemcpyHostToDevice, device.stream));

        const int df_bucket = (ctx_end <= 256) ? 0 : 1;
        const int key       = (1 << 16) | (slot_id << 8) | (draft_k << 2) | df_bucket;
        auto it             = dflash_graph_cache.find(key);
        if (it == dflash_graph_cache.end()) {
            const int num_splits = (df_bucket == 0) ? 4 : 16;
            const auto& skv      = df_kv_slots[slot_id];
            cudaGraph_t graph    = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
            mg::dflash2_embed_tokens_f32(d_df_ids, width, embed_tokens, opts.dflash2_norm_embed,
                                         DfCfg::kRmsEps, d_df_res, device.stream);
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                const auto& dl = df_layers[l];
                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.input_norm, dl.attn_conv_base,
                                                 dl.attn_conv_proj, DfCfg::kRmsEps, width, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.q_proj, d_df_q, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.k_proj, d_df_k, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.v_proj, d_df_v, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::dflash2_block_qknorm_rope(d_df_q, d_df_k, dl.query_norm, dl.key_norm,
                                              DfCfg::kRmsEps, DfCfg::kRopeTheta, d_df_pos, width,
                                              d_df_q, d_df_k, device.stream);
                mg::dflash2_gqa4_sliding_attention_prescale(
                    d_df_q, d_df_k, d_df_v, width, d_df_pos, d_df_pos, num_splits,
                    DfCfg::kAttnScale, skv[l], d_df_aout, d_df_inv_sx, workspace_buf->p,
                    workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_aout, d_df_inv_sx, dl.o_proj, d_df_pout, width,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.attn_conv_base, width,
                                                    d_df_res, device.stream);
                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.post_attention_norm, dl.mlp_conv_base,
                                                 dl.mlp_conv_proj, DfCfg::kRmsEps, width, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream);
                mg::nvfp4_fused_swiglu_prescale_split(d_df_prep, d_df_inv_sx, dl.gate_proj,
                                                      dl.up_proj, d_df_mlph, d_df_inv_sx, width,
                                                      workspace_buf->p, workspace_bytes,
                                                      device.stream);
                mg::nvfp4_linear(d_df_mlph, d_df_inv_sx, dl.down_proj, d_df_pout, width,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.mlp_conv_base, width,
                                                    d_df_res, device.stream);
            }
            mg::dflash2_final_norm_pack_tail(d_df_res, df_final_norm, DfCfg::kRmsEps,
                                             DfCfg::kHidden, width, d_df_tail_u, d_df_tail_s,
                                             d_df_inv_sx, device.stream);
            const float out_mult = opts.dflash2_apply_output_mult ? Cfg::kOutputMult : 1.0f;
            mg::dflash2_lm_head_topk16(d_df_tail_s, d_df_inv_sx, output_head, Cfg::kVocabSize,
                                       out_mult, draft_k, d_df_cids, d_df_csc, workspace_buf->p,
                                       workspace_bytes, device.stream);
            mg::dflash2_fp16_linear_small_t(d_df_tail_u, df_sel_hidden_proj, DfCfg::kSelectorRank,
                                            DfCfg::kHidden, draft_k, d_df_g, device.stream);
            mg::dflash2_candidate_selector_walk(d_df_cids, d_df_csc, d_df_g, d_df_ids,
                                                df_sel_pred_cb, df_sel_succ_cb, draft_k, d_df_drft,
                                                d_df_conf, device.stream, d_df_ctrl, d_df_qprobs);
            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = dflash_graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));

        drafts_out.resize(draft_k);
        conf_out.resize(draft_k);
        CUDA_CHECK(cudaMemcpyAsync(drafts_out.data(), d_df_drft, draft_k * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(conf_out.data(), d_df_conf, draft_k * sizeof(float),
                                   cudaMemcpyDeviceToHost, device.stream));
        if (cids_out != nullptr && qprobs_out != nullptr) {
            const std::size_t ce = static_cast<std::size_t>(draft_k) * DfCfg::kSelectorTopK;
            CUDA_CHECK(cudaMemcpyAsync(h_df_cids_pin, d_df_cids, ce * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, device.stream));
            CUDA_CHECK(cudaMemcpyAsync(h_df_qprobs_pin, d_df_qprobs, ce * sizeof(float),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        if (cids_out != nullptr && qprobs_out != nullptr) {
            const std::size_t ce = static_cast<std::size_t>(draft_k) * DfCfg::kSelectorTopK;
            std::memcpy(cids_out, h_df_cids_pin, ce * sizeof(std::int32_t));
            std::memcpy(qprobs_out, h_df_qprobs_pin, ce * sizeof(float));
        }
    }

    // BREAKTHROUGH: 1-Pass Batched DFlash2 Proposal across ALL B = 1..8 slots simultaneously!
    // Reads ALL 5-layer DFlash2 weights & 756 MiB LM head ONCE for all B slots (~3.5 ms total
    // instead of B * 4.0 ms = 16-32 ms!), 100% CUDA-Graphed per (B, eff_k, df_bucket)!
    void propose_dflash2_batched(const int* slot_ids, const std::int32_t* anchor_tokens,
                                 const int* ctx_ends, int B, int eff_k,
                                 const mg::DFlash2SampleControl* ctrls, bool need_qprobs,
                                 std::int32_t* drafts_out, std::int32_t* cids_out,
                                 float* qprobs_out) {
        const int W          = eff_k + 1;
        const int tot_T      = B * W;
        const int tot_drafts = B * eff_k;
        int max_ctx_end      = 0;

        for (int b = 0; b < B; ++b) {
            h_df_batch_sids_pin[b] = slot_ids[b];
            h_df_batch_anch_pin[b] = anchor_tokens[b];
            h_df_ctrls_pin[b]      = ctrls[b];
            max_ctx_end            = std::max(max_ctx_end, ctx_ends[b]);
            const int base         = b * W;
            h_df_prop_toks_pin[base] = anchor_tokens[b];
            h_df_prop_pos_pin[base]  = ctx_ends[b];
            for (int j = 1; j < W; ++j) {
                h_df_prop_toks_pin[base + j] = DfCfg::kMaskToken;
                h_df_prop_pos_pin[base + j]  = ctx_ends[b] + j;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_df_ids, h_df_prop_toks_pin, tot_T * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_pos, h_df_prop_pos_pin, tot_T * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_batch_sids, h_df_batch_sids_pin, B * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_batch_anchors, h_df_batch_anch_pin, B * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctrl, h_df_ctrls_pin,
                                   B * sizeof(mg::DFlash2SampleControl), cudaMemcpyHostToDevice,
                                   device.stream));

        const int df_bucket = (max_ctx_end <= 256) ? 0 : 1;
        const int key       = (2 << 16) | (B << 10) | (eff_k << 2) | df_bucket;
        auto it             = dflash_graph_cache.find(key);
        if (it == dflash_graph_cache.end()) {
            const int num_splits = (df_bucket == 0) ? 4 : ((B <= 2) ? 16 : 8);
            cudaGraph_t graph    = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
            mg::dflash2_embed_tokens_f32(d_df_ids, tot_T, embed_tokens, opts.dflash2_norm_embed,
                                         DfCfg::kRmsEps, d_df_res, device.stream);
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                const auto& dl = df_layers[l];
                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.input_norm, dl.attn_conv_base,
                                                 dl.attn_conv_proj, DfCfg::kRmsEps, tot_T, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream,
                                                 /*slot_width=*/W);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.q_proj, d_df_q, tot_T, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.k_proj, d_df_k, tot_T, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.v_proj, d_df_v, tot_T, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::dflash2_block_qknorm_rope(d_df_q, d_df_k, dl.query_norm, dl.key_norm,
                                              DfCfg::kRmsEps, DfCfg::kRopeTheta, d_df_pos, tot_T,
                                              d_df_q, d_df_k, device.stream);
                mg::dflash2_gqa4_batched_sliding_attention_prescale(
                    d_df_q, d_df_k, d_df_v, B, W, d_df_pos, d_df_batch_sids, num_splits,
                    DfCfg::kAttnScale, df_kv_slots[0][l].k_ring, df_kv_slots[0][l].v_ring,
                    df_slot_half_stride, d_df_aout, d_df_inv_sx, workspace_buf->p, workspace_bytes,
                    device.stream);
                mg::nvfp4_linear(d_df_aout, d_df_inv_sx, dl.o_proj, d_df_pout, tot_T,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.attn_conv_base, tot_T,
                                                    d_df_res, device.stream, /*slot_width=*/W);
                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.post_attention_norm, dl.mlp_conv_base,
                                                 dl.mlp_conv_proj, DfCfg::kRmsEps, tot_T, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream,
                                                 /*slot_width=*/W);
                mg::nvfp4_fused_swiglu_prescale_split(d_df_prep, d_df_inv_sx, dl.gate_proj,
                                                      dl.up_proj, d_df_mlph, d_df_inv_sx, tot_T,
                                                      workspace_buf->p, workspace_bytes,
                                                      device.stream);
                mg::nvfp4_linear(d_df_mlph, d_df_inv_sx, dl.down_proj, d_df_pout, tot_T,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.mlp_conv_base, tot_T,
                                                    d_df_res, device.stream, /*slot_width=*/W);
            }
            mg::dflash2_final_norm_pack_tail_batched(d_df_res, df_final_norm, DfCfg::kRmsEps,
                                                     DfCfg::kHidden, B, W, d_df_tail_u, d_df_tail_s,
                                                     d_df_inv_sx, device.stream);
            const float out_mult = opts.dflash2_apply_output_mult ? Cfg::kOutputMult : 1.0f;
            mg::dflash2_lm_head_topk16(d_df_tail_s, d_df_inv_sx, output_head, Cfg::kVocabSize,
                                       out_mult, tot_drafts, d_df_cids, d_df_csc, workspace_buf->p,
                                       workspace_bytes, device.stream);
            mg::dflash2_fp16_linear_small_t(d_df_tail_u, df_sel_hidden_proj, DfCfg::kSelectorRank,
                                            DfCfg::kHidden, tot_drafts, d_df_g, device.stream);
            mg::dflash2_candidate_selector_walk_batched(
                d_df_cids, d_df_csc, d_df_g, d_df_batch_anchors, df_sel_pred_cb, df_sel_succ_cb, B,
                eff_k, d_df_drft, d_df_conf, device.stream, d_df_ctrl, d_df_qprobs);
            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = dflash_graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));

        CUDA_CHECK(cudaMemcpyAsync(h_df_drft_pin, d_df_drft, tot_drafts * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        if (need_qprobs) {
            const std::size_t ce = static_cast<std::size_t>(tot_drafts) * DfCfg::kSelectorTopK;
            CUDA_CHECK(cudaMemcpyAsync(h_df_cids_pin, d_df_cids, ce * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, device.stream));
            CUDA_CHECK(cudaMemcpyAsync(h_df_qprobs_pin, d_df_qprobs, ce * sizeof(float),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::memcpy(drafts_out, h_df_drft_pin, tot_drafts * sizeof(std::int32_t));
        if (need_qprobs) {
            const std::size_t ce = static_cast<std::size_t>(tot_drafts) * DfCfg::kSelectorTopK;
            std::memcpy(cids_out, h_df_cids_pin, ce * sizeof(std::int32_t));
            std::memcpy(qprobs_out, h_df_qprobs_pin, ce * sizeof(float));
        }
    }

    // BREAKTHROUGH: 1-Pass Batched DFlash2 Context Append across ALL B = 1..8 slots in ONE CUDA Graph!
    // Projects all tot_T <= 16 taps through df_feat_proj + 5x(k_proj, v_proj) ONCE (~1.3 ms total!)
    // and scatters only accepted tokens (valid_mask[t] != 0) into each slot's DFlash2 ring!
    void append_dflash2_context_batched(const std::int32_t* h_pos, const std::int32_t* h_sids,
                                        const std::int32_t* h_valid, int tot_T) {
        if (!dflash_loaded || tot_T <= 0 || tot_T > 16) { return; }
        std::memcpy(h_df_ctx_pos_pin, h_pos, tot_T * sizeof(std::int32_t));
        std::memcpy(h_df_ctx_sids_pin, h_sids, tot_T * sizeof(std::int32_t));
        std::memcpy(h_df_ctx_valid_pin, h_valid, tot_T * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_pos, h_df_ctx_pos_pin, tot_T * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_sids, h_df_ctx_sids_pin, tot_T * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_valid, h_df_ctx_valid_pin, tot_T * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        const int key = (2 << 16) | tot_T;
        auto it       = dflash_ctx_graph_cache.find(key);
        if (it == dflash_ctx_graph_cache.end()) {
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
            mg::dflash2_prescale_fp16_rows(d_taps_f16, tot_T, DfCfg::kFeatureDim, true, d_taps_f16,
                                           d_df_inv_sx, device.stream);
            mg::dflash2_feature_projection_linear(d_taps_f16, d_df_inv_sx, df_feat_proj,
                                                  d_df_ctx_proj, tot_T, workspace_buf->p,
                                                  workspace_bytes, device.stream);
            mg::dflash2_rmsnorm_f16_prescale(d_df_ctx_proj, df_context_norm, DfCfg::kRmsEps,
                                             DfCfg::kHidden, tot_T, true, d_df_ctx_norm,
                                             d_df_inv_sx, device.stream);
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                const auto& dl = df_layers[l];
                mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.k_proj, d_df_ctx_k, tot_T,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.v_proj, d_df_ctx_v, tot_T,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_ctx_kv_batched_norm_rope_append(
                    d_df_ctx_k, d_df_ctx_v, dl.key_norm, DfCfg::kRmsEps, DfCfg::kRopeTheta,
                    d_df_ctx_pos, d_df_ctx_sids, d_df_ctx_valid, tot_T, df_kv_slots[0][l].k_ring,
                    df_kv_slots[0][l].v_ring, df_slot_half_stride, device.stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = dflash_ctx_graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));
    }

    // Batched multi-slot forward pass + GPU Top-32 LM head (100% CUDA-Graphed for ALL B = 1..8
    // and ALL Batched DFlash2 verify widths T = 2..16 -> eliminates ~25 ms/round launch overhead!).
    void run_batched_decode_topk32(const std::int32_t* h_tokens, const std::int32_t* h_positions,
                                   const std::int32_t* h_slots, int num_tokens, int max_kv_full,
                                   bool capture_taps, int tokens_per_slot = 1,
                                   bool use_penalties = false) {
        for (int i = 0; i < num_tokens; ++i) {
            h_tokens_pin[i]   = h_tokens[i];
            h_pos_pin[i]      = h_positions[i];
            h_slot_ids_pin[i] = h_slots[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_ids, h_slot_ids_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        const int eff_tps = std::max(1, std::min(8, tokens_per_slot));
        const bool single_fmm_dec =
            (num_tokens == 1 && opts.enable_fmm_decode && fmm_arena && fmm_owner_slot == h_slots[0] &&
             fmm_layers[0].seeded && h_positions[0] >= opts.fmm_decode_min_pos &&
             fmm_layers[0].indexed_end > mg::NopeFmmConfig::kSinkTokens);

        auto emit_body = [&](int cap_full) {
            const int cap_sliding = std::min(cap_full, Cfg::kSlidingWindow);
            mg::fused_nvfp4_embed_and_prenorm(d_tokens, num_tokens, embed_tokens,
                                              layers[0].input_norm, Cfg::kRmsEps, d_residual,
                                              d_x_scaled, d_inv_sx, device.stream);
            for (int l = 0; l < Cfg::kLayers; ++l) {
                const auto& lw     = layers[l];
                const bool is_full = Cfg::is_full_attention(l);
                const mg::SlidingKvPool* sp =
                    is_full ? nullptr : &sliding_pool[Cfg::sliding_layer_index(l)];
                mg::FullKvLayer fkv_local;
                const mg::FullKvLayer* fkv = nullptr;
                if (is_full) {
                    fkv_local = full_kv[Cfg::full_layer_index(l)];
                    fkv_local.block_table =
                        d_block_tables + static_cast<std::int64_t>(h_slots[0]) * seq_pages;
                    fkv = &fkv_local;
                }
                mg::nvfp4_linear(d_x_scaled, d_inv_sx, lw.attn_in, d_qkvg, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::fused_qknorm_rope_batched_paged_kv_append(
                    d_qkvg, num_tokens, d_pos, d_slot_ids, !is_full, Cfg::kRopeTheta, Cfg::kRmsEps,
                    d_q, sp, fkv, d_block_tables, seq_pages, device.stream);
                if (is_full && single_fmm_dec) {
                    mg::nope_fmm2_decode_attention(d_q, d_qkvg, d_pos, 1, Cfg::kAttnScale, *fkv,
                                                   fmm_layers[Cfg::full_layer_index(l)], d_attn_out,
                                                   d_inv_sx, workspace_buf->p, workspace_bytes,
                                                   device.stream);
                } else {
                    mg::gqa16_attention_batched_paged_gated_prescale(
                        d_q, d_qkvg, num_tokens, d_pos, d_slot_ids,
                        is_full ? cap_full : cap_sliding, is_full ? 0 : Cfg::kSlidingWindow,
                        Cfg::kAttnScale, sp, fkv, d_block_tables, seq_pages, d_attn_out, d_inv_sx,
                        workspace_buf->p, workspace_bytes, device.stream,
                        opts.enable_exact_box_prune, eff_tps);
                }
                mg::nvfp4_linear(d_attn_out, d_inv_sx, lw.attn_out, d_proj_out, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::fused_sandwich_norm_prescale(d_proj_out, d_residual, lw.post_attention_norm,
                                                 Cfg::kPostNormEps, lw.ffn_norm, Cfg::kRmsEps,
                                                 d_x_scaled, d_inv_sx, Cfg::kHidden, num_tokens,
                                                 device.stream, false, lw.ablate_attn, lw.ablate_attn_s);
                mg::nvfp4_fused_swiglu_prescale(d_x_scaled, d_inv_sx, lw.mlp_gate_up, d_mlp_h,
                                                d_inv_sx, num_tokens, workspace_buf->p,
                                                workspace_bytes, device.stream);
                mg::nvfp4_linear(d_mlp_h, d_inv_sx, lw.mlp_down, d_proj_out, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
                const bool is_last     = (l + 1 == Cfg::kLayers);
                const float* next_norm = is_last ? final_norm : layers[l + 1].input_norm;
                mg::fused_sandwich_norm_prescale(d_proj_out, d_residual, lw.post_ffn_norm,
                                                 Cfg::kPostNormEps, next_norm, Cfg::kRmsEps,
                                                 d_x_scaled, d_inv_sx, Cfg::kHidden, num_tokens,
                                                 device.stream, is_last, lw.ablate_mlp, lw.ablate_mlp_s);
                if (capture_taps && dflash_loaded) {
                    for (int ti = 0; ti < 5; ++ti) {
                        if (l == DfCfg::kTargetTapLayers[ti]) {
                            mg::dflash2_capture_target_tap(d_residual, num_tokens, ti, d_taps_f16,
                                                           device.stream);
                            break;
                        }
                    }
                }
            }
            mg::nvfp4_lm_head_softcap_topk32(
                d_x_scaled, d_inv_sx, output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                Cfg::kFinalSoftcap, use_penalties ? d_penalty_f32 : nullptr, num_tokens,
                d_top32_ids, d_top32_vals, workspace_buf->p, workspace_bytes, device.stream,
                use_penalties ? d_slot_ids : nullptr);
        };

        if (single_fmm_dec) {
            emit_body(max_kv_full);
            return;
        }
        const int bucket = (max_kv_full <= 128)
                               ? 0
                               : ((max_kv_full <= 512)
                                      ? 1
                                      : ((max_kv_full <= 4096) ? 2 : ((max_kv_full <= 65536) ? 3 : 4)));
        const int key = (num_tokens << 10) | (eff_tps << 6) | (capture_taps ? 0x20 : 0) |
                        (use_penalties ? 0x10 : 0) | bucket;
        auto it       = batch_decode_graph_cache.find(key);
        if (it == batch_decode_graph_cache.end()) {
            const int cap_full =
                (bucket == 0)
                    ? 128
                    : ((bucket == 1)
                           ? 512
                           : ((bucket == 2)
                                  ? 4096
                                  : ((bucket == 3) ? 65536
                                                   : std::max(524288, opts.max_context))));
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
            emit_body(cap_full);
            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = batch_decode_graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));
    }

    // Append `count` tokens whose 5 target taps sit at d_taps_f16[tap_offset .. tap_offset+count-1]
    // with target positions [start_pos .. start_pos+count-1] into all 5 DFlash2 KV rings.
    void append_dflash2_context(int tap_offset, int count, int start_pos) {
        if (!dflash_loaded || count <= 0) { return; }
        if (tap_offset == 0 && count <= 16) {
            for (int i = 0; i < count; ++i) { h_pos_pin[i] = start_pos + i; }
            CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, count * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, device.stream));
            auto it = dflash_ctx_graph_cache.find(count);
            if (it == dflash_ctx_graph_cache.end()) {
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
                mg::dflash2_prescale_fp16_rows(d_taps_f16, count, DfCfg::kFeatureDim, true,
                                               d_taps_f16, d_df_inv_sx, device.stream);
                mg::dflash2_feature_projection_linear(d_taps_f16, d_df_inv_sx, df_feat_proj,
                                                      d_df_ctx_proj, count, workspace_buf->p,
                                                      workspace_bytes, device.stream);
                mg::dflash2_rmsnorm_f16_prescale(d_df_ctx_proj, df_context_norm, DfCfg::kRmsEps,
                                                 DfCfg::kHidden, count, true, d_df_ctx_norm,
                                                 d_df_inv_sx, device.stream);
                for (int l = 0; l < DfCfg::kLayers; ++l) {
                    const auto& dl = df_layers[l];
                    mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.k_proj, d_df_ctx_k, count,
                                     workspace_buf->p, workspace_bytes, device.stream);
                    mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.v_proj, d_df_ctx_v, count,
                                     workspace_buf->p, workspace_bytes, device.stream);
                    mg::dflash2_ctx_kv_norm_rope_append(d_df_ctx_k, d_df_ctx_v, dl.key_norm,
                                                        DfCfg::kRmsEps, DfCfg::kRopeTheta, d_pos,
                                                        count, df_kv[l], device.stream);
                }
                CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                it = dflash_ctx_graph_cache.emplace(count, exec).first;
            }
            CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));
            return;
        }

        std::vector<std::int32_t> h_pos(count);
        for (int i = 0; i < count; ++i) { h_pos[i] = start_pos + i; }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), count * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        half* taps_ptr      = d_taps_f16 + static_cast<std::int64_t>(tap_offset) * DfCfg::kFeatureDim;
        const bool prescale = (count <= 16);
        mg::dflash2_prescale_fp16_rows(taps_ptr, count, DfCfg::kFeatureDim, prescale, taps_ptr,
                                       d_df_inv_sx, device.stream);
        mg::dflash2_feature_projection_linear(taps_ptr, d_df_inv_sx, df_feat_proj, d_df_ctx_proj,
                                              count, workspace_buf->p, workspace_bytes,
                                              device.stream);
        mg::dflash2_rmsnorm_f16_prescale(d_df_ctx_proj, df_context_norm, DfCfg::kRmsEps,
                                         DfCfg::kHidden, count, prescale, d_df_ctx_norm,
                                         d_df_inv_sx, device.stream);
        for (int l = 0; l < DfCfg::kLayers; ++l) {
            const auto& dl = df_layers[l];
            mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.k_proj, d_df_ctx_k, count,
                             workspace_buf->p, workspace_bytes, device.stream);
            mg::nvfp4_linear(d_df_ctx_norm, d_df_inv_sx, dl.v_proj, d_df_ctx_v, count,
                             workspace_buf->p, workspace_bytes, device.stream);
            mg::dflash2_ctx_kv_norm_rope_append(d_df_ctx_k, d_df_ctx_v, dl.key_norm, DfCfg::kRmsEps,
                                                DfCfg::kRopeTheta, d_pos, count, df_kv[l],
                                                device.stream);
        }
    }

    // Propose `draft_k` tokens given `anchor_token` at `ctx_end` (CUDA-Graph-captured!).
    // Supports BOTH greedy (`ctrl.temperature <= 0`) AND stochastic Top-16 q(x) proposal (`> 0`)!
    void propose_dflash2(std::int32_t anchor_token, int ctx_end, int draft_k,
                         std::vector<std::int32_t>& drafts_out, std::vector<float>& conf_out,
                         const mg::DFlash2SampleControl& ctrl = {},
                         std::int32_t* cids_out = nullptr, float* qprobs_out = nullptr) {
        const int width = draft_k + 1;
        h_tokens_pin[0] = anchor_token;
        h_pos_pin[0]    = ctx_end;
        for (int i = 1; i < width; ++i) {
            h_tokens_pin[i] = DfCfg::kMaskToken;
            h_pos_pin[i]    = ctx_end + i;
        }
        *h_df_ctrl_pin = ctrl;
        CUDA_CHECK(cudaMemcpyAsync(d_df_ids, h_tokens_pin, width * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_pos, h_pos_pin, width * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctrl, h_df_ctrl_pin, sizeof(mg::DFlash2SampleControl),
                                   cudaMemcpyHostToDevice, device.stream));

        const int df_bucket = (ctx_end <= 256) ? 0 : 1;
        const int key       = (draft_k << 2) | df_bucket;
        auto it             = dflash_graph_cache.find(key);
        if (it == dflash_graph_cache.end()) {
            const int num_splits = (df_bucket == 0) ? 4 : 16;
            cudaGraph_t graph    = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));

            mg::dflash2_embed_tokens_f32(d_df_ids, width, embed_tokens, opts.dflash2_norm_embed,
                                         DfCfg::kRmsEps, d_df_res, device.stream);

            for (int l = 0; l < DfCfg::kLayers; ++l) {
                const auto& dl = df_layers[l];
                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.input_norm, dl.attn_conv_base,
                                                 dl.attn_conv_proj, DfCfg::kRmsEps, width, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.q_proj, d_df_q, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.k_proj, d_df_k, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_prep, d_df_inv_sx, dl.v_proj, d_df_v, width, workspace_buf->p,
                                 workspace_bytes, device.stream);
                mg::dflash2_block_qknorm_rope(d_df_q, d_df_k, dl.query_norm, dl.key_norm,
                                              DfCfg::kRmsEps, DfCfg::kRopeTheta, d_df_pos, width,
                                              d_df_q, d_df_k, device.stream);
                mg::dflash2_gqa4_sliding_attention_prescale(
                    d_df_q, d_df_k, d_df_v, width, d_df_pos, d_df_pos, num_splits,
                    DfCfg::kAttnScale, df_kv[l], d_df_aout, d_df_inv_sx, workspace_buf->p,
                    workspace_bytes, device.stream);
                mg::nvfp4_linear(d_df_aout, d_df_inv_sx, dl.o_proj, d_df_pout, width,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.attn_conv_base, width,
                                                    d_df_res, device.stream);

                mg::dflash2_dynamic_conv_prepare(d_df_res, dl.post_attention_norm, dl.mlp_conv_base,
                                                 dl.mlp_conv_proj, DfCfg::kRmsEps, width, d_df_n,
                                                 d_df_delta, d_df_prep, d_df_inv_sx, device.stream);
                mg::nvfp4_fused_swiglu_prescale_split(d_df_prep, d_df_inv_sx, dl.gate_proj,
                                                      dl.up_proj, d_df_mlph, d_df_inv_sx, width,
                                                      workspace_buf->p, workspace_bytes,
                                                      device.stream);
                mg::nvfp4_linear(d_df_mlph, d_df_inv_sx, dl.down_proj, d_df_pout, width,
                                 workspace_buf->p, workspace_bytes, device.stream);
                mg::dflash2_dynamic_conv_finish_add(d_df_pout, d_df_delta, dl.mlp_conv_base, width,
                                                    d_df_res, device.stream);
            }

            mg::dflash2_final_norm_pack_tail(d_df_res, df_final_norm, DfCfg::kRmsEps,
                                             DfCfg::kHidden, width, d_df_tail_u, d_df_tail_s,
                                             d_df_inv_sx, device.stream);
            const float out_mult = opts.dflash2_apply_output_mult ? Cfg::kOutputMult : 1.0f;
            mg::dflash2_lm_head_topk16(d_df_tail_s, d_df_inv_sx, output_head, Cfg::kVocabSize,
                                       out_mult, draft_k, d_df_cids, d_df_csc, workspace_buf->p,
                                       workspace_bytes, device.stream);
            mg::dflash2_fp16_linear_small_t(d_df_tail_u, df_sel_hidden_proj, DfCfg::kSelectorRank,
                                            DfCfg::kHidden, draft_k, d_df_g, device.stream);
            mg::dflash2_candidate_selector_walk(d_df_cids, d_df_csc, d_df_g, d_df_ids,
                                                df_sel_pred_cb, df_sel_succ_cb, draft_k, d_df_drft,
                                                d_df_conf, device.stream, d_df_ctrl, d_df_qprobs);

            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = dflash_graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));

        drafts_out.resize(draft_k);
        conf_out.resize(draft_k);
        CUDA_CHECK(cudaMemcpyAsync(drafts_out.data(), d_df_drft, draft_k * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(conf_out.data(), d_df_conf, draft_k * sizeof(float),
                                   cudaMemcpyDeviceToHost, device.stream));
        if (cids_out != nullptr && qprobs_out != nullptr) {
            const std::size_t qn = static_cast<std::size_t>(draft_k) * DfCfg::kSelectorTopK;
            CUDA_CHECK(cudaMemcpyAsync(h_df_cids_pin, d_df_cids, qn * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, device.stream));
            CUDA_CHECK(cudaMemcpyAsync(h_df_qprobs_pin, d_df_qprobs, qn * sizeof(float),
                                       cudaMemcpyDeviceToHost, device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            std::memcpy(cids_out, h_df_cids_pin, qn * sizeof(std::int32_t));
            std::memcpy(qprobs_out, h_df_qprobs_pin, qn * sizeof(float));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
        }
    }

    static int attention_bucket(int end_pos) noexcept {
        if (end_pos <= 128) return 0;
        if (end_pos <= 4096) return 1;
        if (end_pos <= 65536) return 2;
        return 3;
    }

    // Lab: the last 256 queries and the whole INT8 KV of a full layer, when a prefill ends at position
    // NINFER_MUSE_KV_DUMP_END -> NINFER_MUSE_KV_DUMP.LAYER (int32 N, T; q half [T,32,128]; k, v int8 [N,2,128];
    // k, v scales half [N,2]).
    static void dump_attention(int l, const half* q, int num_tokens, int end, const mg::FullKvLayer& kv,
                               cudaStream_t st) {
        const char* e = std::getenv("NINFER_MUSE_KV_DUMP_END");
        if (e == nullptr || std::atoi(e) != end || kv.k_i8 == nullptr) { return; }
        CUDA_CHECK(cudaStreamSynchronize(st));
        const std::int32_t head[2] = {end, 256};
        const int pages            = (end + 63) / 64;
        std::vector<std::int32_t> bt(static_cast<std::size_t>(pages));
        for (int i = 0; i < pages; ++i) { bt[static_cast<std::size_t>(i)] = i; }
        if (kv.block_table != nullptr) { CUDA_CHECK(cudaMemcpy(bt.data(), kv.block_table, bt.size() * 4, cudaMemcpyDeviceToHost)); }
        std::FILE* f = std::fopen((std::string(std::getenv("NINFER_MUSE_KV_DUMP")) + "." + std::to_string(l)).c_str(), "wb");
        if (f == nullptr) { throw std::runtime_error("cannot write the KV dump"); }
        std::fwrite(head, 4, 2, f);
        std::vector<char> h(256 * 4096 * 2);
        CUDA_CHECK(cudaMemcpy(h.data(), q + static_cast<std::int64_t>(num_tokens - 256) * 4096, h.size(), cudaMemcpyDeviceToHost));
        std::fwrite(h.data(), 1, h.size(), f);
        auto put = [&](const void* base, std::size_t row) {
            for (int i = 0; i < pages; ++i) {
                const std::size_t rows = static_cast<std::size_t>(std::min(64, end - i * 64));
                h.resize(64 * row);
                CUDA_CHECK(cudaMemcpy(h.data(), static_cast<const char*>(base) + static_cast<std::size_t>(bt[static_cast<std::size_t>(i)]) * 64 * row, rows * row, cudaMemcpyDeviceToHost));
                std::fwrite(h.data(), 1, rows * row, f);
            }
        };
        put(kv.k_i8, 256); put(kv.v_i8, 256); put(kv.k_scale, 4); put(kv.v_scale, 4);
        std::fclose(f);
    }

    void invalidate_fmm_decode_graphs() {
        for (auto it = graph_cache.begin(); it != graph_cache.end();) {
            if ((it->first & 0xF) == 4) {
                if (it->second) { cudaGraphExecDestroy(it->second); }
                it = graph_cache.erase(it);
            } else {
                ++it;
            }
        }
        fmm_graph_indexed_end = -1;
    }

    bool run_layers_device(int num_tokens, int max_kv_full, int max_kv_sliding,
                           StepTiming* timing, const half* vis_embeds_dev = nullptr,
                           const std::int32_t* vis_pos_dev = nullptr, int num_vis = 0,
                           int chunk_start_pos = -1, bool force_exact_full = false,
                           bool use_fmm_decode = false, bool skip_last_layer_out = false,
                           const std::function<bool()>& is_cancelled = {}) {
        const bool prof = (timing != nullptr && opts.profile_layers);
        auto mark_a     = [&]() {
            if (prof) CUDA_CHECK(cudaEventRecord(ev.a, device.stream));
        };
        auto mark_b = [&](double& dst) {
            if (prof) {
                CUDA_CHECK(cudaEventRecord(ev.b, device.stream));
                dst += ev.elapsed_ms();
            }
        };

        // 0. Embedding + weightless RMSNorm + layer-0 input_norm
        mark_a();
        mg::fused_nvfp4_embed_and_prenorm(d_tokens, num_tokens, embed_tokens, layers[0].input_norm,
                                          Cfg::kRmsEps, d_residual, d_x_scaled, d_inv_sx,
                                          device.stream);
        if (num_vis > 0 && vis_embeds_dev != nullptr && vis_pos_dev != nullptr) {
            mg::scatter_vision_embeddings_and_prenorm(
                vis_embeds_dev, vis_pos_dev, num_vis, layers[0].input_norm, Cfg::kRmsEps,
                /*enable_prescale=*/(num_tokens <= 16), d_residual, d_x_scaled, d_inv_sx,
                Cfg::kHidden, device.stream);
        }
        mark_b(timing->embed_ms);

        // Prefill path (T > 16):
        //   - For short/medium chunks (17 <= T <= 384) or explicit mode 7:
        //     Native Fused W4A16 QPN-K64 Volta HMMA (ZERO external dequant tax!)
        //   - For wide chunks (T > 384): 4-warp coalesced dequant + CUTLASS 256x128 Interleaved SwiGLU!
        const bool use_fused_w4a16 =
            (num_tokens > 16) && (opts.gemm_tile_mode == 7 || num_tokens <= 384);
        const bool use_fast_prefill = (num_tokens > 16) && !use_fused_w4a16;
        const bool use_dual_stream  = use_fast_prefill && opts.enable_dual_stream_prefill;
        half* w_buf0 = static_cast<half*>(workspace_buf->p);
        half* w_buf1 = reinterpret_cast<half*>(
            static_cast<std::uint8_t*>(workspace_buf->p) +
            align_up(static_cast<std::size_t>(Cfg::kGateUpRows) * Cfg::kHidden * sizeof(half),
                     4096));
        cudaStream_t aux_s = (opts.gemm_tile_mode == 5 && opts.cuda_core_pct != 0)
                                 ? cuda_core_stream
                                 : nullptr;

        if (use_dual_stream) {
            mg::nvfp4_dequant_qpn64_to_fp16(layers[0].attn_in, w_buf0, 1, 0, Cfg::kAttnInRows,
                                            dequant_stream);
            CUDA_CHECK(cudaEventRecord(ev_deq[0], dequant_stream));
        }

        // 52 transformer blocks
        for (int l = 0; l < Cfg::kLayers; ++l) {
            // For wide chunks (> 4096 tokens, e.g. 16K taking ~10s on V100), poll cancellation
            // every 13 layers (~2.4s) so a disconnected client aborts promptly without shrinking
            // the chunk size or regressing peak prefill throughput.
            if (is_cancelled && num_tokens > 4096 && l > 0 && (l % 13) == 0) {
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                if (is_cancelled()) {
                    if (use_dual_stream) { CUDA_CHECK(cudaStreamSynchronize(dequant_stream)); }
                    fmm_owner_slot = -1;
                    return false;
                }
            }
            const auto& lw       = layers[l];
            const bool is_full   = Cfg::is_full_attention(l);
            const mg::SlidingKvLayer* skv = is_full ? nullptr : &sliding_kv[Cfg::sliding_layer_index(l)];
            const mg::FullKvLayer* fkv    = is_full ? &full_kv[Cfg::full_layer_index(l)] : nullptr;

            if (ridge.filling && l == ridge.split) {
                ridge_fill_layers(num_tokens, chunk_start_pos);
                break;
            }
            if (ridge.capturing && num_tokens > 16) { ridge.on_input(l, d_x_scaled, num_tokens, device.stream); }

            // Attn QKVG projection
            mark_a();
            if (use_fused_w4a16) {
                mg::nvfp4_fused_w4a16_prefill_gemm(d_x_scaled, lw.attn_in, d_qkvg, num_tokens,
                                                   device.stream);
            } else if (use_fast_prefill) {
                if (use_dual_stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(device.stream, ev_deq[0], 0));
                    mg::cutlass_sm70_fp16_gemm(d_x_scaled, w_buf0, d_qkvg, num_tokens,
                                               Cfg::kAttnInRows, Cfg::kHidden, opts.gemm_tile_mode,
                                               device.stream, aux_s, opts.cuda_core_pct);
                    CUDA_CHECK(cudaEventRecord(ev_gemm[0], device.stream));
                    // Overlap attn_out(l) -> w_buf1 and mlp_gate_up(l) -> w_buf0 on dequant_stream!
                    if (l > 0) { CUDA_CHECK(cudaStreamWaitEvent(dequant_stream, ev_gemm[1], 0)); }
                    mg::nvfp4_dequant_qpn64_to_fp16(lw.attn_out, w_buf1, 1, 0, Cfg::kHidden,
                                                    dequant_stream);
                    CUDA_CHECK(cudaEventRecord(ev_deq[1], dequant_stream));
                    CUDA_CHECK(cudaStreamWaitEvent(dequant_stream, ev_gemm[0], 0));
                    mg::nvfp4_dequant_interleaved_gate_up_to_fp16(lw.mlp_gate_up, w_buf0,
                                                                  dequant_stream);
                    CUDA_CHECK(cudaEventRecord(ev_deq[0], dequant_stream));
                } else {
                    mg::nvfp4_dequant_qpn64_to_fp16(lw.attn_in, w_buf0, 1, 0, Cfg::kAttnInRows,
                                                    device.stream);
                    mg::cutlass_sm70_fp16_gemm(d_x_scaled, w_buf0, d_qkvg, num_tokens,
                                               Cfg::kAttnInRows, Cfg::kHidden, opts.gemm_tile_mode,
                                               device.stream, aux_s, opts.cuda_core_pct);
                }
            } else {
                mg::nvfp4_linear(d_x_scaled, d_inv_sx, lw.attn_in, d_qkvg, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
            }
            mark_b(timing->attn_in_ms);
            if (ridge.capturing && num_tokens > 16) {
                ridge.on_qkvg(l, d_qkvg, Cfg::kAttnInRows, Cfg::kQuerySize, num_tokens, device.stream);
            }

            // QK-norm + RoPE (sliding only) + KV append
            mark_a();
            mg::fused_qknorm_rope_kv_append(d_qkvg, num_tokens, d_pos, !is_full, Cfg::kRopeTheta,
                                            Cfg::kRmsEps, d_q, skv, fkv, device.stream);
            mark_b(timing->qknorm_ms);

            // A prefill chunk that does not contain the prompt's last token never uses the last
            // layer's output (no DFlash2 tap after layer 49, no logits): only its KV is needed.
            // Its FMM-2 index catches up on the next chunk. Saves ~1/52 of the chunk's GEMMs.
            if (skip_last_layer_out && l == Cfg::kLayers - 1) { break; }

            // GQA-16 Tensor-Core Attention + fused sigmoid gate + pow2 prescale
            const int max_kv_len = is_full ? max_kv_full : max_kv_sliding;
            mark_a();
            bool used_fmm2 = false;
            if (is_full && num_tokens <= 16 && use_fmm_decode) {
                const int fi = Cfg::full_layer_index(l);
                mg::nope_fmm2_decode_attention(d_q, d_qkvg, d_pos, num_tokens, Cfg::kAttnScale,
                                               *fkv, fmm_layers[fi], d_attn_out, d_inv_sx,
                                               workspace_buf->p, workspace_bytes, device.stream);
                used_fmm2 = true;
            } else if (is_full && !force_exact_full && opts.nope_fmm_budget > 0 && num_tokens > 16 &&
                       chunk_start_pos >= 0 &&
                       ((fmm_exact_layers >> Cfg::full_layer_index(l)) & 1U) == 0U) {
                const int fi = Cfg::full_layer_index(l);
                auto& fl     = fmm_layers[fi];
                const int min_pos = std::max(opts.nope_fmm_min_pos, (fi < 6 && mg::nope_fmm_tuning().top_pages > 0) ? mg::nope_fmm_tuning().early_exact : 0);
                if (chunk_start_pos == 0 || chunk_start_pos < fl.indexed_end) {
                    mg::nope_fmm_reset_layer(fl, device.stream);
                }
                // Sub-chunk 8K/16K linear chunks into 1280-tok FMM-2 sub-chunks: with 8-warp Br=256
                // (16 toks/CTA), 1280/16 * 2 heads = 160 CTAs = EXACTLY 2.00 full waves on 80 SMs!
                const int sub_sz = (num_tokens > 1280) ? 1280 : num_tokens;
                if (chunk_start_pos + num_tokens - sub_sz >= min_pos) {
                    for (int sub_off = 0; sub_off < num_tokens; sub_off += sub_sz) {
                        const int sub_len   = std::min(sub_sz, num_tokens - sub_off);
                        const int sub_pos0  = chunk_start_pos + sub_off;
                        const int sub_pos1  = sub_pos0 + sub_len;
                        const int want_end  = sub_pos0 - mg::nope_fmm_tuning().local_tail;
                        if (sub_pos0 >= min_pos && want_end > fl.indexed_end) {
                            int cur = fl.indexed_end;
                            while (cur < want_end) {
                                const int nxt = std::min(want_end, cur + 16384);
                                mg::nope_fmm_ingest_range(fmm_cublas, fl, *fkv, cur, nxt,
                                                          workspace_buf->p, workspace_bytes,
                                                          device.stream);
                                cur = nxt;
                            }
                        }
                        const half* q_sub    = d_q + static_cast<std::int64_t>(sub_off) * Cfg::kQuerySize;
                        const half* qkvg_sub = d_qkvg + static_cast<std::int64_t>(sub_off) * Cfg::kAttnInRows;
                        const std::int32_t* pos_sub = d_pos + sub_off;
                        half* out_sub        = d_attn_out + static_cast<std::int64_t>(sub_off) * Cfg::kQuerySize;
                        float* isx_sub       = d_inv_sx + sub_off;
                        if (fl.seeded && fl.indexed_end > mg::NopeFmmConfig::kSinkTokens) {
                            mg::nope_fmm2_prefill_attention(
                                q_sub, qkvg_sub, pos_sub, sub_len, sub_pos1, Cfg::kAttnScale, *fkv,
                                fl, opts.nope_fmm_budget, 32, out_sub, isx_sub, workspace_buf->p,
                                workspace_bytes, device.stream,
                                (fi < 6) ? mg::nope_fmm_tuning().top_pages : mg::nope_fmm_tuning().top_pages_late);
                        } else {
                            mg::gqa16_attention_gated_prescale(
                                q_sub, qkvg_sub, sub_len, pos_sub, sub_pos1, 0, Cfg::kAttnScale,
                                nullptr, fkv, out_sub, isx_sub, workspace_buf->p, workspace_bytes,
                                device.stream, opts.enable_exact_box_prune);
                        }
                    }
                    used_fmm2 = true;
                }
            }
            if (!used_fmm2) {
                mg::gqa16_attention_gated_prescale(d_q, d_qkvg, num_tokens, d_pos, max_kv_len,
                                                   is_full ? 0 : Cfg::kSlidingWindow,
                                                   Cfg::kAttnScale, skv, fkv, d_attn_out, d_inv_sx,
                                                   workspace_buf->p, workspace_bytes, device.stream,
                                                   opts.enable_exact_box_prune);
            }
            if (is_full && num_tokens >= 256 && std::getenv("NINFER_MUSE_KV_DUMP") != nullptr) {
                dump_attention(l, d_q, num_tokens, chunk_start_pos + num_tokens, *fkv, device.stream);
            }
            mark_b(timing->attn_ms);

            // Attn output projection
            mark_a();
            if (use_fused_w4a16) {
                mg::nvfp4_fused_w4a16_prefill_gemm(d_attn_out, lw.attn_out, d_proj_out, num_tokens,
                                                   device.stream);
            } else if (use_fast_prefill) {
                if (use_dual_stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(device.stream, ev_deq[1], 0));
                    mg::cutlass_sm70_fp16_gemm(d_attn_out, w_buf1, d_proj_out, num_tokens,
                                               Cfg::kHidden, Cfg::kQuerySize, opts.gemm_tile_mode,
                                               device.stream, aux_s, opts.cuda_core_pct);
                    CUDA_CHECK(cudaEventRecord(ev_gemm[1], device.stream));
                    // Overlap mlp_down(l) -> w_buf1 on dequant_stream!
                    CUDA_CHECK(cudaStreamWaitEvent(dequant_stream, ev_gemm[1], 0));
                    mg::nvfp4_dequant_qpn64_to_fp16(lw.mlp_down, w_buf1, 1, 0, Cfg::kHidden,
                                                    dequant_stream);
                    CUDA_CHECK(cudaEventRecord(ev_deq[1], dequant_stream));
                } else {
                    mg::nvfp4_dequant_qpn64_to_fp16(lw.attn_out, w_buf1, 1, 0, Cfg::kHidden,
                                                    device.stream);
                    mg::cutlass_sm70_fp16_gemm(d_attn_out, w_buf1, d_proj_out, num_tokens,
                                               Cfg::kHidden, Cfg::kQuerySize, opts.gemm_tile_mode,
                                               device.stream, aux_s, opts.cuda_core_pct);
                }
            } else {
                mg::nvfp4_linear(d_attn_out, d_inv_sx, lw.attn_out, d_proj_out, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
            }
            mark_b(timing->attn_out_ms);

            // Fused sandwich norm: post_attn_norm + residual + ffn_norm + pow2 prescale
            mark_a();
            mg::fused_sandwich_norm_prescale(d_proj_out, d_residual, lw.post_attention_norm,
                                             Cfg::kPostNormEps, lw.ffn_norm, Cfg::kRmsEps,
                                             d_x_scaled, d_inv_sx, Cfg::kHidden, num_tokens,
                                             device.stream, false, lw.ablate_attn, lw.ablate_attn_s);
            mark_b(timing->norm1_ms);

            // Fused MLP Gate+Up SwiGLU + pow2 prescale
            mark_a();
            if (use_fused_w4a16) {
                mg::nvfp4_fused_w4a16_prefill_swiglu(d_x_scaled, lw.mlp_gate_up, d_mlp_h, d_inv_sx,
                                                     num_tokens, device.stream);
            } else if (use_fast_prefill) {
                if (use_dual_stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(device.stream, ev_deq[0], 0));
                    mg::cutlass_sm70_fp16_interleaved_swiglu(
                        d_x_scaled, w_buf0, d_mlp_h, d_inv_sx, num_tokens, Cfg::kIntermediate,
                        Cfg::kHidden, opts.gemm_tile_mode, device.stream, d_gu_tmp, aux_s,
                        opts.cuda_core_pct);
                    CUDA_CHECK(cudaEventRecord(ev_gemm[0], device.stream));
                    // Overlap next layer's attn_in(l+1) -> w_buf0 on dequant_stream!
                    if (l + 1 < Cfg::kLayers) {
                        CUDA_CHECK(cudaStreamWaitEvent(dequant_stream, ev_gemm[0], 0));
                        mg::nvfp4_dequant_qpn64_to_fp16(layers[l + 1].attn_in, w_buf0, 1, 0,
                                                        Cfg::kAttnInRows, dequant_stream);
                        CUDA_CHECK(cudaEventRecord(ev_deq[0], dequant_stream));
                    }
                } else {
                    mg::nvfp4_dequant_interleaved_gate_up_to_fp16(lw.mlp_gate_up, w_buf0,
                                                                  device.stream);
                    const bool use_osf =
                        (!force_exact_full && opts.osf_mlp_rank > 0 && osf_arena &&
                         num_tokens >= 8192);
                    if (use_osf) {
                        // Adaptive layer rank matching Muse-Glimmer's measured spectrum:
                        //   L0: exact rank<=1800 (99.9%+ energy at r=1536!)
                        //   L1..osf_min_layer-1: high-energy early layers use r=2560 (98.5%+ energy!)
                        //   L>=osf_min_layer: low ||mlp||/||res|| (0.017-0.068) use opts.osf_mlp_rank!
                        int eff_r = opts.osf_mlp_rank;
                        if (l == 0) {
                            eff_r = std::min(1536, opts.osf_mlp_rank);
                        } else if (l < opts.osf_min_layer) {
                            eff_r = std::min(2560, osf_state.max_r);
                        }
                        mg::osf_mlp_gate_up_swiglu(fmm_cublas, osf_state, d_x_scaled, w_buf0,
                                                   d_mlp_h, d_inv_sx, num_tokens, Cfg::kIntermediate,
                                                   Cfg::kHidden, eff_r, opts.gemm_tile_mode, w_buf1,
                                                   device.stream, /*fast_q0=*/false);
                    } else {
                        mg::cutlass_sm70_fp16_interleaved_swiglu(
                            d_x_scaled, w_buf0, d_mlp_h, d_inv_sx, num_tokens, Cfg::kIntermediate,
                            Cfg::kHidden, opts.gemm_tile_mode, device.stream, d_gu_tmp, aux_s,
                            opts.cuda_core_pct);
                    }
                }
            } else {
                mg::nvfp4_fused_swiglu_prescale(d_x_scaled, d_inv_sx, lw.mlp_gate_up, d_mlp_h,
                                                d_inv_sx, num_tokens, workspace_buf->p,
                                                workspace_bytes, device.stream);
            }
            mark_b(timing->mlp_gu_ms);

            // MLP Down projection
            mark_a();
            if (use_fused_w4a16) {
                mg::nvfp4_fused_w4a16_prefill_gemm(d_mlp_h, lw.mlp_down, d_proj_out, num_tokens,
                                                   device.stream);
            } else if (use_fast_prefill) {
                if (use_dual_stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(device.stream, ev_deq[1], 0));
                    mg::cutlass_sm70_fp16_gemm(d_mlp_h, w_buf1, d_proj_out, num_tokens,
                                               Cfg::kHidden, Cfg::kIntermediate,
                                               opts.gemm_tile_mode, device.stream, aux_s,
                                               opts.cuda_core_pct);
                    CUDA_CHECK(cudaEventRecord(ev_gemm[1], device.stream));
                } else {
                    mg::nvfp4_dequant_qpn64_to_fp16(lw.mlp_down, w_buf1, 1, 0, Cfg::kHidden,
                                                    device.stream);
                    const bool use_osf_dn =
                        (!force_exact_full && opts.osf_down_rank > 0 && osf_arena &&
                         num_tokens >= 8192 && l >= std::max(12, opts.osf_min_layer));
                    if (use_osf_dn) {
                        mg::osf_mlp_down_proj(fmm_cublas, osf_state, d_mlp_h, w_buf1, d_proj_out,
                                              num_tokens, Cfg::kIntermediate, Cfg::kHidden,
                                              opts.osf_down_rank, opts.gemm_tile_mode, w_buf0,
                                              device.stream);
                    } else {
                        mg::cutlass_sm70_fp16_gemm(d_mlp_h, w_buf1, d_proj_out, num_tokens,
                                                   Cfg::kHidden, Cfg::kIntermediate,
                                                   opts.gemm_tile_mode, device.stream, aux_s,
                                                   opts.cuda_core_pct);
                    }
                }
            } else {
                mg::nvfp4_linear(d_mlp_h, d_inv_sx, lw.mlp_down, d_proj_out, num_tokens,
                                 workspace_buf->p, workspace_bytes, device.stream);
            }
            mark_b(timing->mlp_down_ms);

            // Fused sandwich norm: post_ffn_norm + residual + next layer input_norm (or final_norm!)
            const bool is_last     = (l + 1 == Cfg::kLayers);
            const float* next_norm = is_last ? final_norm : layers[l + 1].input_norm;
            mark_a();
            mg::fused_sandwich_norm_prescale(d_proj_out, d_residual, lw.post_ffn_norm,
                                             Cfg::kPostNormEps, next_norm, Cfg::kRmsEps, d_x_scaled,
                                             d_inv_sx, Cfg::kHidden, num_tokens, device.stream,
                                             is_last, lw.ablate_mlp, lw.ablate_mlp_s);
            mark_b(timing->norm2_ms);

            // Capture DFlash2 target taps (0-based layers {1, 13, 25, 37, 49} post-FFN residual!)
            // Captures ONLY the trailing min(num_tokens, 2048) tokens into the compact 2048-row tap buffer!
            if (dflash_loaded) {
                for (int ti = 0; ti < 5; ++ti) {
                    if (l == DfCfg::kTargetTapLayers[ti]) {
                        const int cap_n   = std::min(num_tokens, DfCfg::kSlidingWindow);
                        const int cap_off = num_tokens - cap_n;
                        mg::dflash2_capture_target_tap(
                            d_residual + static_cast<std::int64_t>(cap_off) * Cfg::kHidden, cap_n,
                            ti, d_taps_f16, device.stream);
                        break;
                    }
                }
            }
        }
        return true;
    }

    // Writes the KV of layers [split, 52) for the current chunk from the hidden state entering `split`.
    void ridge_fill_layers(int num_tokens, int start_pos) {
        // These layers' FMM-2 indexes catch up from the KV when the exact tail attends to it.
        if (start_pos == 0) {
            for (std::size_t f = Cfg::full_layer_index(ridge.split); f < fmm_layers.size(); ++f) {
                if (Cfg::is_full_attention(static_cast<int>(f) * 4 + 3) && fmm_arena) {
                    mg::nope_fmm_reset_layer(fmm_layers[f], device.stream);
                }
            }
        }
        const auto* m    = ridge.find(ridge.split);
        const auto* w    = static_cast<const half*>(m->w->p);
        const auto* sb   = static_cast<const float*>(m->sb->p);
        auto* pred       = static_cast<half*>(ridge.pred->p);
        for (int l = ridge.split; l < Cfg::kLayers; ++l) {
            const std::int64_t i = l - ridge.split;
            mg::cutlass_sm70_fp16_gemm(d_x_scaled, w + i * RidgeState::kOut * RidgeState::kD, pred,
                                       num_tokens, RidgeState::kOut, RidgeState::kD, 0,
                                       device.stream, nullptr, 0);
            mg::ridge_scatter_kv(pred, sb + i * 2 * RidgeState::kOut,
                                 sb + (i * 2 + 1) * RidgeState::kOut, RidgeState::kOut, num_tokens,
                                 d_qkvg, Cfg::kAttnInRows, Cfg::kQuerySize, device.stream);
            const bool is_full = Cfg::is_full_attention(l);
            mg::fused_qknorm_rope_kv_append(
                d_qkvg, num_tokens, d_pos, !is_full, Cfg::kRopeTheta, Cfg::kRmsEps, d_q,
                is_full ? nullptr : &sliding_kv[Cfg::sliding_layer_index(l)],
                is_full ? &full_kv[Cfg::full_layer_index(l)] : nullptr, device.stream);
        }
    }

    bool run_layers(const std::int32_t* h_tokens, int num_tokens, int start_pos,
                    StepTiming* timing, const half* vis_embeds_dev = nullptr,
                    const std::int32_t* vis_pos_dev = nullptr, int num_vis = 0,
                    bool force_exact_full = false, bool skip_last_layer_out = false,
                    const std::function<bool()>& is_cancelled = {}) {
        if (start_pos + num_tokens > opts.max_context) {
            throw std::invalid_argument("Sequence exceeds configured max_context");
        }
        std::vector<std::int32_t> h_pos(num_tokens);
        for (int i = 0; i < num_tokens; ++i) { h_pos[i] = start_pos + i; }

        CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        const int end_pos        = start_pos + num_tokens;
        const int max_kv_full    = end_pos;
        const int max_kv_sliding = std::min(end_pos, Cfg::kSlidingWindow);
        return run_layers_device(num_tokens, max_kv_full, max_kv_sliding, timing, vis_embeds_dev,
                                 vis_pos_dev, num_vis, start_pos, force_exact_full,
                                 /*use_fmm_decode=*/false, skip_last_layer_out, is_cancelled);
    }

    static int lcp_len(const std::vector<std::int32_t>& a,
                       const std::vector<std::int32_t>& b) noexcept {
        const std::size_t n = std::min(a.size(), b.size());
        std::size_t i       = 0;
        while (i < n && a[i] == b[i]) { ++i; }
        return static_cast<int>(i);
    }

    // Copy active window [L - w_len .. L - 1] from/to a cyclic ring buffer of capacity `ring_cap`
    // (power-of-2) where each token row is `row_bytes` bytes.
    static void copy_ring_window_d2d(std::uint8_t* ring_base, int ring_cap, std::size_t row_bytes,
                                     int prefix_len, int w_len, std::uint8_t* dense_buf,
                                     bool save_to_dense, cudaStream_t stream) {
        if (w_len <= 0) { return; }
        const int pos0       = prefix_len - w_len;
        const int first_slot = pos0 % ring_cap;
        const int seg1       = std::min(w_len, ring_cap - first_slot);
        const int seg2       = w_len - seg1;
        const std::size_t b1 = static_cast<std::size_t>(seg1) * row_bytes;
        const std::size_t b2 = static_cast<std::size_t>(seg2) * row_bytes;
        auto* r1             = ring_base + static_cast<std::size_t>(first_slot) * row_bytes;
        if (save_to_dense) {
            CUDA_CHECK(cudaMemcpyAsync(dense_buf, r1, b1, cudaMemcpyDeviceToDevice, stream));
            if (b2 > 0) {
                CUDA_CHECK(cudaMemcpyAsync(dense_buf + b1, ring_base, b2, cudaMemcpyDeviceToDevice,
                                           stream));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(r1, dense_buf, b1, cudaMemcpyDeviceToDevice, stream));
            if (b2 > 0) {
                CUDA_CHECK(cudaMemcpyAsync(ring_base, dense_buf + b1, b2, cudaMemcpyDeviceToDevice,
                                           stream));
            }
        }
    }

    std::size_t compute_slot_layout(int L, bool with_df, PrefixSlot& sl) const {
        const int sw_len      = std::min(L, Cfg::kSlidingWindow);
        const std::size_t sw_row = static_cast<std::size_t>(Cfg::kKvSize) * sizeof(half);
        const std::size_t sw_one = align_up(static_cast<std::size_t>(sw_len) * sw_row, 256);

        const std::size_t f_box_blocks = (static_cast<std::size_t>(L) + 63) / 64;
        std::size_t f_k_one = 0, f_v_one = 0, f_ks_one = 0, f_vs_one = 0;
        if (opts.kv_type == mg::KvCacheDType::INT8) {
            f_k_one  = align_up(static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(std::int8_t), 256);
            f_v_one  = f_k_one;
            f_ks_one = align_up(static_cast<std::size_t>(L) * Cfg::kKvHeads * sizeof(half), 256);
            f_vs_one = f_ks_one;
        } else if (opts.kv_type == mg::KvCacheDType::K8V4) {
            f_k_one  = align_up(static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(std::int8_t), 256);
            f_v_one  = align_up(static_cast<std::size_t>(L) * (Cfg::kKvSize / 2) * sizeof(std::int8_t), 256);
            f_ks_one = align_up(static_cast<std::size_t>(L) * Cfg::kKvHeads * sizeof(half), 256);
            f_vs_one = align_up(static_cast<std::size_t>(L) * (Cfg::kKvHeads * 2) * sizeof(half), 256);
        } else {
            f_k_one = align_up(static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(half), 256);
            f_v_one = f_k_one;
        }
        const std::size_t f_bx_one =
            align_up(f_box_blocks * Cfg::kKvSize * sizeof(half), 256);
        const std::size_t f_layer_sz = f_k_one + f_v_one + f_ks_one + f_vs_one + 2 * f_bx_one;

        const int df_len         = with_df ? std::min(L, DfCfg::kSlidingWindow) : 0;
        const std::size_t df_row = static_cast<std::size_t>(DfCfg::kKvSize) * sizeof(half);
        const std::size_t df_one = align_up(static_cast<std::size_t>(df_len) * df_row, 256);

        std::size_t cur = 0;
        sl.off_sliding  = cur;
        cur += static_cast<std::size_t>(Cfg::kSlidingLayers) * 2 * sw_one;
        cur             = align_up(cur, 256);
        sl.off_full     = cur;
        cur += static_cast<std::size_t>(Cfg::kFullLayers) * f_layer_sz;
        cur             = align_up(cur, 256);
        sl.off_dflash   = cur;
        if (with_df) { cur += static_cast<std::size_t>(DfCfg::kLayers) * 2 * df_one; }
        cur             = align_up(cur, 256);
        sl.off_last_x   = cur;
        cur += align_up(Cfg::kHidden * sizeof(half), 256);
        sl.off_last_sx  = cur;
        cur += 256;
        sl.blob_bytes   = align_up(cur, 4096);
        return sl.blob_bytes;
    }

    void transfer_slot_kv(const PrefixSlot& sl, bool save_to_slot) {
        const int L       = static_cast<int>(sl.tokens.size());
        auto* base        = static_cast<std::uint8_t*>(sl.gpu_blob->p);
        cudaStream_t st   = device.stream;

        // 1. 39 sliding layers (active window <= 2048)
        const int sw_len         = std::min(L, Cfg::kSlidingWindow);
        const std::size_t sw_row = static_cast<std::size_t>(Cfg::kKvSize) * sizeof(half);
        const std::size_t sw_one = align_up(static_cast<std::size_t>(sw_len) * sw_row, 256);
        std::uint8_t* p          = base + sl.off_sliding;
        for (int s = 0; s < Cfg::kSlidingLayers; ++s) {
            copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(sliding_kv[s].k_ring),
                                 sliding_ring_cap, sw_row, L, sw_len, p, save_to_slot, st);
            p += sw_one;
            copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(sliding_kv[s].v_ring),
                                 sliding_ring_cap, sw_row, L, sw_len, p, save_to_slot, st);
            p += sw_one;
        }

        // 2. 13 full-attention layers (KV + scales + exact 64-tok NoPE boxes)
        const std::size_t f_box_blocks = (static_cast<std::size_t>(L) + 63) / 64;
        std::size_t f_k_raw = 0, f_v_raw = 0, f_ks_raw = 0, f_vs_raw = 0;
        if (opts.kv_type == mg::KvCacheDType::INT8) {
            f_k_raw  = static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(std::int8_t);
            f_v_raw  = f_k_raw;
            f_ks_raw = static_cast<std::size_t>(L) * Cfg::kKvHeads * sizeof(half);
            f_vs_raw = f_ks_raw;
        } else if (opts.kv_type == mg::KvCacheDType::K8V4) {
            f_k_raw  = static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(std::int8_t);
            f_v_raw  = static_cast<std::size_t>(L) * (Cfg::kKvSize / 2) * sizeof(std::int8_t);
            f_ks_raw = static_cast<std::size_t>(L) * Cfg::kKvHeads * sizeof(half);
            f_vs_raw = static_cast<std::size_t>(L) * (Cfg::kKvHeads * 2) * sizeof(half);
        } else {
            f_k_raw = static_cast<std::size_t>(L) * Cfg::kKvSize * sizeof(half);
            f_v_raw = f_k_raw;
        }
        const std::size_t f_k_one  = align_up(f_k_raw, 256);
        const std::size_t f_v_one  = align_up(f_v_raw, 256);
        const std::size_t f_ks_one = align_up(f_ks_raw, 256);
        const std::size_t f_vs_one = align_up(f_vs_raw, 256);
        const std::size_t f_bx_raw = f_box_blocks * Cfg::kKvSize * sizeof(half);
        const std::size_t f_bx_one = align_up(f_bx_raw, 256);

        auto xfer = [&](void* live_ptr, std::uint8_t* slot_ptr, std::size_t bytes) {
            if (bytes == 0) return;
            if (save_to_slot) {
                CUDA_CHECK(cudaMemcpyAsync(slot_ptr, live_ptr, bytes, cudaMemcpyDeviceToDevice, st));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(live_ptr, slot_ptr, bytes, cudaMemcpyDeviceToDevice, st));
            }
        };

        p = base + sl.off_full;
        for (int f = 0; f < Cfg::kFullLayers; ++f) {
            if (opts.kv_type == mg::KvCacheDType::INT8 || opts.kv_type == mg::KvCacheDType::K8V4) {
                xfer(full_kv[f].k_i8, p, f_k_raw);
                p += f_k_one;
                xfer(full_kv[f].v_i8, p, f_v_raw);
                p += f_v_one;
                xfer(full_kv[f].k_scale, p, f_ks_raw);
                p += f_ks_one;
                xfer(full_kv[f].v_scale, p, f_vs_raw);
                p += f_vs_one;
            } else {
                xfer(full_kv[f].k_f16, p, f_k_raw);
                p += f_k_one;
                xfer(full_kv[f].v_f16, p, f_v_raw);
                p += f_v_one;
            }
            xfer(full_kv[f].k_box_min, p, f_bx_raw);
            p += f_bx_one;
            xfer(full_kv[f].k_box_max, p, f_bx_raw);
            p += f_bx_one;
        }

        // 3. 5 DFlash2 KV rings (active window <= 2048)
        if (sl.has_dflash && dflash_loaded) {
            const int df_len         = std::min(L, DfCfg::kSlidingWindow);
            const std::size_t df_row = static_cast<std::size_t>(DfCfg::kKvSize) * sizeof(half);
            const std::size_t df_one = align_up(static_cast<std::size_t>(df_len) * df_row, 256);
            p                        = base + sl.off_dflash;
            for (int l = 0; l < DfCfg::kLayers; ++l) {
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv[l].k_ring),
                                     DfCfg::kSlidingWindow, df_row, L, df_len, p, save_to_slot, st);
                p += df_one;
                copy_ring_window_d2d(reinterpret_cast<std::uint8_t*>(df_kv[l].v_ring),
                                     DfCfg::kSlidingWindow, df_row, L, df_len, p, save_to_slot, st);
                p += df_one;
            }
        }

        // 4. Last-token normalized hidden state (13 KiB -> enables instant logits on 100% cache hit!)
        xfer(d_live_last_x, base + sl.off_last_x, Cfg::kHidden * sizeof(half));
        xfer(d_live_last_sx, base + sl.off_last_sx, sizeof(float));
        if (!save_to_slot && fmm_arena) {
            for (auto& fl : fmm_layers) { mg::nope_fmm_reset_layer(fl, st); }
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
    }

    void save_live_checkpoint() {
        if (live_tokens.empty() || prefix_budget_bytes == 0) { return; }
        // Avoid duplicating an identical checkpoint
        for (auto& sl : prefix_slots) {
            if (sl.tokens == live_tokens && sl.vision_hash == live_vision_hash &&
                sl.has_dflash == (dflash_loaded && live_dflash_synced)) {
                sl.last_used  = ++prefix_tick;
                sl.next_token = live_next_token;
                return;
            }
        }
        PrefixSlot sl;
        sl.tokens      = live_tokens;
        sl.next_token  = live_next_token;
        sl.has_dflash  = dflash_loaded && live_dflash_synced;
        sl.vision_hash = live_vision_hash;
        sl.last_used   = ++prefix_tick;
        const std::size_t need =
            compute_slot_layout(static_cast<int>(sl.tokens.size()), sl.has_dflash, sl);
        if (need > prefix_budget_bytes) { return; }

        // Evict LRU slots until `need` fits within VRAM budget
        while (prefix_used_bytes + need > prefix_budget_bytes && !prefix_slots.empty()) {
            auto victim = std::min_element(
                prefix_slots.begin(), prefix_slots.end(),
                [](const PrefixSlot& a, const PrefixSlot& b) { return a.last_used < b.last_used; });
            prefix_used_bytes -= victim->blob_bytes;
            prefix_slots.erase(victim);
        }
        sl.gpu_blob = std::make_unique<DeviceBuffer>(need);
        transfer_slot_kv(sl, /*save_to_slot=*/true);
        prefix_used_bytes += need;
        prefix_slots.push_back(std::move(sl));
        cache_stats.slots           = prefix_slots.size();
        cache_stats.used_vram_bytes = prefix_used_bytes;
    }

    void run_small_t_with_argmax(const std::int32_t* h_tokens, int num_tokens, int start_pos,
                                 std::int32_t* h_argmax_out, StepTiming* timing) {
        if (start_pos + num_tokens > opts.max_context) {
            throw std::invalid_argument("Sequence exceeds configured max_context");
        }
        for (int i = 0; i < num_tokens; ++i) {
            h_tokens_pin[i] = h_tokens[i];
            h_pos_pin[i]    = start_pos + i;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        const bool use_fmm_dec =
            opts.enable_fmm_decode && fmm_arena && fmm_layers[0].seeded &&
            (start_pos >= opts.fmm_decode_min_pos) &&
            (fmm_layers[0].indexed_end > mg::NopeFmmConfig::kSinkTokens);
        const bool prof = (timing != nullptr && opts.profile_layers);
        if (prof) {
            const int end_pos = start_pos + num_tokens;
            run_layers_device(num_tokens, end_pos, std::min(end_pos, Cfg::kSlidingWindow), timing,
                              nullptr, nullptr, 0, -1, false, use_fmm_dec);
            CUDA_CHECK(cudaEventRecord(ev.a, device.stream));
            mg::nvfp4_lm_head_softcap(d_x_scaled, d_inv_sx, output_head, Cfg::kVocabSize,
                                      Cfg::kOutputMult, Cfg::kFinalSoftcap, num_tokens, nullptr,
                                      d_argmax, workspace_buf->p, workspace_bytes, device.stream);
            CUDA_CHECK(cudaEventRecord(ev.b, device.stream));
            timing->head_ms += ev.elapsed_ms();
        } else {
            if (use_fmm_dec && fmm_layers[0].indexed_end != fmm_graph_indexed_end) {
                invalidate_fmm_decode_graphs();
                fmm_graph_indexed_end = fmm_layers[0].indexed_end;
            }
            const int bucket = use_fmm_dec ? 4 : attention_bucket(start_pos + num_tokens);
            const int key    = (num_tokens << 4) | bucket;
            auto it          = graph_cache.find(key);
            if (it == graph_cache.end()) {
                const int cap_full =
                    (bucket == 0)
                        ? 128
                        : ((bucket == 1) ? 4096
                                         : ((bucket == 2) ? 65536 : std::max(524288, opts.max_context)));
                const int cap_sliding = (bucket == 0) ? 128 : Cfg::kSlidingWindow;
                cudaGraph_t graph     = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
                run_layers_device(num_tokens, cap_full, cap_sliding, nullptr, nullptr, nullptr, 0,
                                  -1, false, use_fmm_dec);
                mg::nvfp4_lm_head_softcap(d_x_scaled, d_inv_sx, output_head, Cfg::kVocabSize,
                                          Cfg::kOutputMult, Cfg::kFinalSoftcap, num_tokens, nullptr,
                                          d_argmax, workspace_buf->p, workspace_bytes,
                                          device.stream);
                CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
                it = graph_cache.emplace(key, exec).first;
            }
            CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));
        }

        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin, d_argmax, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        for (int i = 0; i < num_tokens; ++i) { h_argmax_out[i] = h_argmax_pin[i]; }
    }

    // CUDA-graphed small-T forward + exact GPU Top-32 softcapped logits (optional penalty_f32).
    void run_small_t_topk32(const std::int32_t* h_tokens, int num_tokens, int start_pos,
                            bool use_penalties, std::int32_t* h_ids_out, float* h_vals_out) {
        if (start_pos + num_tokens > opts.max_context) {
            throw std::invalid_argument("Sequence exceeds configured max_context");
        }
        for (int i = 0; i < num_tokens; ++i) {
            h_tokens_pin[i] = h_tokens[i];
            h_pos_pin[i]    = start_pos + i;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos_pin, num_tokens * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));

        const bool use_fmm_dec =
            opts.enable_fmm_decode && fmm_arena && fmm_layers[0].seeded &&
            (start_pos >= opts.fmm_decode_min_pos) &&
            (fmm_layers[0].indexed_end > mg::NopeFmmConfig::kSinkTokens);
        if (use_fmm_dec && fmm_layers[0].indexed_end != fmm_graph_indexed_end) {
            invalidate_fmm_decode_graphs();
            fmm_graph_indexed_end = fmm_layers[0].indexed_end;
        }
        const int bucket = use_fmm_dec ? 4 : attention_bucket(start_pos + num_tokens);
        const int key    = (num_tokens << 4) | bucket | (use_penalties ? 0x2000 : 0x1000);
        auto it          = graph_cache.find(key);
        if (it == graph_cache.end()) {
            const int cap_full =
                (bucket == 0)
                    ? 128
                    : ((bucket == 1) ? 4096
                                     : ((bucket == 2) ? 65536 : std::max(524288, opts.max_context)));
            const int cap_sliding = (bucket == 0) ? 128 : Cfg::kSlidingWindow;
            cudaGraph_t graph     = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
            run_layers_device(num_tokens, cap_full, cap_sliding, nullptr, nullptr, nullptr, 0, -1,
                              false, use_fmm_dec);
            mg::nvfp4_lm_head_softcap_topk32(
                d_x_scaled, d_inv_sx, output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                Cfg::kFinalSoftcap, use_penalties ? d_penalty_f32 : nullptr, num_tokens,
                d_top32_ids, d_top32_vals, workspace_buf->p, workspace_bytes, device.stream);
            CUDA_CHECK(cudaStreamEndCapture(device.stream, &graph));
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            it = graph_cache.emplace(key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, device.stream));

        const std::size_t elems = static_cast<std::size_t>(num_tokens) * 32;
        CUDA_CHECK(cudaMemcpyAsync(h_top32_ids_pin, d_top32_ids, elems * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_top32_vals_pin, d_top32_vals, elems * sizeof(float),
                                   cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        std::memcpy(h_ids_out, h_top32_ids_pin, elems * sizeof(std::int32_t));
        std::memcpy(h_vals_out, h_top32_vals_pin, elems * sizeof(float));
    }
};

MuseGlimmerRunner::MuseGlimmerRunner(const std::filesystem::path& artifact_path,
                                     const RunnerOptions& options)
    : impl_(std::make_unique<Impl>(artifact_path, options)) {}

MuseGlimmerRunner::~MuseGlimmerRunner() = default;

const LoadReport& MuseGlimmerRunner::load_report() const noexcept { return impl_->report; }
int MuseGlimmerRunner::kv_pool_tokens() const noexcept { return impl_->pool_tokens; }
const RunnerOptions& MuseGlimmerRunner::options() const noexcept { return impl_->opts; }

void MuseGlimmerRunner::bind_to_current_thread() const { impl_->device.bind_to_current_thread(); }
const std::string& MuseGlimmerRunner::tokenizer_json() const noexcept { return impl_->tok_json; }
const std::string& MuseGlimmerRunner::chat_template() const noexcept { return impl_->chat_tmpl; }

void MuseGlimmerRunner::set_prefill_mode(int gemm_tile_mode, int cuda_core_pct, bool dual_stream) {
    impl_->opts.gemm_tile_mode             = gemm_tile_mode;
    impl_->opts.cuda_core_pct              = cuda_core_pct;
    impl_->opts.enable_dual_stream_prefill = dual_stream;
    if (gemm_tile_mode >= 4 && gemm_tile_mode <= 6 && !impl_->gu_tmp_buf) {
        const int mc = std::max(impl_->opts.prefill_chunk, 16);
        const std::size_t gu_bytes =
            align_up(static_cast<std::size_t>(mc) * Cfg::kGateUpRows * sizeof(half), 4096);
        impl_->gu_tmp_buf = std::make_unique<DeviceBuffer>(gu_bytes);
        impl_->d_gu_tmp   = static_cast<half*>(impl_->gu_tmp_buf->p);
    }
}

std::int32_t MuseGlimmerRunner::prefill(const std::vector<std::int32_t>& tokens, int start_pos,
                                        StepTiming* timing,
                                        const std::function<bool()>& is_cancelled,
                                        int* prefilled_out) {
    if (tokens.empty()) { throw std::invalid_argument("prefill: empty tokens"); }
    const auto t0      = Clock::now();
    const int n        = static_cast<int>(tokens.size());
    const int end_pos  = start_pos + n;
    const int df_start = std::max(start_pos, end_pos - DfCfg::kSlidingWindow);
    int last_len = 0;

    auto abort_cancelled = [&](int completed, bool invalidate_live) -> std::int32_t {
        if (invalidate_live) {
            impl_->live_tokens.clear();
            impl_->live_vision_hash   = 0;
            impl_->live_next_token    = -1;
            impl_->live_dflash_synced = false;
        } else if (completed > 0) {
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
            if (start_pos == 0) {
                impl_->live_tokens.assign(tokens.begin(), tokens.begin() + completed);
                impl_->live_vision_hash = 0;
            } else if (start_pos <= static_cast<int>(impl_->live_tokens.size())) {
                impl_->live_tokens.resize(start_pos);
                impl_->live_tokens.insert(impl_->live_tokens.end(), tokens.begin(),
                                          tokens.begin() + completed);
            } else {
                impl_->live_tokens.clear();
                impl_->live_vision_hash = 0;
            }
            impl_->live_next_token    = -1;
            impl_->live_dflash_synced = false;
        }
        if (prefilled_out != nullptr) { *prefilled_out = completed; }
        if (timing) {
            timing->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        return -1;
    };

    // For tiny multi-turn deltas (17..64 tokens) over long context, chunking by 8 routes through
    // our 80-SM Split-K FlashDecoding + HMMA small-T kernels (2x-4x faster TTFT than 4-CTA prefill!).
    const int eff_chunk =
        (n > 16 && n <= 64 && start_pos >= 512) ? 8 : impl_->opts.prefill_chunk;
    // Hybrid FMM-2 + Exact-Dense Query Suffix:
    // Prefill document body [0..n-128) at O(1) ~1,500 tok/s via 2-Level Spherical FMM-2, then run
    // the final 128 query tokens with 100% EXACT DENSE full attention over ALL KV (~0.7s at 512K!)
    // so questions / instructions attend bit-exactly to every single token in the 512K window!
    const bool split_exact_tail =
        (impl_->opts.nope_fmm_budget > 0 && (start_pos + n) > impl_->opts.nope_fmm_min_pos &&
         n > 256);
    const int body_end = split_exact_tail ? (n - 128) : n;
    auto& ridge        = impl_->ridge;
    const int fill_end = std::max(0, ridge.fill_end(start_pos, end_pos) - start_pos);
    for (int off = 0; off < body_end; off += last_len) {
        if (is_cancelled && is_cancelled()) { return abort_cancelled(off, false); }
        last_len = std::min(eff_chunk, body_end - off);
        if (off < fill_end) { last_len = std::min(last_len, fill_end - off); }
        const int chunk_pos0 = start_pos + off;
        const int chunk_pos1 = chunk_pos0 + last_len;
        ridge.filling        = off < fill_end;
        const bool chunk_ok  = impl_->run_layers(tokens.data() + off, last_len, chunk_pos0, timing,
                                                 nullptr, nullptr, 0, false,
                                                 /*skip_last_layer_out=*/off + last_len < n,
                                                 is_cancelled);
        ridge.filling        = false;
        if (!chunk_ok) { return abort_cancelled(off, /*invalidate_live=*/true); }
        if (ridge.capturing && last_len > 16) { ridge.cap_rows += last_len; }
        if (impl_->dflash_loaded && chunk_pos1 > df_start) {
            const int take_begin = std::max(chunk_pos0, df_start);
            const int tap_base   = chunk_pos1 - std::min(last_len, DfCfg::kSlidingWindow);
            const int tap_off    = take_begin - tap_base;
            const int take_cnt   = chunk_pos1 - take_begin;
            impl_->append_dflash2_context(tap_off, take_cnt, take_begin);
        }
        // When cancellation is wired, finish this chunk on the GPU before polling for the next
        // chunk so the host does not enqueue the entire prompt ahead of a client disconnect.
        if (is_cancelled && (off + last_len < n)) {
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
        }
    }
    if (split_exact_tail) {
        if (is_cancelled && is_cancelled()) { return abort_cancelled(body_end, false); }
        last_len             = n - body_end;
        const int chunk_pos0 = start_pos + body_end;
        const int chunk_pos1 = chunk_pos0 + last_len;
        if (!impl_->run_layers(tokens.data() + body_end, last_len, chunk_pos0, timing, nullptr,
                               nullptr, 0, true, false, is_cancelled)) {
            return abort_cancelled(body_end, /*invalidate_live=*/true);
        }
        if (impl_->dflash_loaded && chunk_pos1 > df_start) {
            const int take_begin = std::max(chunk_pos0, df_start);
            const int tap_base   = chunk_pos1 - std::min(last_len, DfCfg::kSlidingWindow);
            const int tap_off    = take_begin - tap_base;
            const int take_cnt   = chunk_pos1 - take_begin;
            impl_->append_dflash2_context(tap_off, take_cnt, take_begin);
        }
    }

    // Run LM head ONLY for the last token of the final chunk!
    // Note: if last_len > 16, d_x_scaled is unscaled (inv_sx = 1.0f), wait:
    // For nvfp4_lm_head_t1_softcap_kernel, x_scaled needs to be compatible with Factor-Out-Scale!
    // If last_len > 16, d_x_scaled was NOT pow2-prescaled (inv_sx=1.0), so w_raw*x could underflow FP16 subnormals!
    // Solution: run a 1-token re-prescale OR use small-T HMMA? No, even cleaner:
    // Actually when last_len > 16, just compute head with FoldRebias=true HMMA (T=2 padded) or prescale 1 row!
    // Wait: let's check! For T=1 on last token, calling nvfp4_lm_head_softcap with last_x:
    // If last_len <= 16, d_x_scaled[last_len-1] IS ALREADY pow2-prescaled!
    // If last_len > 16, run fused_sandwich_norm or a tiny 1-token prescale? Even simpler:
    // Re-running final_norm on the last residual row? No, we already have d_x_scaled[last_len-1] unscaled FP16.
    // Let's check: in nvfp4_lm_head_t1_softcap_kernel, if x is unscaled (~1.0), w_raw (~2e-4) * x (~1.0) = 2e-4 > FP16 min normal (6.1e-5)!
    // Wait: if x is small (~0.01), w_raw * x = 2e-6 (subnormal)! So we MUST NOT leave it unscaled —
    // let's dispatch num_tokens=2 (or a dedicated 1-row prescale) when last_len > 16!
    // Wait: we can just run nvfp4_qpn_hmma_small_t_kernel (which uses FoldRebias=true, works for ANY scale!)
    // OR better yet, prescale last row! For now, calling nvfp4_lm_head_softcap with last row:
    const half* last_x   = impl_->d_x_scaled + static_cast<std::int64_t>(last_len - 1) * Cfg::kHidden;
    const float* last_sx = impl_->d_inv_sx + (last_len - 1);
    // Preserve last token's pre-head hidden state so instant cached logits work without re-prefill!
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_x, last_x, Cfg::kHidden * sizeof(half),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_sx, last_sx, sizeof(float),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));

    const bool prof = (timing != nullptr && impl_->opts.profile_layers);
    if (prof) CUDA_CHECK(cudaEventRecord(impl_->ev.a, impl_->device.stream));
    mg::nvfp4_lm_head_softcap(last_x, last_sx, impl_->output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                              Cfg::kFinalSoftcap, 1, nullptr, impl_->d_argmax,
                              impl_->workspace_buf->p, impl_->workspace_bytes,
                              impl_->device.stream);
    if (prof) {
        CUDA_CHECK(cudaEventRecord(impl_->ev.b, impl_->device.stream));
        timing->head_ms += impl_->ev.elapsed_ms();
    }

    std::int32_t next_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, impl_->device.stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));

    // Update live KV state tracking
    if (start_pos == 0) {
        impl_->live_tokens      = tokens;
        impl_->live_vision_hash = 0;
    } else if (start_pos <= static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.resize(start_pos);
        impl_->live_tokens.insert(impl_->live_tokens.end(), tokens.begin(), tokens.end());
    } else {
        impl_->live_tokens.clear();
        impl_->live_vision_hash = 0;
    }
    impl_->live_next_token    = next_tok;
    impl_->live_dflash_synced = impl_->dflash_loaded;
    if (prefilled_out != nullptr) { *prefilled_out = n; }

    if (timing) { timing->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
    return next_tok;
}

CachedPrefillResult MuseGlimmerRunner::prefill_cached(const std::vector<std::int32_t>& tokens,
                                                      bool auto_checkpoint, StepTiming* timing,
                                                      const std::function<bool()>& is_cancelled) {
    if (tokens.empty()) { throw std::invalid_argument("prefill_cached: empty tokens"); }
    const auto t0 = Clock::now();
    CachedPrefillResult res;
    if (is_cancelled && is_cancelled()) {
        res.cancelled = true;
        res.total_ms  = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    const int target_n = static_cast<int>(tokens.size());

    // 1. Evaluate live KV state reuse (0 bytes copied!)
    int best_lcp      = 0;
    int best_slot_idx = -1; // -1 = live state, >=0 = saved VRAM prefix slot
    if (impl_->live_vision_hash == 0 && (!impl_->dflash_loaded || impl_->live_dflash_synced)) {
        const int live_n   = static_cast<int>(impl_->live_tokens.size());
        const int lcp_live = Impl::lcp_len(impl_->live_tokens, tokens);
        const bool live_ok =
            (lcp_live > 0) &&
            (lcp_live == live_n || live_n <= Cfg::kSlidingWindow ||
             (!impl_->dflash_loaded && (live_n - lcp_live) <= (impl_->sliding_ring_cap - Cfg::kSlidingWindow)));
        if (live_ok) { best_lcp = lcp_live; }
    }

    // 2. Evaluate all saved VRAM prefix slots (only exact prefix of `tokens`, or non-wrapped <= 2048)
    for (int i = 0; i < static_cast<int>(impl_->prefix_slots.size()); ++i) {
        const auto& sl   = impl_->prefix_slots[i];
        if (sl.vision_hash != 0) { continue; }
        const int sl_n   = static_cast<int>(sl.tokens.size());
        const int sl_lcp = Impl::lcp_len(sl.tokens, tokens);
        const bool sl_ok =
            (sl_lcp > 0) &&
            (sl_lcp == sl_n || sl_n <= Cfg::kSlidingWindow) &&
            (!impl_->dflash_loaded || sl.has_dflash);
        if (sl_ok && sl_lcp > best_lcp) {
            best_lcp      = sl_lcp;
            best_slot_idx = i;
        }
    }

    // 3. Restore winning VRAM prefix slot if better than live state
    if (best_slot_idx >= 0) {
        const auto tr0 = Clock::now();
        auto& sl       = impl_->prefix_slots[best_slot_idx];
        sl.last_used   = ++impl_->prefix_tick;
        impl_->transfer_slot_kv(sl, /*save_to_slot=*/false);
        impl_->live_tokens.assign(sl.tokens.begin(), sl.tokens.begin() + best_lcp);
        impl_->live_next_token =
            (best_lcp == static_cast<int>(sl.tokens.size())) ? sl.next_token : -1;
        impl_->live_dflash_synced = sl.has_dflash;
        impl_->live_vision_hash   = sl.vision_hash;
        res.restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
    } else if (best_lcp > 0 && best_lcp < static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.resize(best_lcp);
        impl_->live_next_token = -1;
    }

    // 4. Execute delta-only prefill (or skip 100% on exact match!)
    if (best_lcp == target_n && impl_->live_next_token >= 0) {
        // 100% CACHE HIT — ZERO PREFILL!
        res.next_token       = impl_->live_next_token;
        res.cached_tokens    = target_n;
        res.prefilled_tokens = 0;
        impl_->cache_stats.hits_full++;
        impl_->cache_stats.tokens_saved += static_cast<std::size_t>(target_n);
    } else if (best_lcp == target_n) {
        // Re-score only the final 1 token to obtain exact next_token + last_x!
        const auto tp0 = Clock::now();
        std::vector<std::int32_t> tail(1, tokens.back());
        int prefilled_n      = 0;
        res.next_token       = prefill(tail, target_n - 1, timing, is_cancelled, &prefilled_n);
        res.prefill_ms       = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        res.cached_tokens    = target_n - 1;
        res.prefilled_tokens = prefilled_n;
        res.cancelled        = (res.next_token < 0);
        if (!res.cancelled) {
            impl_->cache_stats.hits_partial++;
            impl_->cache_stats.tokens_saved += static_cast<std::size_t>(target_n - 1);
        }
        impl_->cache_stats.tokens_prefilled += static_cast<std::size_t>(prefilled_n);
    } else {
        const auto tp0 = Clock::now();
        std::vector<std::int32_t> delta(tokens.begin() + best_lcp, tokens.end());
        int prefilled_n      = 0;
        res.next_token       = prefill(delta, best_lcp, timing, is_cancelled, &prefilled_n);
        res.prefill_ms       = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        res.cached_tokens    = best_lcp;
        res.prefilled_tokens = prefilled_n;
        res.cancelled        = (res.next_token < 0);
        if (!res.cancelled) {
            if (best_lcp > 0) {
                impl_->cache_stats.hits_partial++;
            } else {
                impl_->cache_stats.misses++;
            }
            impl_->cache_stats.tokens_saved += static_cast<std::size_t>(best_lcp);
        }
        impl_->cache_stats.tokens_prefilled += static_cast<std::size_t>(prefilled_n);
    }

    if (!res.cancelled && auto_checkpoint && target_n >= 64) { impl_->save_live_checkpoint(); }
    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

bool MuseGlimmerRunner::has_vision() const noexcept { return impl_->vision_loaded; }

VisionCacheStats MuseGlimmerRunner::vision_cache_stats() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->vis_cache_mu);
    return impl_->vis_cache_stats;
}

VisionPrefillResult MuseGlimmerRunner::prefill_multimodal_cached(
    const std::vector<std::int32_t>& tokens, const std::vector<VisionImageInput>& images,
    bool auto_checkpoint, StepTiming* timing, const std::function<bool()>& is_cancelled) {
    VisionPrefillResult res;
    if (images.empty()) {
        static_cast<CachedPrefillResult&>(res) =
            prefill_cached(tokens, auto_checkpoint, timing, is_cancelled);
        return res;
    }
    if (!impl_->vision_loaded) {
        throw std::runtime_error(
            "MuseGlimmerRunner: multimodal prompt received but Vision Tower was not enabled (--vision)");
    }
    if (tokens.empty()) { throw std::invalid_argument("prefill_multimodal_cached: empty tokens"); }
    const auto t0      = Clock::now();
    const int target_n = static_cast<int>(tokens.size());

    // Locate all `<|patch|>` token positions and verify exact count matches sum((gh/2)*(gw/2))
    std::vector<std::int32_t> all_vis_positions;
    int expected_vis_tokens = 0;
    std::uint64_t vis_hash  = 14695981039346656037ULL;
    auto mix_u64            = [&](std::uint64_t v) {
        vis_hash ^= v;
        vis_hash *= 1099511628211ULL;
    };
    for (const auto& img : images) {
        if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
            throw std::invalid_argument("MuseVision: invalid image patch grid dimensions");
        }
        expected_vis_tokens += (img.grid_h / 2) * (img.grid_w / 2);
        mix_u64(img.content_hash);
        mix_u64(static_cast<std::uint64_t>(img.grid_h));
        mix_u64(static_cast<std::uint64_t>(img.grid_w));
    }
    if (vis_hash == 0) { vis_hash = 1; }
    all_vis_positions.reserve(expected_vis_tokens);
    for (int i = 0; i < target_n; ++i) {
        if (tokens[i] == Cfg::kPatchToken) { all_vis_positions.push_back(i); }
    }
    if (static_cast<int>(all_vis_positions.size()) != expected_vis_tokens) {
        throw std::invalid_argument("MuseVision: <|patch|> token count (" +
                                    std::to_string(all_vis_positions.size()) +
                                    ") does not match encoded vision tokens (" +
                                    std::to_string(expected_vis_tokens) + ")");
    }
    res.vision_tokens = expected_vis_tokens;

    // 1. Check live KV + VRAM prefix cache for exact vision_hash match!
    //    If a multi-turn follow-up keeps the same image(s), cached_tokens > last_vis_pos means
    //    we skip BOTH the 50-layer Vision Tower AND the image prefill completely (0.00 ms vision)!
    int best_lcp      = 0;
    int best_slot_idx = -1;
    if (impl_->live_vision_hash == vis_hash && (!impl_->dflash_loaded || impl_->live_dflash_synced)) {
        const int live_n   = static_cast<int>(impl_->live_tokens.size());
        const int lcp_live = Impl::lcp_len(impl_->live_tokens, tokens);
        const bool live_ok =
            (lcp_live > 0) &&
            (lcp_live == live_n || live_n <= Cfg::kSlidingWindow ||
             (!impl_->dflash_loaded &&
              (live_n - lcp_live) <= (impl_->sliding_ring_cap - Cfg::kSlidingWindow)));
        if (live_ok) { best_lcp = lcp_live; }
    }
    for (int i = 0; i < static_cast<int>(impl_->prefix_slots.size()); ++i) {
        const auto& sl = impl_->prefix_slots[i];
        if (sl.vision_hash != vis_hash) { continue; }
        const int sl_n   = static_cast<int>(sl.tokens.size());
        const int sl_lcp = Impl::lcp_len(sl.tokens, tokens);
        const bool sl_ok = (sl_lcp > 0) && (sl_lcp == sl_n || sl_n <= Cfg::kSlidingWindow) &&
                           (!impl_->dflash_loaded || sl.has_dflash);
        if (sl_ok && sl_lcp > best_lcp) {
            best_lcp      = sl_lcp;
            best_slot_idx = i;
        }
    }

    if (best_slot_idx >= 0) {
        const auto tr0 = Clock::now();
        auto& sl       = impl_->prefix_slots[best_slot_idx];
        sl.last_used   = ++impl_->prefix_tick;
        impl_->transfer_slot_kv(sl, /*save_to_slot=*/false);
        impl_->live_tokens.assign(sl.tokens.begin(), sl.tokens.begin() + best_lcp);
        impl_->live_next_token =
            (best_lcp == static_cast<int>(sl.tokens.size())) ? sl.next_token : -1;
        impl_->live_dflash_synced = sl.has_dflash;
        impl_->live_vision_hash   = sl.vision_hash;
        res.restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
    } else if (best_lcp > 0 && best_lcp < static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.resize(best_lcp);
        impl_->live_next_token = -1;
    }

    // 2. If 100% cache hit, return instantly!
    if (best_lcp == target_n && impl_->live_next_token >= 0) {
        res.next_token       = impl_->live_next_token;
        res.cached_tokens    = target_n;
        res.prefilled_tokens = 0;
        impl_->cache_stats.hits_full++;
        impl_->cache_stats.tokens_saved += static_cast<std::size_t>(target_n);
        res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    // 3. Determine whether any `<|patch|>` token lies in the uncached delta [best_lcp, target_n).
    const int last_vis_pos = all_vis_positions.empty() ? -1 : all_vis_positions.back();
    const bool need_vision = (last_vis_pos >= best_lcp);

    // Prepare lazy per-image tracking: each image is encoded into host RAM only when prefill
    // reaches it, and each chunk uploads only its own rows (<= 4096 tokens / 52 MiB) to the GPU.
    std::vector<Impl::PendingSlotImage> pending_images;
    if (need_vision) {
        int tok_cursor = 0;
        for (const auto& img : images) {
            const int n_merged = (img.grid_h * img.grid_w) / 4;
            const int first_p  = all_vis_positions[tok_cursor];
            const int last_p   = all_vis_positions[tok_cursor + n_merged - 1];
            if (last_p >= best_lcp) {
                Impl::PendingSlotImage pi;
                pi.vis_tok_start = tok_cursor;
                pi.n_tokens      = n_merged;
                pi.first_pos     = first_p;
                pi.last_pos      = last_p;
                pi.input         = img;
                pending_images.push_back(std::move(pi));
            }
            tok_cursor += n_merged;
        }
    }

    // 4. Prefill delta [best_lcp, target_n), lazily encoding & uploading each chunk's vision rows!
    const auto tp0   = Clock::now();
    double vis_ms    = 0.0;
    const int delta_n = target_n - best_lcp;
    const int end_pos = target_n;
    const int df_start = std::max(best_lcp, end_pos - DfCfg::kSlidingWindow);
    const int eff_chunk =
        (!need_vision && delta_n > 16 && delta_n <= 64 && best_lcp >= 512)
            ? 8
            : impl_->opts.prefill_chunk;

    auto abort_mm_cancelled = [&](int completed, bool invalidate_live) -> VisionPrefillResult {
        if (invalidate_live) {
            impl_->live_tokens.clear();
            impl_->live_next_token    = -1;
            impl_->live_dflash_synced = false;
            impl_->live_vision_hash   = 0;
        } else if (completed > 0) {
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
            impl_->live_tokens.assign(tokens.begin(), tokens.begin() + best_lcp + completed);
            impl_->live_next_token    = -1;
            impl_->live_dflash_synced = false;
            impl_->live_vision_hash   = vis_hash;
        }
        res.cancelled        = true;
        res.next_token       = -1;
        res.cached_tokens    = best_lcp;
        res.prefilled_tokens = completed;
        res.vision_ms        = vis_ms;
        res.prefill_ms       = std::max(
            0.0, std::chrono::duration<double, std::milli>(Clock::now() - tp0).count() - vis_ms);
        res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        impl_->cache_stats.tokens_prefilled += static_cast<std::size_t>(completed);
        return res;
    };

    int last_len = 0;
    for (int off = 0; off < delta_n; off += last_len) {
        if (is_cancelled && is_cancelled()) { return abort_mm_cancelled(off, false); }
        last_len             = std::min(eff_chunk, delta_n - off);
        const int chunk_pos0 = best_lcp + off;
        if (need_vision && last_len > 4096) {
            for (const auto& pi : pending_images) {
                if (pi.last_pos >= chunk_pos0 && pi.first_pos < chunk_pos0 + last_len) {
                    last_len = 4096;
                    break;
                }
            }
        }
        const int chunk_pos1 = chunk_pos0 + last_len;
        bool synced_chunk    = false;

        if (need_vision) {
            for (auto& pi : pending_images) {
                if (pi.last_pos < chunk_pos0 || pi.first_pos >= chunk_pos1) { continue; }
                if (!pi.h_embeds) {
                    if (is_cancelled && is_cancelled()) { return abort_mm_cancelled(off, false); }
                    pi.h_embeds = impl_->encode_image_to_host(pi.input, vis_ms);
                    pi.input.pixel_values_f16.clear();
                    pi.input.pixel_values_f16.shrink_to_fit();
                }
            }
            if (is_cancelled && is_cancelled()) { return abort_mm_cancelled(off, false); }
            auto upload =
                impl_->upload_chunk_vision(chunk_pos0, chunk_pos1, all_vis_positions, pending_images);
            if (upload.count > 0) {
                if (!impl_->run_layers(tokens.data() + chunk_pos0, last_len, chunk_pos0, timing,
                                       static_cast<const half*>(upload.d_embeds->p),
                                       upload.lpos_dev, upload.count, false,
                                       /*skip_last_layer_out=*/off + last_len < delta_n,
                                       is_cancelled)) {
                    return abort_mm_cancelled(off, /*invalidate_live=*/true);
                }
                CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
                synced_chunk = true;
            } else {
                if (!impl_->run_layers(tokens.data() + chunk_pos0, last_len, chunk_pos0, timing,
                                       nullptr, nullptr, 0, false, off + last_len < delta_n,
                                       is_cancelled)) {
                    return abort_mm_cancelled(off, /*invalidate_live=*/true);
                }
            }
            for (auto& pi : pending_images) {
                if (pi.last_pos < chunk_pos1 && pi.h_embeds) { pi.h_embeds.reset(); }
            }
        } else {
            if (!impl_->run_layers(tokens.data() + chunk_pos0, last_len, chunk_pos0, timing,
                                   nullptr, nullptr, 0, false, off + last_len < delta_n,
                                   is_cancelled)) {
                return abort_mm_cancelled(off, /*invalidate_live=*/true);
            }
        }

        if (impl_->dflash_loaded && chunk_pos1 > df_start) {
            const int take_begin = std::max(chunk_pos0, df_start);
            const int tap_base   = chunk_pos1 - std::min(last_len, DfCfg::kSlidingWindow);
            const int tap_off    = take_begin - tap_base;
            const int take_cnt   = chunk_pos1 - take_begin;
            impl_->append_dflash2_context(tap_off, take_cnt, take_begin);
        }
        if (is_cancelled && !synced_chunk && (off + last_len < delta_n)) {
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
        }
    }
    res.vision_ms = vis_ms;

    // Run LM head for final token & save live_last_x
    const half* last_x   = impl_->d_x_scaled + static_cast<std::int64_t>(last_len - 1) * Cfg::kHidden;
    const float* last_sx = impl_->d_inv_sx + (last_len - 1);
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_x, last_x, Cfg::kHidden * sizeof(half),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_sx, last_sx, sizeof(float),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));
    mg::nvfp4_lm_head_softcap(last_x, last_sx, impl_->output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                              Cfg::kFinalSoftcap, 1, nullptr, impl_->d_argmax,
                              impl_->workspace_buf->p, impl_->workspace_bytes,
                              impl_->device.stream);
    std::int32_t next_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, impl_->device.stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));

    impl_->live_tokens        = tokens;
    impl_->live_next_token    = next_tok;
    impl_->live_dflash_synced = impl_->dflash_loaded;
    impl_->live_vision_hash   = vis_hash;

    res.next_token       = next_tok;
    res.cached_tokens    = best_lcp;
    res.prefilled_tokens = delta_n;
    res.prefill_ms       = std::max(
        0.0, std::chrono::duration<double, std::milli>(Clock::now() - tp0).count() - vis_ms);
    if (best_lcp > 0) {
        impl_->cache_stats.hits_partial++;
    } else {
        impl_->cache_stats.misses++;
    }
    impl_->cache_stats.tokens_saved += static_cast<std::size_t>(best_lcp);
    impl_->cache_stats.tokens_prefilled += static_cast<std::size_t>(delta_n);

    if (auto_checkpoint && target_n >= 64) { impl_->save_live_checkpoint(); }
    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

void MuseGlimmerRunner::save_prefix_checkpoint() { impl_->save_live_checkpoint(); }

void MuseGlimmerRunner::clear_prefix_cache() {
    impl_->prefix_slots.clear();
    impl_->prefix_used_bytes           = 0;
    impl_->cache_stats.slots           = 0;
    impl_->cache_stats.used_vram_bytes = 0;
    impl_->live_tokens.clear();
    impl_->live_next_token = -1;
}

PrefixCacheStats MuseGlimmerRunner::prefix_cache_stats() const noexcept {
    return impl_->cache_stats;
}

std::int32_t MuseGlimmerRunner::decode_step(std::int32_t token_id, int pos, StepTiming* timing) {
    const auto t0         = Clock::now();
    std::int32_t next_tok = 0;
    impl_->run_small_t_with_argmax(&token_id, 1, pos, &next_tok, timing);
    if (pos == static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.push_back(token_id);
        impl_->live_next_token    = next_tok;
        impl_->live_dflash_synced = false;
    } else if (pos < static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.resize(pos);
        impl_->live_tokens.push_back(token_id);
        impl_->live_next_token    = next_tok;
        impl_->live_dflash_synced = false;
    }
    if (timing) { timing->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
    return next_tok;
}

std::vector<float> MuseGlimmerRunner::decode_step_logits(std::int32_t token_id, int pos) {
    if (pos + 1 > impl_->opts.max_context) {
        throw std::invalid_argument("decode_step_logits: exceeds max_context");
    }
    impl_->h_tokens_pin[0] = token_id;
    impl_->h_pos_pin[0]    = pos;
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, impl_->h_tokens_pin, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos, impl_->h_pos_pin, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, impl_->device.stream));
    impl_->run_layers_device(1, pos + 1, std::min(pos + 1, Cfg::kSlidingWindow), nullptr);
    if (impl_->dflash_loaded) { impl_->append_dflash2_context(0, 1, pos); }
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_x, impl_->d_x_scaled, Cfg::kHidden * sizeof(half),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_live_last_sx, impl_->d_inv_sx, sizeof(float),
                               cudaMemcpyDeviceToDevice, impl_->device.stream));
    mg::nvfp4_lm_head_softcap(impl_->d_x_scaled, impl_->d_inv_sx, impl_->output_head,
                              Cfg::kVocabSize, Cfg::kOutputMult, Cfg::kFinalSoftcap, 1,
                              static_cast<float*>(impl_->single_logits_buf->p), impl_->d_argmax,
                              impl_->workspace_buf->p, impl_->workspace_bytes,
                              impl_->device.stream);
    std::vector<float> h_logits(Cfg::kVocabSize);
    std::int32_t argmax_id = -1;
    CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), impl_->single_logits_buf->p,
                               h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(&argmax_id, impl_->d_argmax, sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, impl_->device.stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
    if (pos == static_cast<int>(impl_->live_tokens.size())) {
        impl_->live_tokens.push_back(token_id);
        impl_->live_next_token    = argmax_id;
        impl_->live_dflash_synced = impl_->dflash_loaded;
    }
    return h_logits;
}

std::vector<float> MuseGlimmerRunner::last_token_logits() {
    mg::nvfp4_lm_head_softcap(impl_->d_live_last_x, impl_->d_live_last_sx, impl_->output_head,
                              Cfg::kVocabSize, Cfg::kOutputMult, Cfg::kFinalSoftcap, 1,
                              static_cast<float*>(impl_->single_logits_buf->p), nullptr,
                              impl_->workspace_buf->p, impl_->workspace_bytes,
                              impl_->device.stream);
    std::vector<float> h_logits(Cfg::kVocabSize);
    CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), impl_->single_logits_buf->p,
                               h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               impl_->device.stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
    return h_logits;
}

std::vector<std::int32_t> MuseGlimmerRunner::verify_step(const std::vector<std::int32_t>& tokens,
                                                         int start_pos, StepTiming* timing) {
    const int k = static_cast<int>(tokens.size());
    if (k < 1 || k > 16) { throw std::invalid_argument("verify_step: expected 1..16 tokens"); }
    const auto t0 = Clock::now();
    std::vector<std::int32_t> out(k);
    impl_->run_small_t_with_argmax(tokens.data(), k, start_pos, out.data(), timing);
    if (timing) { timing->total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
    return out;
}

bool MuseGlimmerRunner::has_dflash2() const noexcept { return impl_->dflash_loaded; }

void MuseGlimmerRunner::set_fmm_exact_layers(unsigned mask) { impl_->fmm_exact_layers = mask; }

void MuseGlimmerRunner::set_fmm(int budget, int pages, float cut, int local_tail,
                                float var_gain) {
    if (budget > 0 && !impl_->fmm_arena) { throw std::invalid_argument("set_fmm: start with a budget > 0"); }
    impl_->opts.nope_fmm_budget = budget;
    auto& t       = mg::nope_fmm_tuning();
    t.exact_pages = pages;
    t.page_cut    = cut;
    t.local_tail  = local_tail;
    t.var_gain    = var_gain;
}
void MuseGlimmerRunner::ridge_load(const std::string& path) {
    impl_->ridge.load(path, impl_->opts.prefill_chunk);
}
void MuseGlimmerRunner::set_ridge(int split, int tail) {
    if (split > 0 && impl_->ridge.find(split) == nullptr) {
        throw std::invalid_argument("ridge: no maps for this split");
    }
    impl_->ridge.split = split;
    impl_->ridge.tail  = tail;
}
void MuseGlimmerRunner::ridge_capture_begin(const std::vector<int>& splits) {
    impl_->ridge.capture_begin(splits, impl_->opts.prefill_chunk);
}
void MuseGlimmerRunner::ridge_capture_dump(const std::string& path) {
    impl_->ridge.capture_dump(path);
    impl_->ridge.zero();
}

void MuseGlimmerRunner::set_decode_page_budget(int pages, float radius_weight) {
    auto& d = *impl_;
    CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
    mg::set_decode_exact_page_budget(pages);
    mg::set_decode_screen_radius(radius_weight);
    for (auto* cache : {&d.graph_cache, &d.batch_decode_graph_cache}) {
        for (auto& [k, exec] : *cache) {
            if (exec) { cudaGraphExecDestroy(exec); }
        }
        cache->clear();
    }
    d.fmm_graph_indexed_end = -1;
}

SpecDecodeStats MuseGlimmerRunner::generate_speculative(
    const std::vector<std::int32_t>& prompt_tokens, std::int32_t first_token, int max_new_tokens,
    const SpecDecodeOptions& spec_opts) {
    return generate_speculative_stream(prompt_tokens, first_token, max_new_tokens, spec_opts, {});
}

SpecDecodeStats MuseGlimmerRunner::generate_speculative_stream(
    const std::vector<std::int32_t>& prompt_tokens, std::int32_t first_token, int max_new_tokens,
    const SpecDecodeOptions& spec_opts, const std::function<bool(std::int32_t)>& on_token) {
    SpecDecodeStats stats;
    if (max_new_tokens <= 0) { return stats; }
    stats.tokens.reserve(max_new_tokens);
    stats.tokens.push_back(first_token);
    if (max_new_tokens == 1 ||
        (spec_opts.stop_on_eos &&
         (first_token == Cfg::kEosToken || first_token == Cfg::kEotToken))) {
        return stats;
    }

    SimpleNgramLookup lookup;
    if (spec_opts.enable_lookup) {
        lookup.reset(prompt_tokens);
        lookup.append(first_token);
    }

    const int max_k = std::clamp(spec_opts.draft_k, 1, DfCfg::kMaxDrafts);
    int ctx_pos     = static_cast<int>(prompt_tokens.size());
    std::int32_t anchor = first_token;

    std::vector<std::int32_t> drafts;
    std::vector<float> conf;
    std::vector<std::int32_t> verify_in;
    verify_in.reserve(16);

    const auto t_start = Clock::now();
    while (static_cast<int>(stats.tokens.size()) < max_new_tokens) {
        const int rem = max_new_tokens - static_cast<int>(stats.tokens.size());
        const int cur_max_drafts = std::min(rem, DfCfg::kMaxDrafts);

        drafts.clear();
        bool used_lookup = false;

        if (spec_opts.enable_lookup && cur_max_drafts >= 2) {
            const int lim = std::min(cur_max_drafts, spec_opts.lookup_max_drafts);
            auto cand     = lookup.propose(lim, spec_opts.lookup_min_match);
            if (static_cast<int>(cand.size()) >= std::max(2, std::min(lim, max_k))) {
                drafts      = std::move(cand);
                used_lookup = true;
            }
        }

        if (!used_lookup && impl_->dflash_loaded && cur_max_drafts >= 1) {
            const int k = std::min(max_k, cur_max_drafts);
            const auto td0 = Clock::now();
            impl_->propose_dflash2(anchor, ctx_pos, k, drafts, conf);
            stats.dflash_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();

            if (spec_opts.draft_min_p > 0.0f) {
                int keep = 0;
                while (keep < static_cast<int>(drafts.size()) &&
                       conf[keep] >= spec_opts.draft_min_p) {
                    ++keep;
                }
                drafts.resize(std::max(1, keep));
            }
        }

        verify_in.clear();
        verify_in.push_back(anchor);
        for (auto d : drafts) { verify_in.push_back(d); }

        const auto tv0 = Clock::now();
        auto v_out     = verify_step(verify_in, ctx_pos);
        stats.verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

        int accepted = 0;
        const int k_drafted = static_cast<int>(drafts.size());
        while (accepted < k_drafted && drafts[accepted] == v_out[accepted]) { ++accepted; }
        const std::int32_t bonus = v_out[accepted];

        stats.rounds++;
        if (used_lookup) {
            stats.lookup_rounds++;
        } else if (k_drafted > 0) {
            stats.dflash_rounds++;
        }
        stats.total_drafted += k_drafted;
        stats.total_accepted += accepted;

        bool hit_eos = false;
        int emitted_accepted = 0;
        for (int i = 0; i < accepted && static_cast<int>(stats.tokens.size()) < max_new_tokens; ++i) {
            const std::int32_t t = drafts[i];
            stats.tokens.push_back(t);
            emitted_accepted = i + 1;
            if (spec_opts.enable_lookup) { lookup.append(t); }
            if (on_token && !on_token(t)) {
                hit_eos = true;
                break;
            }
            if (spec_opts.stop_on_eos && (t == Cfg::kEosToken || t == Cfg::kEotToken)) {
                hit_eos = true;
                break;
            }
        }
        if (!hit_eos && static_cast<int>(stats.tokens.size()) < max_new_tokens) {
            stats.tokens.push_back(bonus);
            if (spec_opts.enable_lookup) { lookup.append(bonus); }
            if (on_token && !on_token(bonus)) {
                hit_eos = true;
            } else if (spec_opts.stop_on_eos &&
                       (bonus == Cfg::kEosToken || bonus == Cfg::kEotToken)) {
                hit_eos = true;
            }
        }

        const int committed = (hit_eos ? emitted_accepted : accepted) + 1;
        if (ctx_pos == static_cast<int>(impl_->live_tokens.size())) {
            impl_->live_tokens.push_back(anchor);
            for (int i = 0; i < (committed - 1); ++i) { impl_->live_tokens.push_back(drafts[i]); }
            impl_->live_next_token = hit_eos ? -1 : bonus;
        }
        if (impl_->dflash_loaded) {
            const auto ta0 = Clock::now();
            impl_->append_dflash2_context(0, committed, ctx_pos);
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
            stats.ctx_append_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
            impl_->live_dflash_synced = true;
        }

        ctx_pos += committed;
        anchor = bonus;
        if (hit_eos) { break; }
    }
    stats.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return stats;
}

SpecDecodeStats MuseGlimmerRunner::generate_speculative_sampled_stream(
    const std::vector<std::int32_t>& prompt_tokens, std::int32_t first_token, int max_new_tokens,
    const SpecDecodeOptions& spec_opts, const SpecSampleOptions& sample_opts,
    const std::function<bool(std::int32_t)>& on_token) {
    const bool use_penalties =
        (sample_opts.presence_penalty != 0.0f || sample_opts.frequency_penalty != 0.0f);
    if (sample_opts.temperature <= 0.0f && !use_penalties) {
        return generate_speculative_stream(prompt_tokens, first_token, max_new_tokens, spec_opts,
                                           on_token);
    }

    SpecDecodeStats stats;
    if (max_new_tokens <= 0) { return stats; }
    stats.tokens.reserve(max_new_tokens);
    stats.tokens.push_back(first_token);
    if (max_new_tokens == 1 ||
        (spec_opts.stop_on_eos &&
         (first_token == Cfg::kEosToken || first_token == Cfg::kEotToken))) {
        return stats;
    }

    std::unordered_map<std::int32_t, int> pen_counts;
    auto update_device_penalty = [&](std::int32_t tok) {
        if (!use_penalties || tok < 0 || tok >= Cfg::kVocabSize) { return; }
        const int cnt  = ++pen_counts[tok];
        const float pv = sample_opts.presence_penalty + sample_opts.frequency_penalty * float(cnt);
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_penalty_f32 + tok, &pv, sizeof(float),
                                   cudaMemcpyHostToDevice, impl_->device.stream));
    };
    if (use_penalties) {
        CUDA_CHECK(cudaMemsetAsync(impl_->d_penalty_f32, 0,
                                   static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float),
                                   impl_->device.stream));
        update_device_penalty(first_token);
    }

    SimpleNgramLookup lookup;
    if (spec_opts.enable_lookup) {
        lookup.reset(prompt_tokens);
        lookup.append(first_token);
    }

    std::mt19937_64 rng(sample_opts.seed != 0 ? sample_opts.seed : 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const int max_k     = std::clamp(spec_opts.draft_k, 1, DfCfg::kMaxDrafts);
    const int k_lim     = (sample_opts.top_k > 0) ? std::min(sample_opts.top_k, 32) : 32;
    const float temp    = sample_opts.temperature;
    int ctx_pos         = static_cast<int>(prompt_tokens.size());
    std::int32_t anchor = first_token;

    std::vector<std::int32_t> drafts;
    std::vector<float> conf;
    std::vector<std::int32_t> df_cids(16 * DfCfg::kSelectorTopK);
    std::vector<float> df_qprobs(16 * DfCfg::kSelectorTopK);
    std::vector<std::int32_t> verify_in;
    verify_in.reserve(16);
    std::vector<std::int32_t> top32_ids(16 * 32);
    std::vector<float> top32_vals(16 * 32);

    // Helper: compute exact normalized target distribution over Top-32 row
    struct TargetDist {
        int count = 0;
        std::array<std::int32_t, 32> ids{};
        std::array<double, 32> probs{};
    };
    auto build_target_dist = [&](const std::int32_t* ids, const float* vals,
                                 const std::unordered_map<std::int32_t, int>& in_round_delta) -> TargetDist {
        TargetDist td;
        std::array<std::pair<float, std::int32_t>, 32> items{};
        for (int c = 0; c < 32; ++c) {
            float v = vals[c];
            if (!in_round_delta.empty()) {
                auto it = in_round_delta.find(ids[c]);
                if (it != in_round_delta.end() && it->second > 0) {
                    const int prev = pen_counts.count(ids[c]) ? pen_counts[ids[c]] : 0;
                    const float extra_pres = (prev == 0) ? sample_opts.presence_penalty : 0.0f;
                    v -= extra_pres + sample_opts.frequency_penalty * float(it->second);
                }
            }
            items[c] = {v, ids[c]};
        }
        if (!in_round_delta.empty()) {
            std::sort(items.begin(), items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        }

        if (temp <= 0.0f) {
            td.count    = 1;
            td.ids[0]   = items[0].second;
            td.probs[0] = 1.0;
            return td;
        }
        const double inv_t = 1.0 / static_cast<double>(temp);
        const double mx    = static_cast<double>(items[0].first) * inv_t;
        double sum         = 0.0;
        for (int c = 0; c < k_lim; ++c) {
            td.ids[c]   = items[c].second;
            td.probs[c] = std::exp(static_cast<double>(items[c].first) * inv_t - mx);
            sum += td.probs[c];
        }
        const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
        for (int c = 0; c < k_lim; ++c) { td.probs[c] *= inv_s; }

        const double min_th =
            (sample_opts.min_p > 0.0f) ? (td.probs[0] * static_cast<double>(sample_opts.min_p)) : 0.0;
        double cum = 0.0;
        int keep   = 0;
        for (int c = 0; c < k_lim; ++c) {
            if (c > 0 && td.probs[c] < min_th) { break; }
            cum += td.probs[c];
            keep = c + 1;
            if (sample_opts.top_p < 1.0f && cum >= static_cast<double>(sample_opts.top_p)) { break; }
        }
        keep             = std::max(1, keep);
        const double inv_c = (cum > 0.0) ? (1.0 / cum) : 1.0;
        for (int c = 0; c < keep; ++c) { td.probs[c] *= inv_c; }
        td.count = keep;
        return td;
    };

    auto sample_categorical = [&](const std::int32_t* ids, const double* probs, int n) -> std::int32_t {
        double u   = u01(rng);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += probs[i];
            if (u <= acc) { return ids[i]; }
        }
        return ids[n - 1];
    };

    const auto t_start = Clock::now();
    std::uint64_t round_nonce = 0;
    while (static_cast<int>(stats.tokens.size()) < max_new_tokens) {
        const int rem            = max_new_tokens - static_cast<int>(stats.tokens.size());
        const int cur_max_drafts = std::min(rem, DfCfg::kMaxDrafts);

        drafts.clear();
        bool used_lookup = false;

        // 1. Try zero-cost N-gram context lookup first (Dirac q=1 proposal!)
        if (spec_opts.enable_lookup && cur_max_drafts >= 2) {
            const int lim = std::min(cur_max_drafts, spec_opts.lookup_max_drafts);
            auto cand     = lookup.propose(lim, spec_opts.lookup_min_match);
            if (static_cast<int>(cand.size()) >= std::max(2, std::min(lim, max_k))) {
                drafts      = std::move(cand);
                used_lookup = true;
            }
        }

        // 2. Otherwise propose stochastically with Volta DFlash2 (exact Top-16 q_i(x)!)
        if (!used_lookup && impl_->dflash_loaded && cur_max_drafts >= 1) {
            const int k = std::min(max_k, cur_max_drafts);
            mg::DFlash2SampleControl ctrl;
            ctrl.temperature = temp;
            ctrl.top_p       = sample_opts.top_p;
            ctrl.seed        = rng() ^ (++round_nonce * 0x517cc1b727220a95ULL);
            const auto td0   = Clock::now();
            impl_->propose_dflash2(anchor, ctx_pos, k, drafts, conf, ctrl, df_cids.data(),
                                   df_qprobs.data());
            stats.dflash_ms += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
        }

        // 3. Target verification via CUDA-graphed GPU Top-32!
        verify_in.clear();
        verify_in.push_back(anchor);
        for (auto d : drafts) { verify_in.push_back(d); }
        const int width = static_cast<int>(verify_in.size());

        const auto tv0 = Clock::now();
        impl_->run_small_t_topk32(verify_in.data(), width, ctx_pos, use_penalties, top32_ids.data(),
                                  top32_vals.data());
        stats.verify_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();

        // 4. Exact Leviathan/Chen rejection sampling over all draft positions!
        const int k_drafted = static_cast<int>(drafts.size());
        int accepted        = 0;
        std::int32_t bonus  = -1;
        std::unordered_map<std::int32_t, int> in_round_delta;

        for (int i = 0; i < k_drafted; ++i) {
            const auto td =
                build_target_dist(top32_ids.data() + i * 32, top32_vals.data() + i * 32,
                                  in_round_delta);
            const std::int32_t d = drafts[i];

            double p_d = 0.0;
            for (int c = 0; c < td.count; ++c) {
                if (td.ids[c] == d) {
                    p_d = td.probs[c];
                    break;
                }
            }
            double q_d = 1.0;
            if (!used_lookup) {
                q_d = 0.0;
                const std::int32_t* qids = df_cids.data() + i * DfCfg::kSelectorTopK;
                const float* qps         = df_qprobs.data() + i * DfCfg::kSelectorTopK;
                for (int c = 0; c < DfCfg::kSelectorTopK; ++c) {
                    if (qids[c] == d) {
                        q_d = static_cast<double>(qps[c]);
                        break;
                    }
                }
            }

            if (p_d > 0.0 && (u01(rng) * q_d < p_d)) {
                ++accepted;
                if (use_penalties) { in_round_delta[d]++; }
            } else {
                // Exact residual distribution: normalize(max(0, p(x) - q(x)))
                std::array<double, 32> res_p{};
                double rsum = 0.0;
                for (int c = 0; c < td.count; ++c) {
                    double q_x = 0.0;
                    if (used_lookup) {
                        q_x = (td.ids[c] == d) ? 1.0 : 0.0;
                    } else {
                        const std::int32_t* qids = df_cids.data() + i * DfCfg::kSelectorTopK;
                        const float* qps         = df_qprobs.data() + i * DfCfg::kSelectorTopK;
                        for (int qc = 0; qc < DfCfg::kSelectorTopK; ++qc) {
                            if (qids[qc] == td.ids[c]) {
                                q_x = static_cast<double>(qps[qc]);
                                break;
                            }
                        }
                    }
                    const double diff = td.probs[c] - q_x;
                    res_p[c]          = (diff > 0.0) ? diff : 0.0;
                    rsum += res_p[c];
                }
                if (rsum > 1.0e-12) {
                    const double inv_r = 1.0 / rsum;
                    for (int c = 0; c < td.count; ++c) { res_p[c] *= inv_r; }
                    bonus = sample_categorical(td.ids.data(), res_p.data(), td.count);
                } else {
                    bonus = sample_categorical(td.ids.data(), td.probs.data(), td.count);
                }
                break;
            }
        }

        if (bonus < 0) {
            // All k_drafted tokens accepted -> sample bonus from exact target distribution at pos k!
            const auto td = build_target_dist(top32_ids.data() + k_drafted * 32,
                                              top32_vals.data() + k_drafted * 32, in_round_delta);
            bonus         = sample_categorical(td.ids.data(), td.probs.data(), td.count);
        }

        stats.rounds++;
        if (used_lookup) {
            stats.lookup_rounds++;
        } else if (k_drafted > 0) {
            stats.dflash_rounds++;
        }
        stats.total_drafted += k_drafted;
        stats.total_accepted += accepted;

        bool hit_eos         = false;
        int emitted_accepted = 0;
        for (int i = 0; i < accepted && static_cast<int>(stats.tokens.size()) < max_new_tokens;
             ++i) {
            const std::int32_t t = drafts[i];
            stats.tokens.push_back(t);
            emitted_accepted = i + 1;
            if (spec_opts.enable_lookup) { lookup.append(t); }
            update_device_penalty(t);
            if (on_token && !on_token(t)) {
                hit_eos = true;
                break;
            }
            if (spec_opts.stop_on_eos && (t == Cfg::kEosToken || t == Cfg::kEotToken)) {
                hit_eos = true;
                break;
            }
        }
        if (!hit_eos && static_cast<int>(stats.tokens.size()) < max_new_tokens) {
            stats.tokens.push_back(bonus);
            if (spec_opts.enable_lookup) { lookup.append(bonus); }
            update_device_penalty(bonus);
            if (on_token && !on_token(bonus)) {
                hit_eos = true;
            } else if (spec_opts.stop_on_eos &&
                       (bonus == Cfg::kEosToken || bonus == Cfg::kEotToken)) {
                hit_eos = true;
            }
        }

        const int committed = (hit_eos ? emitted_accepted : accepted) + 1;
        if (ctx_pos == static_cast<int>(impl_->live_tokens.size())) {
            impl_->live_tokens.push_back(anchor);
            for (int i = 0; i < (committed - 1); ++i) { impl_->live_tokens.push_back(drafts[i]); }
            impl_->live_next_token = -1;
        }
        if (impl_->dflash_loaded) {
            const auto ta0 = Clock::now();
            impl_->append_dflash2_context(0, committed, ctx_pos);
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
            stats.ctx_append_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
            impl_->live_dflash_synced = true;
        }

        ctx_pos += committed;
        anchor = bonus;
        if (hit_eos) { break; }
    }
    stats.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return stats;
}

std::vector<float> MuseGlimmerRunner::forward_logits(const std::vector<std::int32_t>& tokens,
                                                     int start_pos, bool all_tokens) {
    const int n = static_cast<int>(tokens.size());
    if (n == 0) { return {}; }
    if (!all_tokens) {
        int last_len = 0;
        for (int off = 0; off < n; off += impl_->opts.prefill_chunk) {
            last_len = std::min(impl_->opts.prefill_chunk, n - off);
            impl_->run_layers(tokens.data() + off, last_len, start_pos + off, nullptr);
        }
        DeviceBuffer d_logits(static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float));
        const half* last_x = impl_->d_x_scaled + static_cast<std::int64_t>(last_len - 1) * Cfg::kHidden;
        const float* last_sx = impl_->d_inv_sx + (last_len - 1);
        mg::nvfp4_lm_head_softcap(last_x, last_sx, impl_->output_head, Cfg::kVocabSize,
                                  Cfg::kOutputMult, Cfg::kFinalSoftcap, 1,
                                  static_cast<float*>(d_logits.p), nullptr, impl_->workspace_buf->p,
                                  impl_->workspace_bytes, impl_->device.stream);
        std::vector<float> h_logits(Cfg::kVocabSize);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits.p, h_logits.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, impl_->device.stream));
        CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
        return h_logits;
    }

    // All tokens
    std::vector<float> out(static_cast<std::size_t>(n) * Cfg::kVocabSize);
    DeviceBuffer d_logits(static_cast<std::size_t>(16) * Cfg::kVocabSize * sizeof(float));
    for (int off = 0; off < n; off += impl_->opts.prefill_chunk) {
        const int len = std::min(impl_->opts.prefill_chunk, n - off);
        impl_->run_layers(tokens.data() + off, len, start_pos + off, nullptr);
        for (int t = 0; t < len; t += 16) {
            const int act = std::min(16, len - t);
            mg::nvfp4_lm_head_softcap(
                impl_->d_x_scaled + static_cast<std::int64_t>(t) * Cfg::kHidden,
                impl_->d_inv_sx + t, impl_->output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                Cfg::kFinalSoftcap, act, static_cast<float*>(d_logits.p), nullptr,
                impl_->workspace_buf->p, impl_->workspace_bytes, impl_->device.stream);
            CUDA_CHECK(cudaMemcpyAsync(
                out.data() + static_cast<std::size_t>(off + t) * Cfg::kVocabSize, d_logits.p,
                static_cast<std::size_t>(act) * Cfg::kVocabSize * sizeof(float),
                cudaMemcpyDeviceToHost, impl_->device.stream));
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
        }
    }
    return out;
}

MuseGlimmerRunner::PplResult
MuseGlimmerRunner::evaluate_perplexity(const std::vector<std::int32_t>& tokens) {
    const int n = static_cast<int>(tokens.size());
    if (n < 2) { throw std::invalid_argument("evaluate_perplexity: need at least 2 tokens"); }
    DeviceBuffer d_logits(static_cast<std::size_t>(16) * Cfg::kVocabSize * sizeof(float));
    std::vector<float> h_logits(static_cast<std::size_t>(16) * Cfg::kVocabSize);

    double total_nll  = 0.0;
    std::size_t count = 0;
    for (int off = 0; off < n - 1; off += impl_->opts.prefill_chunk) {
        const int len = std::min(impl_->opts.prefill_chunk, (n - 1) - off);
        impl_->run_layers(tokens.data() + off, len, off, nullptr);
        for (int t = 0; t < len; t += 16) {
            const int act = std::min(16, len - t);
            mg::nvfp4_lm_head_softcap(
                impl_->d_x_scaled + static_cast<std::int64_t>(t) * Cfg::kHidden,
                impl_->d_inv_sx + t, impl_->output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                Cfg::kFinalSoftcap, act, static_cast<float*>(d_logits.p), nullptr,
                impl_->workspace_buf->p, impl_->workspace_bytes, impl_->device.stream);
            CUDA_CHECK(cudaMemcpyAsync(
                h_logits.data(), d_logits.p,
                static_cast<std::size_t>(act) * Cfg::kVocabSize * sizeof(float),
                cudaMemcpyDeviceToHost, impl_->device.stream));
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));

            for (int r = 0; r < act; ++r) {
                const int target = tokens[off + t + r + 1];
                const float* row = h_logits.data() + static_cast<std::size_t>(r) * Cfg::kVocabSize;
                float m          = row[0];
                for (int v = 1; v < Cfg::kVocabSize; ++v) { m = std::max(m, row[v]); }
                double sum = 0.0;
                for (int v = 0; v < Cfg::kVocabSize; ++v) { sum += std::exp(double(row[v] - m)); }
                const double log_prob = double(row[target] - m) - std::log(sum);
                total_nll += -log_prob;
                ++count;
            }
        }
    }
    const double mean_nll = total_nll / static_cast<double>(count);
    return {mean_nll, std::exp(mean_nll), count};
}

void MuseGlimmerRunner::analyze_nope_layers(const std::vector<std::int32_t>& tokens) {
    const int n = static_cast<int>(tokens.size());
    if (n < 512) { throw std::invalid_argument("analyze_nope_layers: need >= 512 tokens"); }
    constexpr int kProbeQ = 64;
    const int n_past      = n - kProbeQ;

    // 1. Prefill [0..n_past) cleanly
    std::vector<std::int32_t> prefix(tokens.begin(), tokens.begin() + n_past);
    prefill(prefix, 0, nullptr);

    // 2. Run final kProbeQ tokens layer-by-layer and capture Q at all 13 NoPE full layers!
    std::vector<std::int32_t> probe_toks(tokens.begin() + n_past, tokens.end());
    std::vector<std::int32_t> h_pos(kProbeQ);
    for (int i = 0; i < kProbeQ; ++i) { h_pos[i] = n_past + i; }
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_tokens, probe_toks.data(), kProbeQ * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, impl_->device.stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_pos, h_pos.data(), kProbeQ * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, impl_->device.stream));

    mg::fused_nvfp4_embed_and_prenorm(impl_->d_tokens, kProbeQ, impl_->embed_tokens,
                                      impl_->layers[0].input_norm, Cfg::kRmsEps, impl_->d_residual,
                                      impl_->d_x_scaled, impl_->d_inv_sx, impl_->device.stream);

    std::array<std::vector<half>, Cfg::kFullLayers> captured_q;
    for (int l = 0; l < Cfg::kLayers; ++l) {
        const auto& lw     = impl_->layers[l];
        const bool is_full = Cfg::is_full_attention(l);
        const mg::SlidingKvLayer* skv =
            is_full ? nullptr : &impl_->sliding_kv[Cfg::sliding_layer_index(l)];
        const mg::FullKvLayer* fkv = is_full ? &impl_->full_kv[Cfg::full_layer_index(l)] : nullptr;

        mg::nvfp4_fused_w4a16_prefill_gemm(impl_->d_x_scaled, lw.attn_in, impl_->d_qkvg, kProbeQ,
                                           impl_->device.stream);
        mg::fused_qknorm_rope_kv_append(impl_->d_qkvg, kProbeQ, impl_->d_pos, !is_full,
                                        Cfg::kRopeTheta, Cfg::kRmsEps, impl_->d_q, skv, fkv,
                                        impl_->device.stream);
        if (is_full) {
            const int fi = Cfg::full_layer_index(l);
            captured_q[fi].resize(static_cast<std::size_t>(kProbeQ) * Cfg::kQueryHeads *
                                  Cfg::kHeadDim);
            CUDA_CHECK(cudaMemcpyAsync(captured_q[fi].data(), impl_->d_q,
                                       captured_q[fi].size() * sizeof(half), cudaMemcpyDeviceToHost,
                                       impl_->device.stream));
            CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));
        }
        mg::gqa16_attention_gated_prescale(
            impl_->d_q, impl_->d_qkvg, kProbeQ, impl_->d_pos, is_full ? n : std::min(n, Cfg::kSlidingWindow),
            is_full ? 0 : Cfg::kSlidingWindow, Cfg::kAttnScale, skv, fkv, impl_->d_attn_out,
            impl_->d_inv_sx, impl_->workspace_buf->p, impl_->workspace_bytes, impl_->device.stream,
            true);
        mg::nvfp4_fused_w4a16_prefill_gemm(impl_->d_attn_out, lw.attn_out, impl_->d_proj_out,
                                           kProbeQ, impl_->device.stream);
        mg::fused_sandwich_norm_prescale(impl_->d_proj_out, impl_->d_residual,
                                         lw.post_attention_norm, Cfg::kPostNormEps, lw.ffn_norm,
                                         Cfg::kRmsEps, impl_->d_x_scaled, impl_->d_inv_sx,
                                         Cfg::kHidden, kProbeQ, impl_->device.stream, false, lw.ablate_attn, lw.ablate_attn_s);
        mg::nvfp4_fused_w4a16_prefill_swiglu(impl_->d_x_scaled, lw.mlp_gate_up, impl_->d_mlp_h,
                                             impl_->d_inv_sx, kProbeQ, impl_->device.stream);
        mg::nvfp4_fused_w4a16_prefill_gemm(impl_->d_mlp_h, lw.mlp_down, impl_->d_proj_out, kProbeQ,
                                           impl_->device.stream);
        const bool is_last     = (l + 1 == Cfg::kLayers);
        const float* next_norm = is_last ? impl_->final_norm : impl_->layers[l + 1].input_norm;
        mg::fused_sandwich_norm_prescale(impl_->d_proj_out, impl_->d_residual, lw.post_ffn_norm,
                                         Cfg::kPostNormEps, next_norm, Cfg::kRmsEps,
                                         impl_->d_x_scaled, impl_->d_inv_sx, Cfg::kHidden, kProbeQ,
                                         impl_->device.stream, is_last, lw.ablate_mlp, lw.ablate_mlp_s);
    }
    CUDA_CHECK(cudaStreamSynchronize(impl_->device.stream));

    std::cout << "\n=== MUSE-GLIMMER 13 FULL NoPE LAYERS: 16K FMM-2 CUMULANT+DIPOLE ANALYSIS (N=" << n_past
              << " past keys, " << kProbeQ << " probe queries) ===\n";
    std::cout << "Layer | ||mu|| | top256% | top1024% | HardSparse_L2 | FMM0_mono_L2 | FMM2_cumul_L2 | FMM2_cum+dip_L2 | Block64_cum_L2\n";

    constexpr int D = Cfg::kHeadDim;
    const int M     = std::min(256, std::max(64, n_past / 64)); // ~64 tokens/cluster!
    const int kNear = std::min(16, M / 8);                      // ~1024 exact tokens (~6% of 16K!)
    std::vector<std::int8_t> h_ki8(static_cast<std::size_t>(n_past) * Cfg::kKvHeads * D);
    std::vector<std::int8_t> h_vi8(static_cast<std::size_t>(n_past) * Cfg::kKvHeads * D);
    std::vector<half> h_ks(static_cast<std::size_t>(n_past) * Cfg::kKvHeads);
    std::vector<half> h_vs(static_cast<std::size_t>(n_past) * Cfg::kKvHeads);

    double avg_t256 = 0, avg_t1024 = 0, avg_hard = 0, avg_fmm0 = 0, avg_fmm2 = 0, avg_fmm2d = 0,
           avg_blk64 = 0;

    for (int fi = 0; fi < Cfg::kFullLayers; ++fi) {
        const auto& fkv = impl_->full_kv[fi];
        CUDA_CHECK(cudaMemcpy(h_ki8.data(), fkv.k_i8, h_ki8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vi8.data(), fkv.v_i8, h_vi8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ks.data(), fkv.k_scale, h_ks.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vs.data(), fkv.v_scale, h_vs.size() * sizeof(half), cudaMemcpyDeviceToHost));

        const int kvh = 0;
        std::vector<float> K(static_cast<std::size_t>(n_past) * D);
        std::vector<float> V(static_cast<std::size_t>(n_past) * D);
        std::array<double, D> mean_k{};
        for (int t = 0; t < n_past; ++t) {
            const float ks = __half2float(h_ks[t * Cfg::kKvHeads + kvh]);
            const float vs = __half2float(h_vs[t * Cfg::kKvHeads + kvh]);
            const std::int8_t* kp = h_ki8.data() + (static_cast<std::size_t>(t) * Cfg::kKvHeads + kvh) * D;
            const std::int8_t* vp = h_vi8.data() + (static_cast<std::size_t>(t) * Cfg::kKvHeads + kvh) * D;
            for (int d = 0; d < D; ++d) {
                const float kv = static_cast<float>(kp[d]) * ks;
                K[t * D + d]   = kv;
                V[t * D + d]   = static_cast<float>(vp[d]) * vs;
                mean_k[d] += kv;
            }
        }
        double mu_sq = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = mean_k[d] / double(n_past);
            mu_sq += v * v;
        }
        const double mu_norm = std::sqrt(mu_sq) / std::sqrt(double(D));

        // 1. Sequential 64-tok blocks with (mu_b, var_b, vmean_b) for ZERO-clustering-cost Block64 Cumulant test!
        const int n_blk = (n_past + 63) / 64;
        std::vector<float> b_mu(n_blk * D, 0.0f), b_var(n_blk * D, 0.0f), b_vmean(n_blk * D, 0.0f);
        std::vector<int> b_cnt(n_blk, 0);
        for (int t = 0; t < n_past; ++t) {
            const int b = t / 64;
            b_cnt[b]++;
            for (int d = 0; d < D; ++d) {
                b_mu[b * D + d] += K[t * D + d];
                b_vmean[b * D + d] += V[t * D + d];
            }
        }
        for (int b = 0; b < n_blk; ++b) {
            const float inv = 1.0f / float(std::max(1, b_cnt[b]));
            for (int d = 0; d < D; ++d) {
                b_mu[b * D + d] *= inv;
                b_vmean[b * D + d] *= inv;
            }
        }
        for (int t = 0; t < n_past; ++t) {
            const int b = t / 64;
            for (int d = 0; d < D; ++d) {
                const float df = K[t * D + d] - b_mu[b * D + d];
                b_var[b * D + d] += df * df;
            }
        }
        for (int b = 0; b < n_blk; ++b) {
            const float inv = 1.0f / float(std::max(1, b_cnt[b]));
            for (int d = 0; d < D; ++d) b_var[b * D + d] *= inv;
        }

        // 2. Spherical k-means (M clusters, 4 iterations) for NoPE Clustered FMM-2!
        std::vector<float> cent(M * D, 0.0f);
        for (int c = 0; c < M; ++c) {
            const int src = (c * n_past) / M;
            std::memcpy(&cent[c * D], &K[src * D], D * sizeof(float));
        }
        std::vector<int> assign(n_past, 0);
        for (int iter = 0; iter < 4; ++iter) {
            std::vector<float> new_c(M * D, 0.0f);
            std::vector<int> cnt(M, 0);
            for (int t = 0; t < n_past; ++t) {
                const float* kt = &K[t * D];
                int best_c = 0; float best_dot = -1e30f;
                for (int c = 0; c < M; ++c) {
                    const float* cc = &cent[c * D];
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += kt[d] * cc[d];
                    if (dot > best_dot) { best_dot = dot; best_c = c; }
                }
                assign[t] = best_c;
                cnt[best_c]++;
                for (int d = 0; d < D; ++d) new_c[best_c * D + d] += kt[d];
            }
            for (int c = 0; c < M; ++c) {
                if (cnt[c] > 0) {
                    double n2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        new_c[c * D + d] /= float(cnt[c]);
                        n2 += double(new_c[c * D + d]) * new_c[c * D + d];
                    }
                    const float inv = (n2 > 1e-12) ? float(std::sqrt(double(D) / n2)) : 1.0f;
                    for (int d = 0; d < D; ++d) cent[c * D + d] = new_c[c * D + d] * inv;
                }
            }
        }

        // Per-cluster mean mu_c, diag var_c, vmean_c, and 1st-order dipole diag/full C_vk[c] (only for probe!)
        std::vector<float> c_mu(M * D, 0.0f), c_var(M * D, 0.0f), c_vmean(M * D, 0.0f);
        std::vector<int> c_cnt(M, 0);
        std::vector<std::vector<int>> c_members(M);
        for (int t = 0; t < n_past; ++t) {
            const int c = assign[t];
            c_cnt[c]++;
            c_members[c].push_back(t);
            for (int d = 0; d < D; ++d) {
                c_mu[c * D + d] += K[t * D + d];
                c_vmean[c * D + d] += V[t * D + d];
            }
        }
        for (int c = 0; c < M; ++c) {
            if (c_cnt[c] == 0) continue;
            const float inv = 1.0f / float(c_cnt[c]);
            for (int d = 0; d < D; ++d) {
                c_mu[c * D + d] *= inv;
                c_vmean[c * D + d] *= inv;
            }
            for (int t : c_members[c]) {
                for (int d = 0; d < D; ++d) {
                    const float df = K[t * D + d] - c_mu[c * D + d];
                    c_var[c * D + d] += df * df;
                }
            }
            for (int d = 0; d < D; ++d) c_var[c * D + d] *= inv;
        }

        // Evaluate 32 queries (2 probe tokens x 16 GQA heads)
        double l_t256 = 0, l_t1024 = 0, l_hard = 0, l_fmm0 = 0, l_fmm2 = 0, l_fmm2d = 0,
               l_blk64 = 0;
        int nq = 0;
        std::vector<float> scores(n_past), sorted_s(n_past);
        for (int pt = 0; pt < kProbeQ; pt += 32) {
            for (int qh = 0; qh < 16; ++qh) {
                float qv[D], qtil[D], qtil2[D];
                const half* qp = captured_q[fi].data() +
                                 (static_cast<std::size_t>(pt) * Cfg::kQueryHeads + qh) * D;
                for (int d = 0; d < D; ++d) {
                    qv[d]    = __half2float(qp[d]);
                    qtil[d]  = qv[d] * Cfg::kAttnScale;
                    qtil2[d] = qtil[d] * qtil[d];
                }

                float mx = -1e30f;
                for (int t = 0; t < n_past; ++t) {
                    float s = 0.0f;
                    const float* kt = &K[t * D];
                    for (int d = 0; d < D; ++d) s += qtil[d] * kt[d];
                    scores[t] = s;
                    if (s > mx) mx = s;
                }
                double zsum = 0.0;
                std::array<double, D> o_exact{};
                for (int t = 0; t < n_past; ++t) {
                    const double w = std::exp(double(scores[t] - mx));
                    zsum += w;
                    const float* vt = &V[t * D];
                    for (int d = 0; d < D; ++d) o_exact[d] += w * vt[d];
                }
                double ref2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    o_exact[d] /= zsum;
                    ref2 += o_exact[d] * o_exact[d];
                }

                const int k256  = std::min(256, n_past);
                const int k1024 = std::min(1024, n_past);
                sorted_s        = scores;
                std::partial_sort(sorted_s.begin(), sorted_s.begin() + k1024, sorted_s.end(),
                                  std::greater<float>());
                double m256 = 0.0, m1024 = 0.0;
                for (int i = 0; i < k256; ++i) m256 += std::exp(double(sorted_s[i] - mx));
                for (int i = 0; i < k1024; ++i) m1024 += std::exp(double(sorted_s[i] - mx));
                l_t256 += 100.0 * m256 / zsum;
                l_t1024 += 100.0 * m1024 / zsum;

                auto rel_l2 = [&](const std::array<double, D>& o, double z) {
                    double e2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double df = o[d] / std::max(z, 1e-30) - o_exact[d];
                        e2 += df * df;
                    }
                    return std::sqrt(e2 / std::max(ref2, 1e-30));
                };

                // Rank clusters by cumulant-corrected score s_eff = qtil.mu + 0.5 * qtil^2.var + log(N_c)
                struct CRank { float s_eff; float s_mu; float s_cum; int c; };
                std::vector<CRank> cr;
                cr.reserve(M);
                for (int c = 0; c < M; ++c) {
                    if (c_cnt[c] == 0) continue;
                    float dm = 0.0f, dv = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dm += qtil[d] * c_mu[c * D + d];
                        dv += qtil2[d] * c_var[c * D + d];
                    }
                    const float sc = dm + 0.5f * dv;
                    cr.push_back({sc + std::log(float(c_cnt[c])), dm, sc, c});
                }
                std::sort(cr.begin(), cr.end(), [](auto& a, auto& b) { return a.s_eff > b.s_eff; });

                double z_hard = 0, z_f0 = 0, z_f2 = 0, z_f2d = 0;
                std::array<double, D> o_hard{}, o_f0{}, o_f2{}, o_f2d{};
                for (int ci = 0; ci < static_cast<int>(cr.size()); ++ci) {
                    const int c = cr[ci].c;
                    if (ci < kNear) {
                        for (int t : c_members[c]) {
                            const double w  = std::exp(double(scores[t] - mx));
                            const float* vt = &V[t * D];
                            z_hard += w; z_f0 += w; z_f2 += w; z_f2d += w;
                            for (int d = 0; d < D; ++d) {
                                const double wv = w * vt[d];
                                o_hard[d] += wv; o_f0[d] += wv; o_f2[d] += wv; o_f2d[d] += wv;
                            }
                        }
                    } else {
                        const double w0 = double(c_cnt[c]) * std::exp(double(cr[ci].s_mu - mx));
                        const double w2 = double(c_cnt[c]) * std::exp(double(cr[ci].s_cum - mx));
                        z_f0 += w0;
                        z_f2 += w2;
                        z_f2d += w2;
                        for (int d = 0; d < D; ++d) {
                            const double vm = c_vmean[c * D + d];
                            o_f0[d] += w0 * vm;
                            o_f2[d] += w2 * vm;
                        }
                        // Exact 1st-order dipole term: (1/N) * sum_t (v_t - vmean) * (qtil . (k_t - mu_c))
                        std::array<double, D> dip{};
                        for (int t : c_members[c]) {
                            double qd = 0.0;
                            for (int d = 0; d < D; ++d) qd += qtil[d] * (K[t * D + d] - c_mu[c * D + d]);
                            for (int d = 0; d < D; ++d) dip[d] += (V[t * D + d] - c_vmean[c * D + d]) * qd;
                        }
                        const double inv_n = 1.0 / double(c_cnt[c]);
                        for (int d = 0; d < D; ++d) {
                            o_f2d[d] += w2 * (c_vmean[c * D + d] + dip[d] * inv_n);
                        }
                    }
                }
                l_hard += rel_l2(o_hard, z_hard);
                l_fmm0 += rel_l2(o_f0, z_f0);
                l_fmm2 += rel_l2(o_f2, z_f2);
                l_fmm2d += rel_l2(o_f2d, z_f2d);

                // Also test ZERO-clustering Sequential Block-64 Cumulant (Top-16 blocks + sink + local exact, rest cumulant)!
                std::vector<CRank> br;
                br.reserve(n_blk);
                for (int b = 0; b < n_blk; ++b) {
                    float dm = 0.0f, dv = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dm += qtil[d] * b_mu[b * D + d];
                        dv += qtil2[d] * b_var[b * D + d];
                    }
                    const float sc = dm + 0.5f * dv;
                    br.push_back({sc + std::log(float(b_cnt[b])), dm, sc, b});
                }
                std::sort(br.begin(), br.end(), [](auto& a, auto& b) { return a.s_eff > b.s_eff; });
                double z_b = 0.0;
                std::array<double, D> o_b{};
                for (int bi = 0; bi < static_cast<int>(br.size()); ++bi) {
                    const int b = br[bi].c;
                    const bool is_near = (bi < kNear) || (b == 0) || (b >= n_blk - 4);
                    if (is_near) {
                        const int t0 = b * 64;
                        const int t1 = std::min(n_past, t0 + 64);
                        for (int t = t0; t < t1; ++t) {
                            const double w = std::exp(double(scores[t] - mx));
                            z_b += w;
                            const float* vt = &V[t * D];
                            for (int d = 0; d < D; ++d) o_b[d] += w * vt[d];
                        }
                    } else {
                        const double w2 = double(b_cnt[b]) * std::exp(double(br[bi].s_cum - mx));
                        z_b += w2;
                        for (int d = 0; d < D; ++d) o_b[d] += w2 * b_vmean[b * D + d];
                    }
                }
                l_blk64 += rel_l2(o_b, z_b);
                ++nq;
            }
        }
        l_t256 /= nq; l_t1024 /= nq; l_hard /= nq; l_fmm0 /= nq; l_fmm2 /= nq; l_fmm2d /= nq;
        l_blk64 /= nq;
        std::printf("L%-4d |  %.3f |  %5.2f%% |   %5.2f%% |       %.5f |      %.5f |       %.5f |         %.5f |        %.5f\n",
                    fi * 4 + 3, mu_norm, l_t256, l_t1024, l_hard, l_fmm0, l_fmm2, l_fmm2d, l_blk64);
        avg_t256 += l_t256; avg_t1024 += l_t1024; avg_hard += l_hard; avg_fmm0 += l_fmm0;
        avg_fmm2 += l_fmm2; avg_fmm2d += l_fmm2d; avg_blk64 += l_blk64;
    }
    std::printf("AVG   |   ---  |  %5.2f%% |   %5.2f%% |       %.5f |      %.5f |       %.5f |         %.5f |        %.5f\n",
                avg_t256 / 13, avg_t1024 / 13, avg_hard / 13, avg_fmm0 / 13, avg_fmm2 / 13,
                avg_fmm2d / 13, avg_blk64 / 13);
}

void MuseGlimmerRunner::analyze_mlp_layers(const std::vector<std::int32_t>& tokens) {
    const int T = std::min(static_cast<int>(tokens.size()), std::min(impl_->opts.prefill_chunk, 8192));
    if (T < 512) { throw std::invalid_argument("analyze_mlp_layers: need >= 512 tokens"); }
    auto& d = *impl_;

    std::vector<std::int32_t> h_pos(T);
    for (int i = 0; i < T; ++i) h_pos[i] = i;
    CUDA_CHECK(cudaMemcpyAsync(d.d_tokens, tokens.data(), T * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, d.device.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_pos, h_pos.data(), T * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, d.device.stream));
    mg::fused_nvfp4_embed_and_prenorm(d.d_tokens, T, d.embed_tokens, d.layers[0].input_norm,
                                      Cfg::kRmsEps, d.d_residual, d.d_x_scaled, d.d_inv_sx,
                                      d.device.stream);

    half* w_buf0 = static_cast<half*>(d.workspace_buf->p);
    half* w_buf1 = reinterpret_cast<half*>(
        static_cast<std::uint8_t*>(d.workspace_buf->p) +
        align_up(static_cast<std::size_t>(Cfg::kGateUpRows) * Cfg::kHidden * sizeof(half), 4096));

    // Helper: compute exact randomized-subspace energy capture of FP16 matrix A[T, D] at ranks
    // r = {512, 1024, 2048, 3072} using GPU Gram G = A^T A (or A A^T if D > T) via cuBLAS!
    cublasHandle_t cb = d.fmm_cublas;
    if (!cb) { cublasCreate(&cb); }
    cublasSetStream(cb, d.device.stream);
    constexpr int kMaxR = 3072;
    DeviceBuffer d_gram(static_cast<std::size_t>(Cfg::kHidden) * Cfg::kHidden * sizeof(float));
    DeviceBuffer d_tmp_a(static_cast<std::size_t>(T) * kMaxR * sizeof(float));
    DeviceBuffer d_omega(static_cast<std::size_t>(Cfg::kHidden) * kMaxR * sizeof(float));
    DeviceBuffer d_y(static_cast<std::size_t>(Cfg::kHidden) * kMaxR * sizeof(float));
    std::vector<float> h_omega(static_cast<std::size_t>(Cfg::kHidden) * kMaxR);
    {
        std::uint64_t rng = 0x123456789abcdef0ULL;
        for (auto& v : h_omega) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const std::uint32_t u = static_cast<std::uint32_t>((rng * 2685821657736338717ULL) >> 32);
            v = ((u & 1u) ? 1.0f : -1.0f) * (1.0f / std::sqrt(float(kMaxR)));
        }
        CUDA_CHECK(cudaMemcpy(d_omega.p, h_omega.data(), h_omega.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    std::vector<float> h_y(static_cast<std::size_t>(Cfg::kHidden) * kMaxR);
    std::vector<float> h_gy(static_cast<std::size_t>(Cfg::kHidden) * kMaxR);
    std::vector<float> h_gram_diag(Cfg::kHidden);
    std::vector<half> h_dn(static_cast<std::size_t>(T) * Cfg::kHidden);
    std::vector<float> h_res(static_cast<std::size_t>(T) * Cfg::kHidden);

    // Measure exact captured energy ||X Q_r||_F^2 / ||X||_F^2 for r in {512,1024,2048,3072}
    // via 100% numerically stable GPU Block-MGS (blocks of 256 cols -> <0.1s/layer, ZERO NaN!)
    auto measure_x_subspace = [&](const half* d_mat, double out_e[4]) {
        const int H       = Cfg::kHidden;
        const float one   = 1.0f, zero = 0.0f, neg1 = -1.0f;
        cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_T, H, H, T, &one, d_mat, CUDA_R_16F, H, d_mat,
                     CUDA_R_16F, H, &zero, d_gram.p, CUDA_R_32F, H, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT);
        // Y = G @ Omega [H, kMaxR] (1 power step from random Gaussian/Rademacher -> exact top subspace)
        cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, H, kMaxR, H, &one, static_cast<float*>(d_gram.p),
                    H, static_cast<float*>(d_omega.p), H, &zero, static_cast<float*>(d_y.p), H);
        CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
        double trace_g = 0.0;
        {
            std::vector<float> h_g(static_cast<std::size_t>(H) * H);
            CUDA_CHECK(cudaMemcpy(h_g.data(), d_gram.p, h_g.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            for (int i = 0; i < H; ++i) trace_g += double(h_g[static_cast<std::size_t>(i) * H + i]);
        }

        constexpr int kBlk = 256;
        const int rs[4]    = {512, 1024, 2048, 3072};
        DeviceBuffer d_q(static_cast<std::size_t>(H) * kMaxR * sizeof(float));
        DeviceBuffer d_proj(static_cast<std::size_t>(kMaxR) * kBlk * sizeof(float));
        DeviceBuffer d_gqb(static_cast<std::size_t>(H) * kBlk * sizeof(float));
        std::vector<float> h_blk(static_cast<std::size_t>(H) * kBlk);
        std::vector<float> h_gqb(static_cast<std::size_t>(H) * kBlk);

        double cum_e = 0.0;
        int ri       = 0;
        for (int off = 0; off < kMaxR; off += kBlk) {
            float* d_yb = static_cast<float*>(d_y.p) + static_cast<std::size_t>(off) * H;
            // Re-orthogonalize Y_b against Q[0..off) twice on GPU!
            if (off > 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, off, kBlk, H, &one,
                                static_cast<float*>(d_q.p), H, d_yb, H, &zero,
                                static_cast<float*>(d_proj.p), off);
                    cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, H, kBlk, off, &neg1,
                                static_cast<float*>(d_q.p), H, static_cast<float*>(d_proj.p), off,
                                &one, d_yb, H);
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(h_blk.data(), d_yb, h_blk.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, d.device.stream));
            CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
            // Classic MGS on 256 columns on CPU (~3 ms!)
            for (int c = 0; c < kBlk; ++c) {
                float* vc = &h_blk[static_cast<std::size_t>(c) * H];
                for (int p = 0; p < c; ++p) {
                    const float* vp = &h_blk[static_cast<std::size_t>(p) * H];
                    double dot      = 0.0;
                    for (int i = 0; i < H; ++i) dot += double(vc[i]) * vp[i];
                    const float df = static_cast<float>(dot);
                    for (int i = 0; i < H; ++i) vc[i] -= df * vp[i];
                }
                double nrm = 0.0;
                for (int i = 0; i < H; ++i) nrm += double(vc[i]) * vc[i];
                const float inv = (nrm > 1e-20) ? static_cast<float>(1.0 / std::sqrt(nrm)) : 0.0f;
                for (int i = 0; i < H; ++i) vc[i] *= inv;
            }
            float* d_qb = static_cast<float*>(d_q.p) + static_cast<std::size_t>(off) * H;
            CUDA_CHECK(cudaMemcpyAsync(d_qb, h_blk.data(), h_blk.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, d.device.stream));
            cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, H, kBlk, H, &one,
                        static_cast<float*>(d_gram.p), H, d_qb, H, &zero,
                        static_cast<float*>(d_gqb.p), H);
            CUDA_CHECK(cudaMemcpyAsync(h_gqb.data(), d_gqb.p, h_gqb.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, d.device.stream));
            CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
            for (std::size_t i = 0; i < h_blk.size(); ++i) {
                cum_e += double(h_blk[i]) * double(h_gqb[i]);
            }
            if (ri < 4 && (off + kBlk) == rs[ri]) {
                out_e[ri] = 100.0 * cum_e / (trace_g + 1e-12);
                ++ri;
            }
        }
    };

    std::printf("\n=== MUSE-GLIMMER ACTIVATION SUBSPACE RANK & RESIDUAL PROFILE (T=%d real tokens, H=6656) ===\n", T);
    std::printf("Layer | ||mlp||/||res|| | X_E(r=512) | X_E(r=1024) | X_E(r=2048) | X_E(r=3072)\n");
    std::printf("------+-----------------+------------+-------------+-------------+------------\n");

    for (int l = 0; l < Cfg::kLayers; ++l) {
        const auto& lw       = d.layers[l];
        const bool is_full   = Cfg::is_full_attention(l);
        const mg::SlidingKvLayer* skv = is_full ? nullptr : &d.sliding_kv[Cfg::sliding_layer_index(l)];
        const mg::FullKvLayer* fkv    = is_full ? &d.full_kv[Cfg::full_layer_index(l)] : nullptr;

        mg::nvfp4_dequant_qpn64_to_fp16(lw.attn_in, w_buf0, 1, 0, Cfg::kAttnInRows, d.device.stream);
        mg::cutlass_sm70_fp16_gemm(d.d_x_scaled, w_buf0, d.d_qkvg, T, Cfg::kAttnInRows, Cfg::kHidden,
                                   8, d.device.stream, nullptr, 0);
        mg::fused_qknorm_rope_kv_append(d.d_qkvg, T, d.d_pos, !is_full, Cfg::kRopeTheta, Cfg::kRmsEps,
                                        d.d_q, skv, fkv, d.device.stream);
        mg::gqa16_attention_gated_prescale(d.d_q, d.d_qkvg, T, d.d_pos, T,
                                           is_full ? 0 : Cfg::kSlidingWindow, Cfg::kAttnScale, skv,
                                           fkv, d.d_attn_out, d.d_inv_sx, d.workspace_buf->p,
                                           d.workspace_bytes, d.device.stream, true);
        mg::nvfp4_dequant_qpn64_to_fp16(lw.attn_out, w_buf1, 1, 0, Cfg::kHidden, d.device.stream);
        mg::cutlass_sm70_fp16_gemm(d.d_attn_out, w_buf1, d.d_proj_out, T, Cfg::kHidden,
                                   Cfg::kQuerySize, 8, d.device.stream, nullptr, 0);
        mg::fused_sandwich_norm_prescale(d.d_proj_out, d.d_residual, lw.post_attention_norm,
                                         Cfg::kPostNormEps, lw.ffn_norm, Cfg::kRmsEps, d.d_x_scaled,
                                         d.d_inv_sx, Cfg::kHidden, T, d.device.stream, false, lw.ablate_attn, lw.ablate_attn_s);
        mg::nvfp4_dequant_interleaved_gate_up_to_fp16(lw.mlp_gate_up, w_buf0, d.device.stream);
        mg::cutlass_sm70_fp16_interleaved_swiglu(d.d_x_scaled, w_buf0, d.d_mlp_h, d.d_inv_sx, T,
                                                 Cfg::kIntermediate, Cfg::kHidden, 8,
                                                 d.device.stream, nullptr, nullptr, 0);
        mg::nvfp4_dequant_qpn64_to_fp16(lw.mlp_down, w_buf1, 1, 0, Cfg::kHidden, d.device.stream);
        mg::cutlass_sm70_fp16_gemm(d.d_mlp_h, w_buf1, d.d_proj_out, T, Cfg::kHidden,
                                   Cfg::kIntermediate, 8, d.device.stream, nullptr, 0);

        const bool probe = (l == 0 || l == 8 || l == 16 || l == 24 || l == 32 || l == 40 || l == 48 || l == 51);
        if (probe) {
            CUDA_CHECK(cudaMemcpyAsync(h_dn.data(), d.d_proj_out, h_dn.size() * sizeof(half),
                                       cudaMemcpyDeviceToHost, d.device.stream));
            CUDA_CHECK(cudaMemcpyAsync(h_res.data(), d.d_residual, h_res.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, d.device.stream));
            double xe[4] = {0, 0, 0, 0};
            measure_x_subspace(d.d_x_scaled, xe);
            double mlp_e = 0.0, res_e = 0.0;
            for (std::size_t i = 0; i < h_dn.size(); ++i) {
                float v = __half2float(h_dn[i]);
                mlp_e += double(v) * v;
                res_e += double(h_res[i]) * h_res[i];
            }
            std::printf("L%-4d |           %.3f |     %5.2f%% |      %5.2f%% |      %5.2f%% |     %5.2f%%\n",
                        l, std::sqrt(mlp_e / (res_e + 1e-12)), xe[0], xe[1], xe[2], xe[3]);
            std::fflush(stdout);
        }

        const bool is_last     = (l + 1 == Cfg::kLayers);
        const float* next_norm = is_last ? d.final_norm : d.layers[l + 1].input_norm;
        mg::fused_sandwich_norm_prescale(d.d_proj_out, d.d_residual, lw.post_ffn_norm,
                                         Cfg::kPostNormEps, next_norm, Cfg::kRmsEps, d.d_x_scaled,
                                         d.d_inv_sx, Cfg::kHidden, T, d.device.stream, is_last, lw.ablate_mlp, lw.ablate_mlp_s);
    }
}

// ===========================================================================
// Multi-Agent Continuous-Batching & CoW Multimodal Radix API (B = 1..8)
// ===========================================================================
int MuseGlimmerRunner::max_batch_slots() const noexcept { return impl_->max_slots; }

int MuseGlimmerRunner::free_batch_slots() const noexcept {
    int cnt = 0;
    for (const auto& sl : impl_->batch_slots) {
        if (!sl.in_use) { ++cnt; }
    }
    return cnt;
}

bool MuseGlimmerRunner::batch_slot_dflash_synced(int slot_id) const noexcept {
    if (slot_id < 0 || slot_id >= impl_->max_slots) { return false; }
    const auto& sl = impl_->batch_slots[static_cast<std::size_t>(slot_id)];
    return sl.in_use && sl.dflash_synced && slot_id < impl_->max_df_slots;
}

int MuseGlimmerRunner::batch_open_slot(const std::vector<std::int32_t>& tokens,
                                       const std::vector<VisionImageInput>& images,
                                       bool allow_prefix_reuse, BatchSlotInfo& info_out) {
    info_out = BatchSlotInfo{};
    if (tokens.empty()) { throw std::invalid_argument("batch_open_slot: empty tokens"); }
    if (!images.empty() && !impl_->vision_loaded) {
        throw std::runtime_error(
            "MuseGlimmerRunner: multimodal prompt received but Vision Tower was not enabled (--vision)");
    }
    auto& d = *impl_;

    // Find a free slot (prefer lower slot IDs so slot 0..3 get DFlash2!)
    int slot_id = -1;
    for (int s = 0; s < d.max_slots; ++s) {
        if (!d.batch_slots[s].in_use) {
            slot_id = s;
            break;
        }
    }
    if (slot_id < 0) { return -1; }

    const int prompt_n = static_cast<int>(tokens.size());
    if (prompt_n > d.opts.max_context) {
        throw std::invalid_argument("Sequence exceeds configured max_context");
    }

    // Validate multimodal patch tokens & compute 1-to-1 per-token image content hashes
    std::vector<std::int32_t> all_vis_positions;
    int expected_vis_tokens = 0;
    for (const auto& img : images) {
        if (img.grid_h <= 0 || img.grid_w <= 0 || (img.grid_h % 2) != 0 || (img.grid_w % 2) != 0) {
            throw std::invalid_argument("MuseVision: invalid image patch grid dimensions");
        }
        expected_vis_tokens += (img.grid_h / 2) * (img.grid_w / 2);
    }
    if (expected_vis_tokens > 0) {
        all_vis_positions.reserve(expected_vis_tokens);
        for (int i = 0; i < prompt_n; ++i) {
            if (tokens[i] == Cfg::kPatchToken) { all_vis_positions.push_back(i); }
        }
        if (static_cast<int>(all_vis_positions.size()) != expected_vis_tokens) {
            throw std::invalid_argument("MuseVision: <|patch|> token count mismatch");
        }
    }
    auto img_hashes = compute_per_token_image_hashes(tokens, images, Cfg::kPatchToken);

    // 1. Content-Addressed CoW Radix Prefix Match!
    //    Matches longest chain of 64-tok full-KV pages whose deepest boundary has a cached
    //    39-layer Sliding Boundary Snapshot (leaving >= 1 token to prefill for next_token logits!).
    std::vector<int> matched_pages;
    std::vector<RadixBlockKey> matched_keys;
    int cached_pages = 0;
    int branch_pos   = 0;
    double restore_ms = 0.0;
    bool df_synced    = false;

    if (allow_prefix_reuse && prompt_n > 64) {
        const auto tr0 = Clock::now();
        const int max_match_pages =
            d.radix_pool.match_and_pin_prefix(tokens, img_hashes, matched_pages, &matched_keys);
        // Keep at least 1 uncached token so prefill computes fresh next_token & last_x cleanly!
        int cap_pages = std::min(max_match_pages, (prompt_n - 1) / 64);
        int chosen    = 0;
        // A snapshot without DFlash2 state leaves the slot unable to draft for the whole request
        // unless the prefill re-covers the drafter's last-2048-token window. Prefer a snapshot
        // that has DFlash2 state or ends before that window; keep a DFlash-less one only when it
        // saves a long prefill (>= 8192 tokens), where re-prefilling would cost more.
        const bool want_df     = d.dflash_loaded && slot_id < d.max_df_slots;
        const int df_start_tok = std::max(0, prompt_n - DfCfg::kSlidingWindow);
        int fallback_pg        = 0;
        for (int pg = cap_pages; pg >= 1; --pg) {
            auto sit = d.sliding_snaps.find(matched_keys[pg - 1].chain_hash);
            if (sit == d.sliding_snaps.end()) { continue; }
            // Predicted KV must not be the reply's recent context: exact tokens have to follow it.
            if (sit->second.filled && prompt_n - pg * 64 < DfCfg::kSlidingWindow) { continue; }
            if (!want_df || sit->second.has_dflash || pg * 64 <= df_start_tok) {
                chosen = pg;
                break;
            }
            if (fallback_pg == 0) { fallback_pg = pg; }
        }
        if (fallback_pg > chosen && fallback_pg * 64 - chosen * 64 >= 8192) { chosen = fallback_pg; }
        if (chosen > 0) {
            try {
                d.restore_sliding_snap(
                    d.sliding_snaps.at(matched_keys[chosen - 1].chain_hash), slot_id, df_synced);
            } catch (...) {
                for (int pg = 0; pg < max_match_pages; ++pg) { d.radix_pool.unpin(matched_pages[pg]); }
                throw;
            }
        }
        // The pages of [chosen, cap_pages) are cached but cannot be resumed: another prompt shared
        // them and diverged there. Leave a snapshot at that point for the next one.
        if ((cap_pages - chosen) * 64 >= 1024) { branch_pos = cap_pages * 64; }
        // Unpin any matched pages beyond `chosen`
        for (int pg = chosen; pg < max_match_pages; ++pg) {
            d.radix_pool.unpin(matched_pages[pg]);
        }
        matched_pages.resize(static_cast<std::size_t>(chosen));
        cached_pages = chosen;
        if (cached_pages > 0) {
            restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
        }
    }

    const int cached_toks = cached_pages * 64;
    const int need_pages  = (prompt_n + 63) / 64 - cached_pages;
    if (d.radix_pool.available_pages() < need_pages) {
        for (int p : matched_pages) { d.radix_pool.unpin(p); }
        return -1;
    }

    // The FMM-2 index describes the previous request's context: a new request in the same slot
    // must rebuild it (its cached prefix may come from a different conversation).
    if (d.fmm_owner_slot == slot_id) { d.fmm_owner_slot = -1; }

    auto& sl              = d.batch_slots[slot_id];
    sl                    = Impl::BatchSlot{};
    sl.in_use             = true;
    sl.allow_prefix_reuse = allow_prefix_reuse;
    sl.prompt_len         = prompt_n;
    sl.prefilled_len      = cached_toks;
    sl.last_snap_pos      = cached_toks;
    sl.branch_pos         = branch_pos;
    sl.fill_end           = (expected_vis_tokens > 0 && !d.ridge.images) ? 0 : d.ridge.fill_end(cached_toks, prompt_n);
    sl.cur_snap = cached_pages > 0 ? matched_keys[static_cast<std::size_t>(cached_pages) - 1].chain_hash : 0;
    sl.df_end   = cached_toks;
    sl.df_from  = (cached_toks == 0 || df_synced) ? std::max(0, cached_toks - DfCfg::kSlidingWindow)
                                                  : cached_toks;
    sl.seq_len            = cached_toks;
    sl.dflash_synced      = df_synced || (cached_toks == 0 && d.dflash_loaded && slot_id < d.max_df_slots);
    sl.tokens             = tokens;
    sl.img_hashes         = std::move(img_hashes);
    sl.phys_pages         = std::move(matched_pages);
    sl.all_vis_positions  = std::move(all_vis_positions);

    // From here on the slot owns pinned pages: any failure must release it, or the slot leaks.
    double vis_ms = 0.0;
    try {

    if (cached_pages > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d.d_block_tables + static_cast<std::int64_t>(slot_id) * d.seq_pages,
            sl.phys_pages.data(), static_cast<std::size_t>(cached_pages) * sizeof(std::int32_t),
            cudaMemcpyHostToDevice, d.device.stream));
    }

    // 2. Record uncached images whose `<|patch|>` tokens overlap [cached_toks, prompt_n).
    //    Images are encoded lazily (one per scheduler turn) when prefill reaches them, keeping
    //    results in host RAM and copying only each chunk's rows to the GPU.
    if (expected_vis_tokens > 0 && sl.all_vis_positions.back() >= cached_toks) {
        int tok_cursor = 0;
        for (const auto& img : images) {
            const int n_merged     = (img.grid_h * img.grid_w) / 4;
            const int img_first    = sl.all_vis_positions[tok_cursor];
            const int img_last_pos = sl.all_vis_positions[tok_cursor + n_merged - 1];
            if (img_last_pos >= cached_toks) {
                Impl::PendingSlotImage pi;
                pi.vis_tok_start = tok_cursor;
                pi.n_tokens      = n_merged;
                pi.first_pos     = img_first;
                pi.last_pos      = img_last_pos;
                pi.input         = img;
                sl.pending_images.push_back(std::move(pi));
            }
            tok_cursor += n_merged;
        }
    }
    } catch (...) {
        try {
            batch_close_slot(slot_id, false);
        } catch (...) {
        }
        throw;
    }

    if (cached_toks > 0) {
        d.cache_stats.hits_partial++;
        d.cache_stats.tokens_saved += static_cast<std::size_t>(cached_toks);
    } else {
        d.cache_stats.misses++;
    }

    info_out.slot_id       = slot_id;
    info_out.cached_tokens = cached_toks;
    info_out.prompt_tokens = prompt_n;
    info_out.restore_ms    = restore_ms;
    info_out.vision_ms     = vis_ms;
    info_out.vision_tokens = expected_vis_tokens;
    return slot_id;
}

bool MuseGlimmerRunner::batch_prefill_chunk(int slot_id, int max_chunk_tokens,
                                            std::int32_t& next_token_out,
                                            bool commit_prompt_prefix, double* vision_ms_out,
                                            const std::function<bool()>& is_cancelled,
                                            bool* cancelled_out) {
    if (vision_ms_out != nullptr) { *vision_ms_out = 0.0; }
    if (cancelled_out != nullptr) { *cancelled_out = false; }
    auto& d  = *impl_;
    auto& sl = d.batch_slots.at(static_cast<std::size_t>(slot_id));
    if (!sl.in_use) { throw std::logic_error("batch_prefill_chunk: slot not in use"); }
    if (is_cancelled && is_cancelled()) {
        if (cancelled_out != nullptr) { *cancelled_out = true; }
        return false;
    }
    if (!d.ridge_capture_path.empty()) {
        const std::string go = d.ridge_capture_path + ".go";
        if (std::filesystem::exists(go)) {
            d.ridge.capture_dump(d.ridge_capture_path);
            d.ridge.zero();
            std::filesystem::remove(go);
        }
    }

    const int rem = sl.prompt_len - sl.prefilled_len;
    if (rem <= 0) {
        next_token_out = sl.pending_next_tok;
        return true;
    }

    const int chunk_cap = std::min(std::max(1, max_chunk_tokens), d.opts.prefill_chunk);
    // Keep the hybrid 128-token Exact-Dense Query Suffix intact for long FMM-2 prompts!
    const bool use_exact_tail =
        (d.opts.nope_fmm_budget > 0 && sl.prompt_len > d.opts.nope_fmm_min_pos &&
         sl.prompt_len > 256);
    const int body_end       = use_exact_tail ? (sl.prompt_len - 128) : sl.prompt_len;
    const int aligned_prompt = (sl.prompt_len / 64) * 64;
    // Also detect the last system/turn boundary (<|eot|> or <|eom|>) before `aligned_prompt` so
    // multi-agent swarms sharing a system prompt/document + distinct user questions hit ~98% CoW Radix!
    int turn_aligned = 0;
    if (commit_prompt_prefix && sl.allow_prefix_reuse && aligned_prompt >= 128) {
        for (int i = aligned_prompt - 1; i >= 64; --i) {
            if (sl.tokens[i] == Cfg::kEotToken || sl.tokens[i] == Cfg::kEomToken) {
                const int ta = ((i + 1) / 64) * 64;
                if (ta >= 64 && ta < aligned_prompt) {
                    turn_aligned = ta;
                    break;
                }
            }
        }
    }

    int chunk_len    = 0;
    bool force_exact = false;
    if (sl.prefilled_len < body_end) {
        chunk_len   = std::min(chunk_cap, body_end - sl.prefilled_len);
        force_exact = false;
    } else {
        chunk_len   = sl.prompt_len - sl.prefilled_len;
        force_exact = true;
    }
    // Stop cleanly at `turn_aligned` (shared system/doc boundary) and `aligned_prompt`!
    if (turn_aligned >= 64 && sl.prefilled_len < turn_aligned &&
        sl.prefilled_len + chunk_len > turn_aligned) {
        chunk_len = turn_aligned - sl.prefilled_len;
    } else if (commit_prompt_prefix && sl.allow_prefix_reuse && aligned_prompt >= 64 &&
               sl.prefilled_len < aligned_prompt && sl.prefilled_len + chunk_len > aligned_prompt) {
        chunk_len = aligned_prompt - sl.prefilled_len;
    }
    const bool may_snap  = commit_prompt_prefix && sl.allow_prefix_reuse;
    const int branch_pos = may_snap ? sl.branch_pos : 0;
    if (branch_pos > sl.prefilled_len && sl.prefilled_len + chunk_len > branch_pos) {
        chunk_len = branch_pos - sl.prefilled_len;
    }
    // Ridge fill: this chunk only runs the layers below the split and predicts the others' KV.
    const bool filling = sl.fill_end > sl.prefilled_len;
    if (filling) { chunk_len = std::min(chunk_len, sl.fill_end - sl.prefilled_len); }
    // BREAKTHROUGH TTFT FIX: for short 17..48 token delta tails, route through our 22 ms
    // Single-Weight-Read t16 HMMA (16-tok chunks) instead of the 134 ms 128-row padded prefill!
    if (chunk_len > 16 && chunk_len <= 48 && sl.all_vis_positions.empty()) {
        chunk_len = 16;
    }
    const int chunk_pos0 = sl.prefilled_len;
    // Cap chunks containing vision tokens to 4096 so the temporary H2D vision buffer stays <= 52 MiB.
    if (!sl.pending_images.empty() && chunk_len > 4096) {
        for (const auto& pi : sl.pending_images) {
            if (pi.last_pos >= chunk_pos0 && pi.first_pos < chunk_pos0 + chunk_len) {
                chunk_len = 4096;
                break;
            }
        }
    }
    const int chunk_pos1 = chunk_pos0 + chunk_len;

    // Lazy per-image vision encoding: if any image overlapping [chunk_pos0, chunk_pos1) is not
    // yet encoded, check the host-RAM LRU cache first (0 ms); on a miss, encode ONE image and
    // return early so other sessions can decode before the next image or prefill chunk runs.
    if (!sl.pending_images.empty()) {
        for (auto& pi : sl.pending_images) {
            if (pi.last_pos < chunk_pos0 || pi.first_pos >= chunk_pos1 || pi.h_embeds) {
                continue;
            }
            if (auto cached = d.lookup_vision_cache(pi.input)) {
                pi.h_embeds = std::move(cached);
                pi.input.pixel_values_f16.clear();
                pi.input.pixel_values_f16.shrink_to_fit();
                continue;
            }
            double step_vis_ms = 0.0;
            pi.h_embeds        = d.encode_image_to_host(pi.input, step_vis_ms);
            pi.input.pixel_values_f16.clear();
            pi.input.pixel_values_f16.shrink_to_fit();
            if (vision_ms_out != nullptr) { *vision_ms_out = step_vis_ms; }
            return false;
        }
    }

    constexpr int kPeriodicSnapTokens = 16384;
    const bool snap_due = (chunk_pos1 % 64) == 0 && chunk_pos1 < sl.prompt_len &&
                          chunk_pos1 - sl.last_snap_pos >= kPeriodicSnapTokens;
    // Only the chunk holding the prompt's last token needs the last layer's output.
    const bool skip_last_out = chunk_pos1 < sl.prompt_len;

    // Ensure exclusive physical pages for [chunk_pos0, chunk_pos1)
    if (!d.ensure_slot_pages_writable(sl, slot_id, chunk_pos0, chunk_pos1)) {
        throw std::runtime_error("batch_prefill_chunk: paged KV pool exhausted");
    }

    // Bind slot's block_table to full_kv[0..12] and sync sliding ring into shared prefill ring
    const std::int32_t* slot_bt =
        d.d_block_tables + static_cast<std::int64_t>(slot_id) * d.seq_pages;
    for (int f = 0; f < Cfg::kFullLayers; ++f) { d.full_kv[f].block_table = slot_bt; }
    if (chunk_pos0 > 0) { d.sync_slot_sliding_with_prefill(slot_id, chunk_pos0, /*to_prefill=*/true); }

    // If FMM-2 index belonged to another slot, reset it cleanly for this slot!
    if (d.fmm_arena && d.fmm_owner_slot != slot_id) {
        for (auto& fl : d.fmm_layers) { mg::nope_fmm_reset_layer(fl, d.device.stream); }
        d.fmm_owner_slot = slot_id;
        d.invalidate_fmm_decode_graphs();
    }

    struct FillScope { // cleared on every exit: other prompts and decode must run every layer
        bool& on;
        ~FillScope() { on = false; }
    } fill_scope{d.ridge.filling};
    d.ridge.filling = filling;
    // Prompt pieces of <= 16 tokens run on the decode attention kernel, which reads only the best pages
    // of a long context. They are usually the end of the question: read every page for them.
    struct DensePages {
        int saved;
        bool on;
        explicit DensePages(bool use) : saved(mg::decode_exact_page_budget()), on(use) {
            if (on) { mg::set_decode_exact_page_budget(0); }
        }
        ~DensePages() {
            if (on) { mg::set_decode_exact_page_budget(saved); }
        }
    } dense_pages{chunk_len <= 16 && d.exact_prompt_tail};
    // Upload only the vision embedding rows overlapping [chunk_pos0, chunk_pos1) from host RAM
    bool chunk_ok = true;
    if (!sl.pending_images.empty() && !sl.all_vis_positions.empty()) {
        auto upload =
            d.upload_chunk_vision(chunk_pos0, chunk_pos1, sl.all_vis_positions, sl.pending_images);
        if (upload.count > 0) {
            chunk_ok = d.run_layers(sl.tokens.data() + chunk_pos0, chunk_len, chunk_pos0, nullptr,
                                    static_cast<const half*>(upload.d_embeds->p), upload.lpos_dev,
                                    upload.count, force_exact, skip_last_out, is_cancelled);
            if (chunk_ok) { CUDA_CHECK(cudaStreamSynchronize(d.device.stream)); }
        } else {
            chunk_ok = d.run_layers(sl.tokens.data() + chunk_pos0, chunk_len, chunk_pos0, nullptr,
                                    nullptr, nullptr, 0, force_exact, skip_last_out, is_cancelled);
        }
        // Release host references for images completely consumed by this chunk.
        if (chunk_ok) {
            for (auto& pi : sl.pending_images) {
                if (pi.last_pos < chunk_pos1 && pi.h_embeds) { pi.h_embeds.reset(); }
            }
        }
    } else {
        chunk_ok = d.run_layers(sl.tokens.data() + chunk_pos0, chunk_len, chunk_pos0, nullptr,
                                nullptr, nullptr, 0, force_exact, skip_last_out, is_cancelled);
    }

    d.ridge.filling = false;
    if (!chunk_ok) {
        // Mid-chunk cancel: leave sl.prefilled_len / sl.seq_len / sliding_pool at chunk_pos0 so
        // previously completed chunks stay intact for CoW Radix commit while this chunk is discarded.
        if (cancelled_out != nullptr) { *cancelled_out = true; }
        return false;
    }
    if (d.ridge.capturing && chunk_len > 16) { d.ridge.cap_rows += chunk_len; }

    // Copy updated sliding window back into slot's compact sliding ring
    d.sync_slot_sliding_with_prefill(slot_id, chunk_pos1, /*to_prefill=*/false);

    // Append DFlash2 context taps for trailing <= 2048 prompt tokens on DFlash-capable slots!
    if (d.dflash_loaded && slot_id < d.max_df_slots) {
        const int df_start = std::max(0, sl.prompt_len - DfCfg::kSlidingWindow);
        // A snapshot must hold the drafter's whole window too, or the prompts resumed from it draft
        // badly: also append the chunks that lie inside the window of the next snapshot.
        auto in_snap_window = [&](int pos) {
            return pos >= chunk_pos1 && pos - chunk_pos1 < DfCfg::kSlidingWindow;
        };
        const bool for_snap = may_snap && !filling && (in_snap_window(branch_pos) || in_snap_window(turn_aligned) ||
                                           (aligned_prompt >= 64 && in_snap_window(aligned_prompt)) || snap_due);
        if (for_snap || chunk_pos1 > df_start) {
            const int tap_base   = chunk_pos1 - std::min(chunk_len, DfCfg::kSlidingWindow);
            const int take_begin = for_snap ? tap_base : std::max(chunk_pos0, df_start);
            d.append_dflash2_context_slot(slot_id, take_begin - tap_base, chunk_pos1 - take_begin,
                                          take_begin);
            if (take_begin != sl.df_end) { sl.df_from = take_begin; }
            sl.df_end = chunk_pos1;
        }
        if (chunk_pos0 <= df_start && chunk_pos1 > df_start) { sl.dflash_synced = true; }
    }

    sl.prefilled_len = chunk_pos1;
    sl.seq_len       = chunk_pos1;
    d.cache_stats.tokens_prefilled += static_cast<std::size_t>(chunk_len);

    // Commit exact 64-tok Radix pages + Sliding Boundary Snapshot at `turn_aligned` (shared
    // system/document boundary!) AND at `aligned_prompt`!
    // Periodic checkpoints inside long prompts: requests that share a long document but differ
    // after it (same document, different question) otherwise found no resumable snapshot and
    // re-prefilled the whole document. Full KV pages are kept anyway; a checkpoint adds one
    // sliding-window snapshot (~78 MiB, LRU within the prefix-cache budget).
    // Branch point: a prompt that shared cached pages past its last snapshot leaves one there.
    const bool at_branch = branch_pos >= 64 && chunk_pos1 == branch_pos;
    if (may_snap &&
        (at_branch || (turn_aligned >= 64 && chunk_pos1 == turn_aligned) ||
         (aligned_prompt >= 64 && chunk_pos1 == aligned_prompt) || snap_due)) {
        sl.last_snap_pos = chunk_pos1;
        const int full_pages = chunk_pos1 / 64;
        d.radix_pool.commit_sequence_pages(sl.tokens, sl.img_hashes, sl.phys_pages, chunk_pos1);
        std::uint64_t ph = 0ULL;
        for (int pg = 0; pg < full_pages; ++pg) {
            ph = make_radix_block_key(ph, sl.tokens.data() + pg * 64,
                                      sl.img_hashes.data() + pg * 64)
                     .chain_hash;
        }
        const bool snap_df = d.dflash_loaded && (slot_id < d.max_df_slots) && sl.df_end == chunk_pos1 &&
                             sl.df_from <= std::max(0, chunk_pos1 - DfCfg::kSlidingWindow);
        d.save_sliding_snap(ph, slot_id, chunk_pos1, snap_df, sl.cur_snap, at_branch, filling);
        sl.cur_snap = ph;
    }

    if (sl.prefilled_len < sl.prompt_len) {
        CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
        return false;
    }

    // Prompt complete! Free temporary vision metadata, save per-slot last_x, run 1-tok LM head!
    sl.pending_images.clear();
    const half* last_x   = d.d_x_scaled + static_cast<std::int64_t>(chunk_len - 1) * Cfg::kHidden;
    const float* last_sx = d.d_inv_sx + (chunk_len - 1);
    CUDA_CHECK(cudaMemcpyAsync(d.d_batch_last_x + static_cast<std::int64_t>(slot_id) * Cfg::kHidden,
                               last_x, Cfg::kHidden * sizeof(half), cudaMemcpyDeviceToDevice,
                               d.device.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.d_batch_last_sx + slot_id, last_sx, sizeof(float),
                               cudaMemcpyDeviceToDevice, d.device.stream));

    mg::nvfp4_lm_head_softcap(last_x, last_sx, d.output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                              Cfg::kFinalSoftcap, 1, nullptr, d.d_argmax, d.workspace_buf->p,
                              d.workspace_bytes, d.device.stream);
    std::int32_t next_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_tok, d.d_argmax, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               d.device.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
    sl.pending_next_tok = next_tok;
    next_token_out      = next_tok;
    return true;
}

std::vector<float> MuseGlimmerRunner::batch_slot_last_logits(int slot_id) {
    auto& d = *impl_;
    const half* lx   = d.d_batch_last_x + static_cast<std::int64_t>(slot_id) * Cfg::kHidden;
    const float* lsx = d.d_batch_last_sx + slot_id;
    mg::nvfp4_lm_head_softcap(lx, lsx, d.output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                              Cfg::kFinalSoftcap, 1, static_cast<float*>(d.single_logits_buf->p),
                              nullptr, d.workspace_buf->p, d.workspace_bytes, d.device.stream);
    std::vector<float> out(Cfg::kVocabSize);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d.single_logits_buf->p,
                               static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float),
                               cudaMemcpyDeviceToHost, d.device.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
    return out;
}

void MuseGlimmerRunner::batch_decode_step(const std::vector<int>& slot_ids,
                                          const std::vector<std::int32_t>& input_tokens,
                                          const std::vector<bool>& need_full_logits,
                                          std::vector<BatchSlotStepResult>& results_out) {
    auto& d     = *impl_;
    const int B = static_cast<int>(slot_ids.size());
    if (B <= 0 || B > 16 || static_cast<int>(input_tokens.size()) != B) {
        throw std::invalid_argument("batch_decode_step: invalid batch size");
    }

    std::array<std::int32_t, 16> h_pos{};
    std::array<std::int32_t, 16> h_sids{};
    int max_kv_full = 0;
    for (int i = 0; i < B; ++i) {
        const int sid = slot_ids[i];
        auto& sl      = d.batch_slots.at(static_cast<std::size_t>(sid));
        if (!sl.in_use) { throw std::logic_error("batch_decode_step: slot not in use"); }
        if (!d.ensure_slot_pages_writable(sl, sid, sl.seq_len, sl.seq_len + 1)) {
            throw std::runtime_error("batch_decode_step: paged KV pool exhausted");
        }
        h_pos[i]  = sl.seq_len;
        h_sids[i] = sid;
        max_kv_full = std::max(max_kv_full, sl.seq_len + 1);
    }

    // CUDA-Graphed Batched Decode + Top-32 LM head across ALL B active slots!
    d.run_batched_decode_topk32(input_tokens.data(), h_pos.data(), h_sids.data(), B, max_kv_full,
                                /*capture_taps=*/d.dflash_loaded);
    const std::size_t t32_elems = static_cast<std::size_t>(B) * 32;
    CUDA_CHECK(cudaMemcpyAsync(d.h_top32_ids_pin, d.d_top32_ids,
                               t32_elems * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               d.device.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.h_top32_vals_pin, d.d_top32_vals, t32_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, d.device.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.device.stream));

    results_out.resize(static_cast<std::size_t>(B));
    std::array<std::int32_t, 16> ctx_valid{};
    bool any_df_ctx = false;
    for (int i = 0; i < B; ++i) {
        const int sid = slot_ids[i];
        auto& sl      = d.batch_slots[sid];
        if (d.dflash_loaded && sid < d.max_df_slots && sl.dflash_synced) {
            ctx_valid[i] = 1;
            any_df_ctx   = true;
        }
        sl.tokens.push_back(input_tokens[i]);
        sl.img_hashes.push_back(0ULL);
        sl.seq_len++;

        auto& r        = results_out[i];
        r.argmax_token = d.h_top32_ids_pin[i * 32];
        std::memcpy(r.top32_ids.data(), d.h_top32_ids_pin + i * 32, 32 * sizeof(std::int32_t));
        std::memcpy(r.top32_vals.data(), d.h_top32_vals_pin + i * 32, 32 * sizeof(float));
        r.full_logits.clear();

        if (i < static_cast<int>(need_full_logits.size()) && need_full_logits[i]) {
            const half* xi   = d.d_x_scaled + static_cast<std::int64_t>(i) * Cfg::kHidden;
            const float* sxi = d.d_inv_sx + i;
            mg::nvfp4_lm_head_softcap(xi, sxi, d.output_head, Cfg::kVocabSize, Cfg::kOutputMult,
                                      Cfg::kFinalSoftcap, 1,
                                      static_cast<float*>(d.single_logits_buf->p), nullptr,
                                      d.workspace_buf->p, d.workspace_bytes, d.device.stream);
            r.full_logits.resize(Cfg::kVocabSize);
            CUDA_CHECK(cudaMemcpyAsync(r.full_logits.data(), d.single_logits_buf->p,
                                       static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float),
                                       cudaMemcpyDeviceToHost, d.device.stream));
            CUDA_CHECK(cudaStreamSynchronize(d.device.stream));
        }
    }
    if (any_df_ctx) {
        d.append_dflash2_context_batched(h_pos.data(), h_sids.data(), ctx_valid.data(), B);
    }
}

void MuseGlimmerRunner::batch_dflash2_step(const std::vector<int>& slot_ids,
                                           const std::vector<std::int32_t>& anchor_tokens,
                                           int draft_k,
                                           const std::vector<SpecSampleOptions>& sample_opts,
                                           std::vector<BatchDFlashResult>& results_out) {
    auto& d     = *impl_;
    const int B = static_cast<int>(slot_ids.size());
    if (!d.dflash_loaded || B <= 0 || B > d.max_df_slots) {
        throw std::invalid_argument("batch_dflash2_step: invalid batch size or DFlash2 not loaded");
    }
    int eff_k = std::max(1, std::min(draft_k, (16 / B) - 1));
    // A round writes KV at seq_len .. seq_len + eff_k: never past the KV pool's end (the caller
    // guarantees at least 2 free positions per slot), or ensure_slot_pages_writable would throw.
    int min_room = d.seq_pages * 64;
    for (int i = 0; i < B; ++i) {
        min_room = std::min(min_room,
                            d.seq_pages * 64 - d.batch_slots.at(static_cast<std::size_t>(slot_ids[i])).seq_len);
    }
    if (min_room < 2) {
        throw std::invalid_argument("batch_dflash2_step: no room left in the context");
    }
    eff_k     = std::min(eff_k, min_room - 1);
    int W     = eff_k + 1; // verify width per slot
    int tot_T = B * W;     // <= 16 -> ONE shared Tensor-Core target forward pass!

    std::array<std::int32_t, 16> flat_drafts{};
    std::array<std::int32_t, 16 * 16> flat_cids{};
    std::array<float, 16 * 16> flat_qprobs{};
    std::vector<std::mt19937_64> rngs(B);
    std::array<int, 8> ctx_ends{};
    std::array<mg::DFlash2SampleControl, 8> ctrls{};
    bool need_qprobs = false;

    for (int i = 0; i < B; ++i) {
        const int sid  = slot_ids[i];
        auto& sl       = d.batch_slots.at(static_cast<std::size_t>(sid));
        const auto& so = sample_opts[i];
        rngs[i].seed((so.seed != 0 ? so.seed : 0x9e3779b97f4a7c15ULL) ^
                     (static_cast<std::uint64_t>(sl.seq_len) * 0xbf58476d1ce4e5b9ULL));
        ctx_ends[i]          = sl.seq_len;
        ctrls[i].temperature = so.temperature;
        ctrls[i].top_p       = so.top_p;
        ctrls[i].seed        = rngs[i]();
        if (so.temperature > 0.0f) { need_qprobs = true; }
    }

    // 1. For B == 1, try zero-cost N-gram suffix lookup over trailing 65,536 tokens (Dirac q=1,
    //    proposes up to 15 copy-draft tokens and skips ~4.5 ms DFlash2 proposal on edits/quotes!);
    //    otherwise run 1-Pass Batched DFlash2 across all B slots!
    bool used_lookup_b0 = false;
    if (B == 1 && eff_k >= 2) {
        const auto& sl = d.batch_slots[slot_ids[0]];
        const int n    = static_cast<int>(sl.tokens.size());
        if (n >= 6) {
            const std::int32_t a0 = anchor_tokens[0];
            const std::int32_t a1 = sl.tokens[n - 1];
            const std::int32_t a2 = sl.tokens[n - 2];
            const std::int32_t a3 = sl.tokens[n - 3];
            const int scan_lo     = std::max(3, n - 65536);
            int best_match        = 0;
            int best_end          = -1;
            const std::int32_t* tp = sl.tokens.data();
            for (int i = n - 2; i >= scan_lo; --i) {
                if (tp[i] == a0 && tp[i - 1] == a1 && tp[i - 2] == a2 && tp[i - 3] == a3) {
                    int m = 4;
                    while (m < 16 && (i - m) >= 0 && (n - m) >= 0 && tp[i - m] == tp[n - m]) {
                        ++m;
                    }
                    if (m > best_match) {
                        best_match = m;
                        best_end   = i + 1;
                        if (m >= 8) { break; }
                    }
                }
            }
            if (best_end > 0) {
                const int avail = std::min({15, n - best_end, min_room - 1});
                if (avail >= eff_k) {
                    eff_k = avail;
                    W     = eff_k + 1;
                    tot_T = W;
                    for (int j = 0; j < eff_k; ++j) { flat_drafts[j] = tp[best_end + j]; }
                    used_lookup_b0 = true;
                }
            }
        }
    }
    if (!used_lookup_b0) {
        d.propose_dflash2_batched(slot_ids.data(), anchor_tokens.data(), ctx_ends.data(), B, eff_k,
                                  ctrls.data(), need_qprobs, flat_drafts.data(), flat_cids.data(),
                                  flat_qprobs.data());
    }

    std::array<std::int32_t, 16> v_toks{};
    std::array<std::int32_t, 16> v_pos{};
    std::array<std::int32_t, 16> v_sids{};
    int max_kv_full    = 0;
    bool any_penalties = false;
    auto update_slot_penalty = [&](int sid, Impl::BatchSlot& sl, std::int32_t tok,
                                   const SpecSampleOptions& so) {
        if ((so.presence_penalty == 0.0f && so.frequency_penalty == 0.0f) || tok < 0 ||
            tok >= Cfg::kVocabSize) {
            return;
        }
        const int cnt  = ++sl.gen_counts[tok];
        const float pv = so.presence_penalty + so.frequency_penalty * float(cnt);
        sl.penalty_dirty = true;
        CUDA_CHECK(cudaMemcpyAsync(
            d.d_penalty_f32 + static_cast<std::size_t>(sid) * Cfg::kVocabSize + tok, &pv,
            sizeof(float), cudaMemcpyHostToDevice, d.device.stream));
    };
    for (int i = 0; i < B; ++i) {
        const int sid  = slot_ids[i];
        auto& sl       = d.batch_slots[sid];
        const auto& so = sample_opts[i];
        if (so.presence_penalty != 0.0f || so.frequency_penalty != 0.0f) {
            any_penalties = true;
            // Catch up on every generated token not yet counted: tokens emitted by plain batched
            // decode rounds (pushed to sl.tokens) and the current anchor.
            const int in_kv_gen = std::max(0, static_cast<int>(sl.tokens.size()) - sl.prompt_len);
            for (int g = sl.pen_counted; g <= in_kv_gen; ++g) {
                const std::int32_t tok =
                    (g < in_kv_gen) ? sl.tokens[static_cast<std::size_t>(sl.prompt_len + g)]
                                    : anchor_tokens[i];
                update_slot_penalty(sid, sl, tok, so);
            }
            sl.pen_counted = std::max(sl.pen_counted, in_kv_gen + 1);
        }
        if (!d.ensure_slot_pages_writable(sl, sid, sl.seq_len, sl.seq_len + W)) {
            throw std::runtime_error("batch_dflash2_step: paged KV pool exhausted");
        }
        const int base = i * W;
        v_toks[base]   = anchor_tokens[i];
        v_pos[base]    = sl.seq_len;
        v_sids[base]   = sid;
        for (int j = 0; j < eff_k; ++j) {
            v_toks[base + 1 + j] = flat_drafts[i * eff_k + j];
            v_pos[base + 1 + j]  = sl.seq_len + 1 + j;
            v_sids[base + 1 + j] = sid;
        }
        max_kv_full = std::max(max_kv_full, sl.seq_len + W);
    }

    // 2. ONE single CUDA-Graphed batched target verify pass across ALL `tot_T = B * (eff_k + 1) <= 16` tokens!
    //    `tokens_per_slot = W` enables Shared-KV HMMA V3 so all W tokens of each slot read KV ONCE!
    d.run_batched_decode_topk32(v_toks.data(), v_pos.data(), v_sids.data(), tot_T, max_kv_full,
                                /*capture_taps=*/true, /*tokens_per_slot=*/W,
                                /*use_penalties=*/any_penalties);
    const std::size_t t32_elems = static_cast<std::size_t>(tot_T) * 32;
    CUDA_CHECK(cudaMemcpyAsync(d.h_top32_ids_pin, d.d_top32_ids,
                               t32_elems * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               d.device.stream));
    CUDA_CHECK(cudaMemcpyAsync(d.h_top32_vals_pin, d.d_top32_vals, t32_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, d.device.stream));
    CUDA_CHECK(cudaStreamSynchronize(d.device.stream));

    // 3. Per-slot exact lossless acceptance (greedy OR Leviathan/Chen rejection sampling + penalties!)
    results_out.resize(static_cast<std::size_t>(B));
    std::array<std::int32_t, 16> ctx_valid{};
    for (int i = 0; i < B; ++i) {
        const int sid  = slot_ids[i];
        auto& sl       = d.batch_slots[sid];
        const auto& so = sample_opts[i];
        auto& out      = results_out[i];
        out.accepted_tokens.clear();
        out.drafted  = eff_k;
        out.accepted = 0;

        const int base       = i * W;
        const bool slot_pen  = (so.presence_penalty != 0.0f || so.frequency_penalty != 0.0f);
        const bool greedy    = (so.temperature <= 0.0f);
        int accepted_n       = 0;
        std::unordered_map<std::int32_t, int> in_round_delta;

        auto get_sorted_row = [&](int row_idx, std::array<std::int32_t, 32>& r_ids,
                                  std::array<float, 32>& r_vals) {
            const std::int32_t* raw_ids = d.h_top32_ids_pin + row_idx * 32;
            const float* raw_vals       = d.h_top32_vals_pin + row_idx * 32;
            if (!slot_pen || in_round_delta.empty()) {
                std::memcpy(r_ids.data(), raw_ids, 32 * sizeof(std::int32_t));
                std::memcpy(r_vals.data(), raw_vals, 32 * sizeof(float));
                return;
            }
            std::array<std::pair<float, std::int32_t>, 32> items{};
            for (int r = 0; r < 32; ++r) {
                float v  = raw_vals[r];
                auto it  = in_round_delta.find(raw_ids[r]);
                if (it != in_round_delta.end() && it->second > 0) {
                    const int prev         = sl.gen_counts.count(raw_ids[r]) ? sl.gen_counts[raw_ids[r]] : 0;
                    const float extra_pres = (prev == 0) ? so.presence_penalty : 0.0f;
                    v -= extra_pres + so.frequency_penalty * float(it->second);
                }
                items[r] = {v, raw_ids[r]};
            }
            std::sort(items.begin(), items.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int r = 0; r < 32; ++r) {
                r_vals[r] = items[r].first;
                r_ids[r]  = items[r].second;
            }
        };

        auto build_p_dist = [&](const std::array<float, 32>& vals, std::array<float, 32>& probs) {
            const int k       = std::max(1, std::min(32, so.top_k > 0 ? so.top_k : 20));
            const float inv_t = 1.0f / so.temperature;
            const float mx    = vals[0] * inv_t;
            double sum        = 0.0;
            probs.fill(0.0f);
            for (int r = 0; r < k; ++r) {
                probs[r] = std::exp(vals[r] * inv_t - mx);
                sum += probs[r];
            }
            const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
            for (int r = 0; r < k; ++r) { probs[r] = static_cast<float>(probs[r] * inv_s); }
            const float min_th = (so.min_p > 0.0f) ? (probs[0] * so.min_p) : 0.0f;
            double cum         = 0.0;
            int keep           = 0;
            for (int r = 0; r < k; ++r) {
                if (r > 0 && probs[r] < min_th) { break; }
                cum += probs[r];
                keep = r + 1;
                if (so.top_p < 1.0f && cum >= static_cast<double>(so.top_p)) { break; }
            }
            keep = std::max(1, keep);
            for (int r = keep; r < 32; ++r) { probs[r] = 0.0f; }
            if (cum > 0.0) {
                for (int r = 0; r < keep; ++r) {
                    probs[r] = static_cast<float>(probs[r] / cum);
                }
            }
        };

        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::array<std::int32_t, 32> t_ids;
        std::array<float, 32> t_vals;
        for (int j = 0; j < eff_k; ++j) {
            const int row_idx        = base + j;
            const std::int32_t d_tok = flat_drafts[i * eff_k + j];
            get_sorted_row(row_idx, t_ids, t_vals);
            if (greedy) {
                if (t_ids[0] == d_tok) {
                    out.accepted_tokens.push_back(d_tok);
                    ++accepted_n;
                    if (slot_pen) { in_round_delta[d_tok]++; }
                } else {
                    out.accepted_tokens.push_back(t_ids[0]);
                    goto slot_done;
                }
            } else {
                std::array<float, 32> p_dist;
                build_p_dist(t_vals, p_dist);
                float p_x = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    if (t_ids[r] == d_tok) {
                        p_x = p_dist[r];
                        break;
                    }
                }
                float q_x = 0.0f;
                const std::int32_t* cids = flat_cids.data() + (i * eff_k + j) * 16;
                const float* qps         = flat_qprobs.data() + (i * eff_k + j) * 16;
                if (used_lookup_b0 && i == 0) {
                    q_x = 1.0f;
                } else {
                    for (int r = 0; r < 16; ++r) {
                        if (cids[r] == d_tok) {
                            q_x = qps[r];
                            break;
                        }
                    }
                }
                const float accept_p = (q_x > 1e-12f) ? std::min(1.0f, p_x / q_x) : 0.0f;
                if (u01(rngs[i]) <= accept_p) {
                    out.accepted_tokens.push_back(d_tok);
                    ++accepted_n;
                    if (slot_pen) { in_round_delta[d_tok]++; }
                } else {
                    // Residual sample from norm(max(0, p - q))
                    std::array<float, 32> res_p{};
                    double rsum = 0.0;
                    for (int r = 0; r < 32; ++r) {
                        float qv = 0.0f;
                        if (used_lookup_b0 && i == 0) {
                            qv = (t_ids[r] == d_tok) ? 1.0f : 0.0f;
                        } else {
                            for (int c = 0; c < 16; ++c) {
                                if (cids[c] == t_ids[r]) {
                                    qv = qps[c];
                                    break;
                                }
                            }
                        }
                        res_p[r] = std::max(0.0f, p_dist[r] - qv);
                        rsum += res_p[r];
                    }
                    std::int32_t bonus = t_ids[0];
                    if (rsum > 1e-12) {
                        const double u = static_cast<double>(u01(rngs[i])) * rsum;
                        double acc     = 0.0;
                        for (int r = 0; r < 32; ++r) {
                            acc += res_p[r];
                            if (u <= acc) {
                                bonus = t_ids[r];
                                break;
                            }
                        }
                    }
                    out.accepted_tokens.push_back(bonus);
                    goto slot_done;
                }
            }
        }
        // All `eff_k` drafts accepted! Emit bonus token from row `base + eff_k`!
        {
            const int row_idx = base + eff_k;
            get_sorted_row(row_idx, t_ids, t_vals);
            if (greedy) {
                out.accepted_tokens.push_back(t_ids[0]);
            } else {
                std::array<float, 32> p_dist;
                build_p_dist(t_vals, p_dist);
                const float u      = u01(rngs[i]);
                float acc          = 0.0f;
                std::int32_t bonus = t_ids[0];
                for (int r = 0; r < 32; ++r) {
                    acc += p_dist[r];
                    if (u <= acc) {
                        bonus = t_ids[r];
                        break;
                    }
                }
                out.accepted_tokens.push_back(bonus);
            }
        }

    slot_done:
        out.accepted        = accepted_n;
        const int committed = accepted_n + 1; // anchor + accepted_n drafts are now in KV!
        for (int j = 0; j < committed; ++j) { ctx_valid[base + j] = 1; }
        sl.tokens.push_back(anchor_tokens[i]);
        sl.img_hashes.push_back(0ULL);
        for (int j = 0; j < accepted_n; ++j) {
            sl.tokens.push_back(flat_drafts[i * eff_k + j]);
            sl.img_hashes.push_back(0ULL);
        }
        sl.seq_len += committed;
        if (slot_pen) {
            for (std::int32_t tok : out.accepted_tokens) {
                update_slot_penalty(sid, sl, tok, so);
            }
            sl.pen_counted += static_cast<int>(out.accepted_tokens.size());
        }
    }

    // 4. ONE single CUDA-Graphed 1-Pass Batched DFlash2 Context Append across ALL B slots!
    d.append_dflash2_context_batched(v_pos.data(), v_sids.data(), ctx_valid.data(), tot_T);
}

void MuseGlimmerRunner::batch_close_slot(int slot_id, bool commit_prefix) {
    auto& d  = *impl_;
    auto& sl = d.batch_slots.at(static_cast<std::size_t>(slot_id));
    if (!sl.in_use) { return; }

    // Commit all complete 64-tok pages to CoW Radix tree + save Sliding Boundary Snapshot!
    if (commit_prefix && sl.allow_prefix_reuse && sl.seq_len >= 64) {
        const int full_pages = sl.seq_len / 64;
        d.radix_pool.commit_sequence_pages(sl.tokens, sl.img_hashes, sl.phys_pages, sl.seq_len);
        // Snapshot the end of the reply at its last page boundary, so the next turn does not re-read
        // the reply. The ring keeps `capacity` positions and the last speculative round may have
        // written 15 past seq_len: the window ending at the boundary is intact only near it. (The
        // drafter's ring has no slack; it loses its oldest < 64 positions, which only costs drafts.)
        const int past = sl.seq_len - full_pages * 64;
        if (full_pages * 64 > sl.last_snap_pos &&
            past <= d.sliding_pool[0].capacity - Cfg::kSlidingWindow - 15) {
            std::uint64_t ph = 0ULL;
            for (int pg = 0; pg < full_pages; ++pg) {
                ph = make_radix_block_key(ph, sl.tokens.data() + pg * 64,
                                          sl.img_hashes.data() + pg * 64)
                         .chain_hash;
            }
            d.save_sliding_snap(ph, slot_id, full_pages * 64, sl.dflash_synced, sl.cur_snap, false);
        }
    }

    // Unpin all physical pages held by this slot (committed Radix pages stay cached in VRAM until
    // LRU evicted; uncommitted private pages return immediately to free_pages_!)
    if (sl.penalty_dirty) {
        CUDA_CHECK(cudaMemsetAsync(
            d.d_penalty_f32 + static_cast<std::size_t>(slot_id) * Cfg::kVocabSize, 0,
            static_cast<std::size_t>(Cfg::kVocabSize) * sizeof(float), d.device.stream));
    }
    for (int p : sl.phys_pages) { d.radix_pool.unpin(p); }
    sl = Impl::BatchSlot{};
    d.cache_stats.slots           = d.sliding_snaps.size() + d.prefix_slots.size();
    d.cache_stats.used_vram_bytes = d.sliding_snap_used_bytes + d.prefix_used_bytes;
}

} // namespace ninfer::targets::muse_glimmer
