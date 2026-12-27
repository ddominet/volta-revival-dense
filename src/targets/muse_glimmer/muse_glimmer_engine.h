#pragma once

#include "ninfer/ops/muse_glimmer.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ninfer::targets::muse_glimmer {

struct MuseGlimmerConfig {
    static constexpr int kLayers           = 52;
    static constexpr int kHidden           = 6656;
    static constexpr int kIntermediate     = 19968;
    static constexpr int kQueryHeads       = 32;
    static constexpr int kKvHeads          = 2;
    static constexpr int kHeadDim          = 128;
    static constexpr int kQuerySize        = kQueryHeads * kHeadDim; // 4096
    static constexpr int kKvSize           = kKvHeads * kHeadDim;    // 256
    static constexpr int kAttnInRows       = 2 * kQuerySize + 2 * kKvSize; // 8704
    static constexpr int kGateUpRows       = 2 * kIntermediate;      // 39936
    static constexpr int kVocabSize        = 202048;
    static constexpr int kPaddedVocabSize  = 202112;
    static constexpr int kSlidingWindow    = 2048;
    static constexpr int kSlidingRingCap   = 4096; // power-of-2 ring for 1-cycle bitmask indexing
    static constexpr int kSlidingLayers    = 39;
    static constexpr int kFullLayers       = 13;

    static constexpr float kRmsEps          = 1.0e-5f;
    static constexpr float kPostNormEps     = 1.0e-8f;
    static constexpr float kRopeTheta       = 500000.0f;
    static constexpr float kQkScaleFactor   = 3.87f;
    // qk_scale_factor / sqrt(128) = 3.87 / 11.313708498984761
    static constexpr float kAttnScale       = 0.34206290540265763f;
    static constexpr float kOutputMult      = 0.19611613513818404f;
    static constexpr float kFinalSoftcap    = 20.0f;

    static constexpr std::int32_t kBosToken        = 200000;
    static constexpr std::int32_t kEosToken        = 200001;
    static constexpr std::int32_t kEomToken        = 200007;
    static constexpr std::int32_t kEotToken        = 200008;
    static constexpr std::int32_t kImageStartToken = 200080;
    static constexpr std::int32_t kImageEndToken   = 200081;
    static constexpr std::int32_t kPatchToken      = 200092;

    static constexpr bool is_full_attention(int layer) noexcept { return (layer % 4) == 3; }
    static constexpr int full_layer_index(int layer) noexcept { return layer / 4; }
    static constexpr int sliding_layer_index(int layer) noexcept {
        return layer - (layer / 4);
    }
};

struct RunnerOptions {
    int device_index                        = 0;
    int max_context                         = 65536;
    // Physical KV pool shared by all slots, in tokens; 0 = max_context. A pool larger than
    // max_context lets concurrent sessions hold more context in total (each still <= max_context).
    int kv_pool_tokens                      = 0;
    int prefill_chunk                       = 4096;
    ops::muse_glimmer::KvCacheDType kv_type = ops::muse_glimmer::KvCacheDType::INT8;
    bool profile_layers                     = false;
    bool enable_dflash2                     = false;
    bool enable_vision                      = false;
    bool dflash2_norm_embed                 = true;
    bool dflash2_apply_output_mult          = false; // Raw output_head logits match selector_softcap=0
    bool enable_exact_box_prune             = true;  // Exact Cauchy/Box upper-bound pruning on NoPE full layers
    int nope_fmm_budget                     = 0;     // 0=100% dense; >0=Online NoPE Spherical FMM-2 near-field token budget!
    int nope_fmm_min_pos                    = 8192;  // Past-token threshold before activating FMM-2
    bool enable_fmm_decode                  = false;  // Opt-in approximate FMM-2 decode; default false = 100% exact box-pruned decode!
    int fmm_decode_min_pos                  = 131072; // Context length threshold for FMM-2 decode attention
    int max_concurrency                     = 1;     // Active concurrent session slots (1..8)
    int osf_mlp_rank                        = 0;     // 0=dense MLP; >0=Online Subspace-Factored mlp_gu rank (e.g. 2048/2560)
    int osf_down_rank                       = 0;     // 0=dense mlp_dn; >0=Output-side OSF mlp_dn rank (e.g. 1536/2048)
    int osf_min_layer                       = 10;    // Layers < osf_min_layer keep dense MLP (except L0 if rank>=2048)
    int gemm_tile_mode                      = 1;     // 1=CUTLASS F32acc, 8=CUTLASS HMMA.F16 (95.7 TFLOP/s!)
    int cuda_core_pct                       = 0;     // For mode 5: >0 FP32 CUDA-core %, <0 FP16x2 CUDA-core %
    bool enable_dual_stream_prefill         = false; // Serial 4-warp dequant avoids L2 thrash on GV100
    std::size_t prefix_cache_vram_mb        = 6144;  // Multi-slot in-VRAM prefix KV cache budget (0 = live-only)
    std::size_t media_cache_bytes           = 1024ULL * 1024ULL * 1024ULL; // Host-RAM LRU budget for encoded images (0 = disabled)
};

struct VisionCacheStats {
    std::size_t capacity_bytes    = 0;
    std::size_t retained_bytes    = 0;
    std::size_t entries           = 0;
    std::uint64_t hits            = 0;
    std::uint64_t misses          = 0;
    std::uint64_t evictions       = 0;
    std::uint64_t oversize_bypass = 0;
};

struct PrefixCacheStats {
    std::size_t slots            = 0;
    std::size_t used_vram_bytes  = 0;
    std::size_t budget_bytes     = 0;
    std::size_t hits_full        = 0;
    std::size_t hits_partial     = 0;
    std::size_t misses           = 0;
    std::size_t tokens_saved     = 0;
    std::size_t tokens_prefilled = 0;
};

struct CachedPrefillResult {
    std::int32_t next_token = -1;
    int cached_tokens       = 0;
    int prefilled_tokens    = 0;
    bool cancelled          = false;
    double restore_ms       = 0.0;
    double prefill_ms       = 0.0;
    double total_ms         = 0.0;
};

struct VisionImageInput {
    int grid_h = 0;
    int grid_w = 0;
    // Patchified FP16 pixel values [grid_h * grid_w, 1176] stored as raw uint16 IEEE-754 half bits.
    std::vector<std::uint16_t> pixel_values_f16;
    std::uint64_t content_hash = 0;
};

struct VisionPrefillResult : CachedPrefillResult {
    double vision_ms  = 0.0;
    int vision_tokens = 0;
};

// Multi-Agent Continuous-Batching Slot Metadata (B = 1..8 concurrent sessions on 1M Paged Radix KV)
struct BatchSlotInfo {
    int slot_id             = -1;
    int cached_tokens       = 0;
    int prompt_tokens       = 0;
    double restore_ms       = 0.0;
    double vision_ms        = 0.0;
    int vision_tokens       = 0;
    std::int32_t next_token = -1;
};

struct BatchSlotStepResult {
    std::int32_t argmax_token = -1;
    std::array<std::int32_t, 32> top32_ids{};
    std::array<float, 32> top32_vals{};
    std::vector<float> full_logits; // populated only when caller sets need_full_logits=true
};

struct BatchDFlashResult {
    std::vector<std::int32_t> accepted_tokens; // 1..draft_k+1 newly committed tokens for this slot
    int drafted   = 0;
    int accepted  = 0;
};

struct SpecDecodeOptions {
    int draft_k            = 7;      // DFlash2 draft tokens per round (1..15; 7 -> W=8 exact HMMA tile!)
    float draft_min_p      = 0.0f;   // Confidence early-exit threshold (0 = disabled)
    bool enable_lookup     = true;   // Zero-cost N-gram context lookup beside DFlash2
    int lookup_min_match   = 6;      // Min backward match length for N-gram lookup
    int lookup_max_drafts  = 15;     // Max drafts per N-gram lookup round (<= 15)
    bool stop_on_eos       = true;
};

struct SpecSampleOptions {
    float temperature       = 0.0f; // <= 0 => exact greedy
    int top_k               = 20;   // <= 32
    float top_p             = 1.0f;
    float min_p             = 0.0f;
    float presence_penalty  = 0.0f;
    float frequency_penalty = 0.0f;
    std::uint64_t seed      = 0;
};

struct SpecDecodeStats {
    std::vector<std::int32_t> tokens;
    int rounds            = 0;
    int dflash_rounds     = 0;
    int lookup_rounds     = 0;
    int total_drafted     = 0;
    int total_accepted    = 0;
    double total_ms       = 0.0;
    double dflash_ms      = 0.0;
    double ctx_append_ms  = 0.0;
    double verify_ms      = 0.0;
};

struct StepTiming {
    double total_ms    = 0.0;
    double embed_ms    = 0.0;
    double attn_in_ms  = 0.0;
    double qknorm_ms   = 0.0;
    double attn_ms     = 0.0;
    double attn_out_ms = 0.0;
    double norm1_ms    = 0.0;
    double mlp_gu_ms   = 0.0;
    double mlp_down_ms = 0.0;
    double norm2_ms    = 0.0;
    double head_ms     = 0.0;
};

struct LoadReport {
    double read_seconds       = 0.0;
    double prepack_seconds    = 0.0;
    std::size_t weight_bytes  = 0;
    std::size_t kv_bytes      = 0;
    std::size_t free_vram     = 0;
    std::size_t total_vram    = 0;
};

class MuseGlimmerRunner {
public:
    MuseGlimmerRunner(const std::filesystem::path& artifact_path, const RunnerOptions& options);
    ~MuseGlimmerRunner();

    MuseGlimmerRunner(const MuseGlimmerRunner&)            = delete;
    MuseGlimmerRunner& operator=(const MuseGlimmerRunner&) = delete;

    const LoadReport& load_report() const noexcept;
    const RunnerOptions& options() const noexcept;
    // CUDA's current device belongs to the calling thread and starts at 0: every thread that runs
    // the model calls this first. Throws when the device cannot be made current.
    void bind_to_current_thread() const;

    // Dynamically switch prefill GEMM mode (0..6), CUDA-core split %, and dual-stream overlap.
    void set_prefill_mode(int gemm_tile_mode, int cuda_core_pct = 0, bool dual_stream = true);

    // Embedded resource strings from the v4 artifact (tokenizer.json, chat_template.jinja, etc.)
    const std::string& tokenizer_json() const noexcept;
    const std::string& chat_template() const noexcept;

    // Prefills `tokens` starting at `start_pos` (chunked by prefill_chunk).
    // Returns greedy argmax next token ID from the final position, or -1 if `is_cancelled` trips
    // at a chunk boundary (setting `*prefilled_out` to the completed token count when non-null).
    std::int32_t prefill(const std::vector<std::int32_t>& tokens, int start_pos = 0,
                         StepTiming* timing = nullptr,
                         const std::function<bool()>& is_cancelled = {},
                         int* prefilled_out                        = nullptr);

    // Breakthrough Persistent Multi-Slot In-VRAM Prefix KV Cache!
    // Matches longest exact prefix across live KV state and all VRAM prefix checkpoints, restores
    // KV + DFlash2 rings in <0.5 ms over HBM2 (0 bytes host RAM), and ONLY prefills the new delta!
    CachedPrefillResult prefill_cached(const std::vector<std::int32_t>& tokens,
                                       bool auto_checkpoint = true, StepTiming* timing = nullptr,
                                       const std::function<bool()>& is_cancelled = {});

    // Multimodal Vision + Prefix KV Cached Prefill: encodes images via the 50-layer Volta Vision
    // Tower (skipping Vision completely when all image tokens are already cached in VRAM!) and
    // scatters exact perception_emb_norm-ed embeddings at `<|patch|>` token positions.
    VisionPrefillResult prefill_multimodal_cached(const std::vector<std::int32_t>& tokens,
                                                  const std::vector<VisionImageInput>& images,
                                                  bool auto_checkpoint = true,
                                                  StepTiming* timing   = nullptr,
                                                  const std::function<bool()>& is_cancelled = {});

    // Returns true if the 50-layer Muse-Glimmer Vision Tower was loaded from the artifact.
    bool has_vision() const noexcept;
    VisionCacheStats vision_cache_stats() const noexcept;

    // Explicitly saves the current live KV + DFlash2 state into the VRAM prefix checkpoint pool.
    void save_prefix_checkpoint();
    void clear_prefix_cache();
    PrefixCacheStats prefix_cache_stats() const noexcept;

    // Runs one single-token decode step (T=1) at `pos`, returns greedy argmax token ID.
    std::int32_t decode_step(std::int32_t token_id, int pos, StepTiming* timing = nullptr);

    // Runs single-token decode step and copies full FP32 softcapped logits [202048] to host.
    std::vector<float> decode_step_logits(std::int32_t token_id, int pos);

    // Computes softcapped FP32 logits [202048] for the LAST token after prefill_cached/prefill.
    // (Used by non-greedy temperature/top-p/top-k sampling in ninfer-serve!)
    std::vector<float> last_token_logits();

    // Runs multi-token verification step (T=2..16) at `start_pos`, returns greedy argmax per token.
    std::vector<std::int32_t> verify_step(const std::vector<std::int32_t>& tokens, int start_pos,
                                          StepTiming* timing = nullptr);

    // Sets the full-layer decode page-screening budget (0 = dense) and drops captured graphs.
    void set_decode_page_budget(int pages, float radius_weight = 1.0f);

    // Ridge fill (experimental, prefill() only): see ninfer/ops/muse_ridge.h.
    void set_fmm(int budget, int pages, float cut, int local_tail, float var_gain = 1.0f);
    // Lab: full-attention layers that read exactly (bit i = layer 4i + 3).
    void set_fmm_exact_layers(unsigned mask); // budget 0 = exact attention
    void ridge_load(const std::string& path);
    void set_ridge(int split, int tail);
    void ridge_capture_begin(const std::vector<int>& splits);
    void ridge_capture_dump(const std::string& path); // writes the sums, then starts over

    // Returns true if the DFlash2 drafter was loaded from the artifact.
    bool has_dflash2() const noexcept;

    // Speculative greedy generation after `prefill(prompt_tokens, 0)` returned `first_token`.
    // Uses DFlash2 + optional N-gram context lookup with 100% lossless target verification!
    SpecDecodeStats generate_speculative(const std::vector<std::int32_t>& prompt_tokens,
                                         std::int32_t first_token, int max_new_tokens,
                                         const SpecDecodeOptions& spec_opts = {});

    // Streaming variant: invokes `on_token(tok_id)` for each newly committed token (after
    // `first_token`); return false from callback to stop early (e.g. EOS, stop string, cancel).
    SpecDecodeStats generate_speculative_stream(
        const std::vector<std::int32_t>& prompt_tokens, std::int32_t first_token,
        int max_new_tokens, const SpecDecodeOptions& spec_opts,
        const std::function<bool(std::int32_t)>& on_token);

    // Exact Lossless Speculative Sampling (Leviathan/Chen rejection sampling) for arbitrary
    // temperature > 0, top_k <= 32, top_p, min_p, and presence/frequency penalties!
    // Output distribution is 100% mathematically identical to autoregressive target sampling.
    SpecDecodeStats generate_speculative_sampled_stream(
        const std::vector<std::int32_t>& prompt_tokens, std::int32_t first_token,
        int max_new_tokens, const SpecDecodeOptions& spec_opts,
        const SpecSampleOptions& sample_opts, const std::function<bool(std::int32_t)>& on_token);

    // Runs forward for `tokens` starting at `start_pos` and copies FP32 logits for the LAST token
    // (or all tokens if `all_tokens=true`) to host vector.
    std::vector<float> forward_logits(const std::vector<std::int32_t>& tokens, int start_pos,
                                      bool all_tokens = false);

    // Computes mean negative log-likelihood (NLL) and perplexity over `tokens` (causal scoring).
    struct PplResult {
        double mean_nll   = 0.0;
        double perplexity = 0.0;
        std::size_t count = 0;
    };
    PplResult evaluate_perplexity(const std::vector<std::int32_t>& tokens);

    // Diagnostic: analyze exact Q/K geometry, intrinsic rank, attention sparsity, and exact NoPE
    // pruning / FMM bounds across all 13 full-attention NoPE layers on a real token sequence.
    void analyze_nope_layers(const std::vector<std::int32_t>& tokens);
    void analyze_mlp_layers(const std::vector<std::int32_t>& tokens);

    // -----------------------------------------------------------------------
    // Multi-Agent Continuous-Batching & CoW Multimodal Radix API (B = 1..8)
    // -----------------------------------------------------------------------
    int max_batch_slots() const noexcept;
    int kv_pool_tokens() const noexcept;
    int free_batch_slots() const noexcept;
    bool batch_slot_dflash_synced(int slot_id) const noexcept;

    // Allocates a free session slot, pins longest content-addressed CoW Radix prefix (0-copy Full
    // KV + <0.1 ms sliding restore), and encodes ONLY uncached images via Vision Tower (+ LRU cache).
    // Returns slot_id >= 0, or -1 if no slot or physical pages are currently available.
    int batch_open_slot(const std::vector<std::int32_t>& tokens,
                        const std::vector<VisionImageInput>& images, bool allow_prefix_reuse,
                        BatchSlotInfo& info_out);

    // Prefills up to `max_chunk_tokens` of `slot_id`'s remaining uncached prompt.
    // If an uncached image is needed for the next chunk, encodes ONE image into host RAM (setting
    // `*vision_ms_out` when non-null) and returns false so other sessions can decode in between.
    // If `is_cancelled` trips before or mid-chunk (every 13 layers on chunks > 4096 tokens),
    // leaves previously completed chunks intact, sets `*cancelled_out = true`, and returns false.
    // Returns true once the slot's full prompt is prefilled (setting `next_token_out` to greedy argmax).
    bool batch_prefill_chunk(int slot_id, int max_chunk_tokens, std::int32_t& next_token_out,
                             bool commit_prompt_prefix = true, double* vision_ms_out = nullptr,
                             const std::function<bool()>& is_cancelled = {},
                             bool* cancelled_out                       = nullptr);

    // Returns FP32 softcapped logits [202048] for the last prefilled token of `slot_id`.
    std::vector<float> batch_slot_last_logits(int slot_id);

    // Runs ONE batched decode pass for `B` active slots (`1 <= B <= max_batch_slots()`), reading
    // all 14.6 GiB NVFP4 weights ONCE on Volta Tensor Cores!
    // Uses fast GPU top-32 LM head when `need_full_logits[i] == false` (zero 800 KB D2H copy!).
    void batch_decode_step(const std::vector<int>& slot_ids,
                           const std::vector<std::int32_t>& input_tokens,
                           const std::vector<bool>& need_full_logits,
                           std::vector<BatchSlotStepResult>& results_out);

    // Runs ONE batched DFlash2 speculative round across `B` active slots (`1 <= B <= 4`, greedy or
    // sampled with `top_k <= 32`), verifying all `B * (draft_k + 1) <= 16` tokens in ONE target pass!
    void batch_dflash2_step(const std::vector<int>& slot_ids,
                            const std::vector<std::int32_t>& anchor_tokens, int draft_k,
                            const std::vector<SpecSampleOptions>& sample_opts,
                            std::vector<BatchDFlashResult>& results_out);

    // Commits a finished/cancelled slot's complete 64-tok pages to the CoW Radix tree + saves a
    // sliding boundary snapshot (if `commit_prefix`), unpins active page refs, and releases the slot!
    void batch_close_slot(int slot_id, bool commit_prefix);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::targets::muse_glimmer
