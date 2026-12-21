#include "targets/muse_glimmer/muse_glimmer_core.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::targets::muse_glimmer {
namespace {

using Clock = std::chrono::steady_clock;

TokenId sample_from_logits(std::vector<float>& logits, const ResolvedSamplingParameters& params,
                           const std::unordered_map<TokenId, int>& token_counts,
                           std::mt19937_64& rng) {
    const int vocab = static_cast<int>(logits.size());
    if (vocab == 0) { return MuseGlimmerConfig::kEosToken; }

    // Apply presence & frequency penalties
    if (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f) {
        for (const auto& [tok, cnt] : token_counts) {
            if (tok >= 0 && tok < vocab && cnt > 0) {
                logits[tok] -= params.presence_penalty + params.frequency_penalty * float(cnt);
            }
        }
    }

    // Greedy path
    if (params.temperature <= 0.0f) {
        return static_cast<TokenId>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    const float inv_t = 1.0f / params.temperature;
    const int k =
        (params.top_k > 0 && params.top_k < vocab) ? params.top_k : std::min(vocab, 256);

    // Select top-k candidates cleanly via partial_sort
    std::vector<int> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                     [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });

    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        const float p = std::exp(logits[idx[i]] * inv_t - max_l);
        probs[i]      = p;
        sum += p;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int i = 0; i < k; ++i) { probs[i] = static_cast<float>(probs[i] * inv_sum); }

    // Min-p & top-p truncation
    const float min_thresh = (params.min_p > 0.0f) ? (probs[0] * params.min_p) : 0.0f;
    double cum             = 0.0;
    int keep               = 0;
    for (int i = 0; i < k; ++i) {
        if (i > 0 && probs[i] < min_thresh) { break; }
        cum += probs[i];
        keep = i + 1;
        if (params.top_p < 1.0f && cum >= static_cast<double>(params.top_p)) { break; }
    }
    keep = std::max(1, keep);

    std::uniform_real_distribution<double> dist(0.0, cum);
    const double u = dist(rng);
    double acc     = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) { return static_cast<TokenId>(idx[i]); }
    }
    return static_cast<TokenId>(idx[keep - 1]);
}

TokenId sample_from_top32(const std::array<std::int32_t, 32>& ids,
                          const std::array<float, 32>& vals,
                          const ResolvedSamplingParameters& params, std::mt19937_64& rng) {
    if (params.temperature <= 0.0f) { return static_cast<TokenId>(ids[0]); }
    const int k       = (params.top_k > 0 && params.top_k <= 32) ? params.top_k : 20;
    const float inv_t = 1.0f / params.temperature;
    const float max_l = vals[0] * inv_t;
    std::array<float, 32> probs{};
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(vals[i] * inv_t - max_l);
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int i = 0; i < k; ++i) { probs[i] = static_cast<float>(probs[i] * inv_sum); }

    const float min_thresh = (params.min_p > 0.0f) ? (probs[0] * params.min_p) : 0.0f;
    double cum             = 0.0;
    int keep               = 0;
    for (int i = 0; i < k; ++i) {
        if (i > 0 && probs[i] < min_thresh) { break; }
        cum += probs[i];
        keep = i + 1;
        if (params.top_p < 1.0f && cum >= static_cast<double>(params.top_p)) { break; }
    }
    keep = std::max(1, keep);

    std::uniform_real_distribution<double> dist(0.0, cum);
    const double u = dist(rng);
    double acc     = 0.0;
    for (int i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) { return static_cast<TokenId>(ids[i]); }
    }
    return static_cast<TokenId>(ids[keep - 1]);
}

bool is_stop_token_id(TokenId tok, const StopPolicy& stop) {
    if (stop.include_model_defaults &&
        (tok == MuseGlimmerConfig::kEosToken || tok == MuseGlimmerConfig::kEotToken)) {
        return true;
    }
    return std::find(stop.token_ids.begin(), stop.token_ids.end(), tok) != stop.token_ids.end();
}

std::optional<std::string> match_stop_string(const std::string& content,
                                             const std::string& reasoning,
                                             const StopPolicy& stop) {
    for (const auto& ss : stop.strings) {
        if (ss.text.empty()) { continue; }
        const std::string& hay =
            (ss.channel == OutputChannel::Reasoning) ? reasoning : content;
        if (hay.size() >= ss.text.size() && hay.find(ss.text) != std::string::npos) {
            return ss.text;
        }
    }
    return std::nullopt;
}

} // namespace

struct MuseGlimmerCore::PendingRequest {
    MusePreparedPrompt prepared;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    runtime::ResolvedRequestOptions resolved;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point pending_deadline;
    Clock::time_point enqueue_time;
    OutputSink* sink = nullptr;
    CancellationView cancellation;
    std::promise<GenerationResult> promise;
};

MuseGlimmerCore::MuseGlimmerCore(MuseGlimmerInstance& instance) : instance_(instance) {
    use_batch_worker_ = (instance_.runner != nullptr && instance_.runner->max_batch_slots() > 1);
    if (use_batch_worker_) {
        worker_ = std::thread([this]() { worker_loop(); });
    }
}

MuseGlimmerCore::~MuseGlimmerCore() {
    if (use_batch_worker_) {
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_worker_ = true;
        }
        q_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }
}

MuseGlimmerCore::Submission MuseGlimmerCore::submit(
    MusePreparedPrompt prepared, PromptSummary prompt_summary, double prepare_seconds,
    runtime::ResolvedRequestOptions resolved, OutputConsumerMode consumer_mode,
    GenerationObservationOptions observation, std::chrono::steady_clock::time_point pending_deadline) {
    return Submission{
        .core             = this,
        .prepared         = std::move(prepared),
        .prompt_summary   = prompt_summary,
        .prepare_seconds  = prepare_seconds,
        .resolved         = std::move(resolved),
        .consumer_mode    = consumer_mode,
        .observation      = observation,
        .pending_deadline = pending_deadline,
    };
}

GenerationResult MuseGlimmerCore::Submission::wait(OutputSink* sink,
                                                   const CancellationView& cancellation) {
    const bool streaming = (consumer_mode == OutputConsumerMode::Streaming);
    if (streaming != (sink != nullptr)) {
        throw std::invalid_argument(
            "GenerationHandle wait sink does not match its submitted consumer mode");
    }
    if (core->use_batch_worker_) {
        return core->enqueue_and_wait_batched(std::move(prepared), prompt_summary, prepare_seconds,
                                              std::move(resolved), consumer_mode, observation,
                                              pending_deadline, sink, cancellation);
    }
    return core->execute_request_single(prepared, prompt_summary, prepare_seconds, resolved,
                                        consumer_mode, observation, sink, cancellation);
}

GenerationResult MuseGlimmerCore::enqueue_and_wait_batched(
    MusePreparedPrompt&& prepared, PromptSummary prompt_summary, double prepare_seconds,
    runtime::ResolvedRequestOptions&& resolved, OutputConsumerMode consumer_mode,
    GenerationObservationOptions observation, Clock::time_point pending_deadline, OutputSink* sink,
    const CancellationView& cancellation) {
    auto req              = std::make_shared<PendingRequest>();
    req->prepared         = std::move(prepared);
    req->prompt_summary   = prompt_summary;
    req->prepare_seconds  = prepare_seconds;
    req->resolved         = std::move(resolved);
    req->consumer_mode    = consumer_mode;
    req->observation      = observation;
    req->pending_deadline = pending_deadline;
    req->enqueue_time     = Clock::now();
    req->sink             = sink;
    req->cancellation     = cancellation;
    auto fut              = req->promise.get_future();

    {
        std::lock_guard<std::mutex> lk(q_mu_);
        pending_.push_back(std::move(req));
    }
    q_cv_.notify_one();
    return fut.get();
}

void MuseGlimmerCore::worker_loop() {
    auto& runner   = *instance_.runner;
    auto& frontend = *instance_.frontend;
    const int max_slots = runner.max_batch_slots();

    struct ActiveSession {
        std::shared_ptr<PendingRequest> req;
        int slot_id             = -1;
        int effective_max_new   = 0;
        int prompt_len          = 0;
        bool allow_cache        = true;
        bool prefill_done       = false;
        bool finished           = false;
        TokenId next_input_tok  = -1;
        Clock::time_point t_req0;
        Clock::time_point t_pf0;
        Clock::time_point t_gen0;
        double pf_total_ms      = 0.0;
        GenerationResult result;
        std::unique_ptr<MuseStreamDecoder> decoder;
        std::unordered_map<TokenId, int> token_counts;
        std::mt19937_64 rng;
        std::vector<OutputDelta> deltas;
    };

    std::vector<ActiveSession> active;
    active.reserve(static_cast<std::size_t>(max_slots));

    auto emit_token = [&](ActiveSession& s, TokenId tok) -> bool {
        if (s.req->cancellation.requested()) {
            s.result.finish_reason = FinishReason::Cancelled;
            s.finished             = true;
            return false;
        }
        s.result.generated_token_ids.push_back(tok);
        s.token_counts[tok]++;
        s.deltas.clear();
        const bool eos_hit = s.decoder->push_token(tok, s.deltas);
        if (s.req->sink != nullptr) {
            for (auto& d : s.deltas) { s.req->sink->publish(std::move(d)); }
            if (s.req->observation.live_timings) {
                s.req->sink->timing(GenerationTimingObservation{
                    .generated_tokens =
                        static_cast<std::uint32_t>(s.result.generated_token_ids.size()),
                    .prompt_elapsed_ns = static_cast<std::uint64_t>(s.pf_total_ms * 1.0e6),
                    .generation_elapsed_ns = static_cast<std::uint64_t>(
                        std::chrono::duration<double, std::nano>(Clock::now() - s.t_gen0).count()),
                });
            }
        }
        if (eos_hit || is_stop_token_id(tok, s.req->resolved.stop)) {
            s.result.finish_reason = FinishReason::StopToken;
            s.finished             = true;
            return false;
        }
        if (!s.req->resolved.stop.strings.empty()) {
            if (auto m = match_stop_string(s.decoder->content(), s.decoder->reasoning(),
                                           s.req->resolved.stop)) {
                s.result.matched_stop_string = std::move(m);
                s.result.finish_reason       = FinishReason::StopString;
                s.finished                   = true;
                return false;
            }
        }
        if (static_cast<int>(s.result.generated_token_ids.size()) >= s.effective_max_new) {
            const int max_new      = static_cast<int>(s.req->resolved.execution.requested_output_tokens);
            s.result.finish_reason = (s.effective_max_new < max_new) ? FinishReason::ContextCapacity
                                                                     : FinishReason::OutputLimit;
            s.finished             = true;
            return false;
        }
        return true;
    };

    auto finalize_session = [&](ActiveSession& s) {
        if (s.decoder != nullptr) {
            s.deltas.clear();
            s.decoder->finish(s.deltas);
            if (s.req->sink != nullptr) {
                for (auto& d : s.deltas) { s.req->sink->publish(std::move(d)); }
            }
            s.result.content         = s.decoder->content();
            s.result.reasoning       = s.decoder->reasoning();
            s.result.tool_calls      = s.decoder->tool_calls();
            s.result.tool_call_parse = s.decoder->tool_call_diagnostics();
            s.result.reasoning_tokens = s.decoder->reasoning_tokens();
        }
        if (s.slot_id >= 0) {
            runner.batch_close_slot(s.slot_id, s.allow_cache);
            s.slot_id = -1;
        }
        const auto now = Clock::now();
        if (s.prefill_done) {
            const double gen_sec                 = std::chrono::duration<double>(now - s.t_gen0).count();
            s.result.timings.decode_seconds      = gen_sec;
            s.result.timings.generation_wall_seconds = gen_sec;
        }
        s.result.timings.total_seconds =
            s.req->prepare_seconds + std::chrono::duration<double>(now - s.t_req0).count();
        if (s.result.generated_token_ids.size() > 1) {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.committed_decode_tokens +=
                static_cast<std::uint64_t>(s.result.generated_token_ids.size() - 1);
        }
        s.req->promise.set_value(std::move(s.result));
    };

    while (true) {
        // 1. Wait when completely idle
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            if (active.empty() && pending_.empty()) {
                q_cv_.wait(lk, [&]() { return stop_worker_ || !pending_.empty(); });
                if (stop_worker_ && pending_.empty()) { break; }
            }
        }

        // 2. Admit pending requests into free slots (up to max_slots <= 8)
        while (static_cast<int>(active.size()) < max_slots) {
            std::shared_ptr<PendingRequest> req;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (pending_.empty()) { break; }
                req = pending_.front();
                pending_.pop_front();
            }
            if (req->cancellation.requested()) {
                GenerationResult r;
                r.prompt                     = req->prompt_summary;
                r.timings.prepare_seconds    = req->prepare_seconds;
                r.finish_reason              = FinishReason::Cancelled;
                r.timings.total_seconds      = req->prepare_seconds;
                req->promise.set_value(std::move(r));
                continue;
            }
            try {
                const bool allow_cache =
                    req->resolved.execution.allow_prefix_reuse && req->prepared.allow_prefix_identity;
                BatchSlotInfo info;
                const int sid = runner.batch_open_slot(req->prepared.token_ids, req->prepared.images,
                                                       allow_cache, info);
                if (sid < 0) {
                    // Pool temporarily full -> put back at front and let active slots progress!
                    std::lock_guard<std::mutex> lk(q_mu_);
                    pending_.push_front(std::move(req));
                    break;
                }

                ActiveSession s;
                s.req        = std::move(req);
                s.slot_id    = sid;
                s.allow_cache = allow_cache;
                s.prompt_len = static_cast<int>(s.req->prepared.token_ids.size());
                const int max_new =
                    static_cast<int>(s.req->resolved.execution.requested_output_tokens);
                const int avail_ctx =
                    std::max(0, static_cast<int>(instance_.capacity) - s.prompt_len);
                s.effective_max_new = std::min(max_new, avail_ctx);
                s.t_req0            = s.req->enqueue_time;
                s.t_pf0             = Clock::now();
                s.result.prompt     = s.req->prompt_summary;
                s.result.timings.prepare_seconds    = s.req->prepare_seconds;
                s.result.timings.vision_seconds     = info.vision_ms / 1000.0;
                s.result.thinking.configured_budget = s.req->resolved.execution.thinking.budget;
                if (!s.req->prepared.images.empty()) { s.result.prompt.has_media = true; }
                s.result.reused_prompt_tokens = static_cast<std::uint32_t>(info.cached_tokens);
                s.result.prefix_reuse_path =
                    (info.cached_tokens == 0) ? PrefixReusePath::Root
                                              : PrefixReusePath::SharedStablePrefix;
                s.decoder = std::make_unique<MuseStreamDecoder>(
                    frontend, s.req->resolved.output.raw, s.req->prepared.starts_in_content);
                const auto seed = s.req->resolved.execution.sampling.seed;
                s.rng.seed(seed != 0 ? seed : (0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(sid)));

                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.reused_prompt_tokens += static_cast<std::uint64_t>(info.cached_tokens);
                    stats_.last_selected_frontier_tokens =
                        static_cast<std::uint32_t>(info.cached_tokens);
                    if (info.cached_tokens == 0) {
                        stats_.root_selections++;
                    } else {
                        stats_.shared_stable_prefix_selections++;
                        stats_.state_restores++;
                        stats_.actual_context_transfer_seconds += info.restore_ms / 1000.0;
                    }
                }
                if (s.req->sink != nullptr) {
                    s.req->sink->start(GenerationStart{
                        .prompt               = s.req->prompt_summary,
                        .reused_prompt_tokens = s.result.reused_prompt_tokens,
                    });
                }
                active.push_back(std::move(s));
            } catch (...) {
                req->promise.set_exception(std::current_exception());
            }
        }

        if (active.empty()) { continue; }

        // 3. Interleaved Chunked Prefill:
        //    - When multiple newly-admitted sessions only need short prefills (<= 512 uncached toks),
        //      drain them together so an entire B=2..8 agent burst enters full Batched DFlash2 on step 1!
        //    - For long prefills (> 512 uncached toks), interleave 1 chunk (4K) per decode round so
        //      live streaming decode latency stays ultra-low!
        for (int pf_pass = 0; pf_pass < max_slots * 4; ++pf_pass) {
            bool has_decoding = false;
            int pf_idx        = -1;
            for (int i = 0; i < static_cast<int>(active.size()); ++i) {
                if (active[i].prefill_done && !active[i].finished) { has_decoding = true; }
                if (!active[i].prefill_done && !active[i].finished && pf_idx < 0) { pf_idx = i; }
            }
            if (pf_idx < 0) { break; }
            auto& s            = active[pf_idx];
            const int uncached = s.prompt_len - static_cast<int>(s.result.reused_prompt_tokens);
            const bool is_short_pf = (uncached <= 512);
            if (pf_pass > 0 && !is_short_pf) { break; }
            if (s.req->cancellation.requested()) {
                s.result.finish_reason = FinishReason::Cancelled;
                s.finished             = true;
                continue;
            }
            try {
                const int slice = has_decoding ? 4096 : runner.options().prefill_chunk;
                std::int32_t first_greedy = -1;
                const bool done =
                    runner.batch_prefill_chunk(s.slot_id, slice, first_greedy, s.allow_cache);
                if (done) {
                    const auto now = Clock::now();
                    s.pf_total_ms =
                        std::chrono::duration<double, std::milli>(now - s.t_pf0).count();
                    s.result.timings.prefill_seconds     = s.pf_total_ms / 1000.0;
                    s.result.timings.prompt_wall_seconds = s.pf_total_ms / 1000.0;
                    s.result.timings.first_token_seconds = s.pf_total_ms / 1000.0;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        stats_.computed_prefill_tokens += static_cast<std::uint64_t>(
                            std::max(0, s.prompt_len -
                                            static_cast<int>(s.result.reused_prompt_tokens)));
                    }
                    if (s.req->sink != nullptr && s.req->observation.prompt_progress) {
                        s.req->sink->progress(PromptProgress{
                            .total_prompt_tokens     = s.req->prompt_summary.prompt_tokens,
                            .reused_prompt_tokens    = s.result.reused_prompt_tokens,
                            .processed_prompt_tokens = s.req->prompt_summary.prompt_tokens,
                            .elapsed_ns = static_cast<std::uint64_t>(s.pf_total_ms * 1.0e6),
                        });
                    }
                    s.prefill_done = true;
                    s.t_gen0       = Clock::now();
                    if (s.effective_max_new <= 0) {
                        const int avail_ctx =
                            std::max(0, static_cast<int>(instance_.capacity) - s.prompt_len);
                        s.result.finish_reason = (avail_ctx <= 0) ? FinishReason::ContextCapacity
                                                                  : FinishReason::OutputLimit;
                        s.finished             = true;
                    } else {
                        const auto& samp  = s.req->resolved.execution.sampling;
                        const bool greedy = (samp.temperature <= 0.0f &&
                                             samp.presence_penalty == 0.0f &&
                                             samp.frequency_penalty == 0.0f);
                        TokenId first_tok = first_greedy;
                        if (!greedy) {
                            auto logits = runner.batch_slot_last_logits(s.slot_id);
                            first_tok   = sample_from_logits(logits, samp, s.token_counts, s.rng);
                        }
                        s.next_input_tok = first_tok;
                        emit_token(s, first_tok);
                    }
                }
            } catch (...) {
                if (s.slot_id >= 0) {
                    runner.batch_close_slot(s.slot_id, false);
                    s.slot_id = -1;
                }
                s.req->promise.set_exception(std::current_exception());
                active.erase(active.begin() + pf_idx);
                continue;
            }
            if (!is_short_pf) { break; }
        }

        // 4. Batched Decode / Batched DFlash2 across ALL ready decoding sessions simultaneously!
        std::vector<int> dec_indices;
        for (int i = 0; i < static_cast<int>(active.size()); ++i) {
            if (active[i].finished) { continue; }
            if (active[i].req->cancellation.requested()) {
                active[i].result.finish_reason = FinishReason::Cancelled;
                active[i].finished             = true;
                continue;
            }
            if (active[i].prefill_done) { dec_indices.push_back(i); }
        }

        if (!dec_indices.empty()) {
            const int B = static_cast<int>(dec_indices.size());
            // Check if all B ready sessions qualify for 1-Pass Batched DFlash2 (B <= 8, tot_T <= 16!)
            bool can_dflash = runner.has_dflash2() && (B <= 8);
            if (can_dflash) {
                for (int idx : dec_indices) {
                    const auto& s    = active[idx];
                    const auto& samp = s.req->resolved.execution.sampling;
                    const int rem    = s.effective_max_new -
                                       static_cast<int>(s.result.generated_token_ids.size());
                    if (!runner.batch_slot_dflash_synced(s.slot_id) || samp.top_k > 32 || rem < 2) {
                        can_dflash = false;
                        break;
                    }
                }
            }

            if (can_dflash) {
                std::vector<int> sids(B);
                std::vector<std::int32_t> anchors(B);
                std::vector<SpecSampleOptions> sopts(B);
                const int cfg_k = (instance_.options.speculative.draft_tokens > 0)
                                      ? static_cast<int>(instance_.options.speculative.draft_tokens)
                                      : 7;
                for (int i = 0; i < B; ++i) {
                    auto& s          = active[dec_indices[i]];
                    const auto& samp = s.req->resolved.execution.sampling;
                    sids[i]          = s.slot_id;
                    anchors[i]       = s.next_input_tok;
                    sopts[i].temperature       = samp.temperature;
                    sopts[i].top_k             = (samp.top_k > 0) ? samp.top_k : 20;
                    sopts[i].top_p             = samp.top_p;
                    sopts[i].min_p             = samp.min_p;
                    sopts[i].presence_penalty  = samp.presence_penalty;
                    sopts[i].frequency_penalty = samp.frequency_penalty;
                    sopts[i].seed              = s.rng();
                }
                std::vector<BatchDFlashResult> df_res;
                runner.batch_dflash2_step(sids, anchors, cfg_k, sopts, df_res);

                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.decode_rounds++;
                    stats_.decode_row_rounds += static_cast<std::uint64_t>(B);
                }
                for (int i = 0; i < B; ++i) {
                    auto& s  = active[dec_indices[i]];
                    auto& dr = df_res[i];
                    s.result.speculative.backend = SpeculativeBackend::DFlash2;
                    s.result.speculative.enabled = true;
                    s.result.speculative.draft_window = static_cast<std::uint32_t>(dr.drafted);
                    s.result.speculative.rounds++;
                    s.result.speculative.drafted_tokens += static_cast<std::uint64_t>(dr.drafted);
                    s.result.speculative.accepted_tokens += static_cast<std::uint64_t>(dr.accepted);
                    for (std::int32_t tok : dr.accepted_tokens) {
                        s.next_input_tok = tok;
                        if (!emit_token(s, tok)) { break; }
                    }
                }
            } else {
                // Batched Paged Decode (B = 1..8 sessions in ONE shared 14.6 GiB weight read!)
                std::vector<int> sids(B);
                std::vector<std::int32_t> inputs(B);
                std::vector<bool> need_full(B, false);
                for (int i = 0; i < B; ++i) {
                    auto& s          = active[dec_indices[i]];
                    const auto& samp = s.req->resolved.execution.sampling;
                    sids[i]          = s.slot_id;
                    inputs[i]        = s.next_input_tok;
                    const bool need_f = (samp.presence_penalty != 0.0f ||
                                         samp.frequency_penalty != 0.0f ||
                                         (samp.temperature > 0.0f && samp.top_k > 32));
                    need_full[i] = need_f;
                }
                std::vector<BatchSlotStepResult> step_res;
                runner.batch_decode_step(sids, inputs, need_full, step_res);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stats_.decode_rounds++;
                    stats_.decode_row_rounds += static_cast<std::uint64_t>(B);
                }
                for (int i = 0; i < B; ++i) {
                    auto& s          = active[dec_indices[i]];
                    const auto& samp = s.req->resolved.execution.sampling;
                    auto& sr         = step_res[i];
                    TokenId next_tok = sr.argmax_token;
                    if (need_full[i]) {
                        next_tok = sample_from_logits(sr.full_logits, samp, s.token_counts, s.rng);
                    } else if (samp.temperature > 0.0f) {
                        next_tok = sample_from_top32(sr.top32_ids, sr.top32_vals, samp, s.rng);
                    }
                    s.next_input_tok = next_tok;
                    emit_token(s, next_tok);
                }
            }
        }

        // 5. Reap finished / cancelled sessions immediately and release slots + CoW Radix pages!
        for (int i = static_cast<int>(active.size()) - 1; i >= 0; --i) {
            if (active[i].finished) {
                finalize_session(active[i]);
                active.erase(active.begin() + i);
            }
        }
    }
}

GenerationResult MuseGlimmerCore::execute_request_single(
    const MusePreparedPrompt& prepared, const PromptSummary& prompt_summary, double prepare_seconds,
    const runtime::ResolvedRequestOptions& resolved, OutputConsumerMode consumer_mode,
    const GenerationObservationOptions& observation, OutputSink* sink,
    const CancellationView& cancellation) {
    (void)consumer_mode;
    std::lock_guard<std::mutex> lock(mu_);
    auto& runner   = *instance_.runner;
    auto& frontend = *instance_.frontend;

    const auto t_req0 = Clock::now();
    GenerationResult result;
    result.prompt                     = prompt_summary;
    result.timings.prepare_seconds    = prepare_seconds;
    result.thinking.configured_budget = resolved.execution.thinking.budget;

    const int max_new = static_cast<int>(resolved.execution.requested_output_tokens);
    const int prompt_len = static_cast<int>(prepared.token_ids.size());
    const int avail_ctx =
        std::max(0, static_cast<int>(instance_.capacity) - prompt_len);
    const int effective_max_new = std::min(max_new, avail_ctx);

    if (cancellation.requested()) {
        result.finish_reason = FinishReason::Cancelled;
        result.timings.total_seconds =
            prepare_seconds + std::chrono::duration<double>(Clock::now() - t_req0).count();
        return result;
    }

    // 1. Prefill using Persistent Multi-Slot In-VRAM Prefix KV Cache (+ 50-layer Volta Vision Tower)!
    const bool allow_cache =
        resolved.execution.allow_prefix_reuse && prepared.allow_prefix_identity;
    CachedPrefillResult pf;
    if (!prepared.images.empty()) {
        VisionPrefillResult vpf =
            runner.prefill_multimodal_cached(prepared.token_ids, prepared.images, allow_cache);
        pf                            = vpf;
        result.timings.vision_seconds = vpf.vision_ms / 1000.0;
        result.prompt.has_media       = true;
    } else if (allow_cache) {
        pf = runner.prefill_cached(prepared.token_ids, /*auto_checkpoint=*/true);
    } else {
        const auto tp0      = Clock::now();
        pf.next_token       = runner.prefill(prepared.token_ids, 0);
        pf.cached_tokens    = 0;
        pf.prefilled_tokens = prompt_len;
        pf.prefill_ms       = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        pf.total_ms         = pf.prefill_ms;
    }

    result.reused_prompt_tokens = static_cast<std::uint32_t>(pf.cached_tokens);
    result.prefix_reuse_path =
        (pf.cached_tokens == 0)
            ? PrefixReusePath::Root
            : ((pf.restore_ms > 0.0) ? PrefixReusePath::SharedStablePrefix
                                     : PrefixReusePath::PrivateEndpoint);
    result.timings.prefill_seconds     = pf.total_ms / 1000.0;
    result.timings.prompt_wall_seconds = pf.total_ms / 1000.0;
    result.timings.first_token_seconds = pf.total_ms / 1000.0;

    stats_.computed_prefill_tokens += static_cast<std::uint64_t>(pf.prefilled_tokens);
    stats_.reused_prompt_tokens += static_cast<std::uint64_t>(pf.cached_tokens);
    stats_.last_selected_frontier_tokens = static_cast<std::uint32_t>(pf.cached_tokens);
    if (pf.cached_tokens == 0) {
        stats_.root_selections++;
    } else if (pf.restore_ms > 0.0) {
        stats_.shared_stable_prefix_selections++;
        stats_.state_restores++;
        stats_.actual_context_transfer_seconds += pf.restore_ms / 1000.0;
    } else {
        stats_.private_endpoint_selections++;
    }

    if (sink != nullptr) {
        sink->start(GenerationStart{
            .prompt               = prompt_summary,
            .reused_prompt_tokens = result.reused_prompt_tokens,
        });
        if (observation.prompt_progress) {
            sink->progress(PromptProgress{
                .total_prompt_tokens     = prompt_summary.prompt_tokens,
                .reused_prompt_tokens    = result.reused_prompt_tokens,
                .processed_prompt_tokens = prompt_summary.prompt_tokens,
                .elapsed_ns              = static_cast<std::uint64_t>(pf.total_ms * 1.0e6),
            });
        }
    }

    if (effective_max_new <= 0) {
        result.finish_reason = (avail_ctx <= 0) ? FinishReason::ContextCapacity : FinishReason::OutputLimit;
        result.timings.total_seconds =
            prepare_seconds + std::chrono::duration<double>(Clock::now() - t_req0).count();
        return result;
    }

    // 2. Decode loop (Greedy Volta DFlash2+Lookup OR full Temperature/Top-P/Top-K Sampling!)
    const auto& samp = resolved.execution.sampling;
    const bool greedy = (samp.temperature <= 0.0f && samp.presence_penalty == 0.0f &&
                         samp.frequency_penalty == 0.0f);

    MuseStreamDecoder decoder(frontend, resolved.output.raw, prepared.starts_in_content);
    std::vector<OutputDelta> deltas;
    std::unordered_map<TokenId, int> token_counts;
    std::mt19937_64 rng(samp.seed != 0 ? samp.seed : 0x9e3779b97f4a7c15ULL);

    TokenId first_tok = pf.next_token;
    if (!greedy) {
        auto logits = runner.last_token_logits();
        first_tok   = sample_from_logits(logits, samp, token_counts, rng);
    }

    const auto t_gen0 = Clock::now();
    bool stopped      = false;
    auto handle_token = [&](TokenId tok) -> bool {
        if (cancellation.requested()) {
            result.finish_reason = FinishReason::Cancelled;
            stopped              = true;
            return false;
        }
        result.generated_token_ids.push_back(tok);
        token_counts[tok]++;
        deltas.clear();
        const bool eos_hit = decoder.push_token(tok, deltas);
        if (sink != nullptr) {
            for (auto& d : deltas) { sink->publish(std::move(d)); }
            if (observation.live_timings) {
                sink->timing(GenerationTimingObservation{
                    .generated_tokens  = static_cast<std::uint32_t>(result.generated_token_ids.size()),
                    .prompt_elapsed_ns = static_cast<std::uint64_t>(pf.total_ms * 1.0e6),
                    .generation_elapsed_ns = static_cast<std::uint64_t>(
                        std::chrono::duration<double, std::nano>(Clock::now() - t_gen0).count()),
                });
            }
        }
        if (eos_hit || is_stop_token_id(tok, resolved.stop)) {
            result.finish_reason = FinishReason::StopToken;
            stopped              = true;
            return false;
        }
        if (!resolved.stop.strings.empty()) {
            if (auto m = match_stop_string(decoder.content(), decoder.reasoning(), resolved.stop)) {
                result.matched_stop_string = std::move(m);
                result.finish_reason       = FinishReason::StopString;
                stopped                    = true;
                return false;
            }
        }
        return true;
    };

    if (handle_token(first_tok) && effective_max_new > 1) {
        if (runner.has_dflash2() && (samp.top_k <= 32)) {
            SpecDecodeOptions sopt;
            sopt.draft_k =
                (instance_.options.speculative.draft_tokens > 0)
                    ? static_cast<int>(instance_.options.speculative.draft_tokens)
                    : 7;
            sopt.enable_lookup = true;
            sopt.stop_on_eos   = resolved.stop.include_model_defaults;
            if (instance_.options.speculative.ngram_min_match > 0) {
                sopt.lookup_min_match =
                    static_cast<int>(instance_.options.speculative.ngram_min_match);
            }
            SpecSampleOptions ssamp;
            ssamp.temperature       = samp.temperature;
            ssamp.top_k             = (samp.top_k > 0) ? samp.top_k : 20;
            ssamp.top_p             = samp.top_p;
            ssamp.min_p             = samp.min_p;
            ssamp.presence_penalty  = samp.presence_penalty;
            ssamp.frequency_penalty = samp.frequency_penalty;
            ssamp.seed              = samp.seed != 0 ? (samp.seed ^ 0x2545f4914f6cdd1dULL) : rng();

            auto sst = runner.generate_speculative_sampled_stream(
                prepared.token_ids, first_tok, effective_max_new, sopt, ssamp, handle_token);
            result.speculative.backend         = SpeculativeBackend::DFlash2;
            result.speculative.enabled         = true;
            result.speculative.draft_window    = static_cast<std::uint32_t>(sopt.draft_k);
            result.speculative.rounds          = static_cast<std::uint64_t>(sst.rounds);
            result.speculative.drafted_tokens  = static_cast<std::uint64_t>(sst.total_drafted);
            result.speculative.accepted_tokens = static_cast<std::uint64_t>(sst.total_accepted);
            stats_.decode_rounds += static_cast<std::uint64_t>(sst.rounds);
            stats_.decode_row_rounds += static_cast<std::uint64_t>(sst.rounds);
        } else if (greedy) {
            TokenId cur = first_tok;
            int pos     = prompt_len;
            for (int step = 1; step < effective_max_new; ++step) {
                cur = runner.decode_step(cur, pos++);
                stats_.decode_rounds++;
                stats_.decode_row_rounds++;
                if (!handle_token(cur)) { break; }
            }
        } else {
            TokenId cur = first_tok;
            int pos     = prompt_len;
            for (int step = 1; step < effective_max_new; ++step) {
                auto logits = runner.decode_step_logits(cur, pos++);
                cur         = sample_from_logits(logits, samp, token_counts, rng);
                stats_.decode_rounds++;
                stats_.decode_row_rounds++;
                if (!handle_token(cur)) { break; }
            }
        }
    }

    deltas.clear();
    decoder.finish(deltas);
    if (sink != nullptr) {
        for (auto& d : deltas) { sink->publish(std::move(d)); }
    }

    if (!stopped) {
        result.finish_reason = (effective_max_new < max_new) ? FinishReason::ContextCapacity
                                                             : FinishReason::OutputLimit;
    }

    // Save end-of-turn checkpoint so multi-turn chats hit 100% of history in VRAM!
    if (allow_cache && (prompt_len + static_cast<int>(result.generated_token_ids.size())) >= 64) {
        runner.save_prefix_checkpoint();
    }

    const double gen_sec = std::chrono::duration<double>(Clock::now() - t_gen0).count();
    result.content                         = decoder.content();
    result.reasoning                       = decoder.reasoning();
    result.tool_calls                      = decoder.tool_calls();
    result.tool_call_parse                 = decoder.tool_call_diagnostics();
    result.reasoning_tokens                = decoder.reasoning_tokens();
    result.timings.decode_seconds          = gen_sec;
    result.timings.generation_wall_seconds = gen_sec;
    result.timings.total_seconds =
        prepare_seconds + std::chrono::duration<double>(Clock::now() - t_req0).count();
    if (result.generated_token_ids.size() > 1) {
        stats_.committed_decode_tokens +=
            static_cast<std::uint64_t>(result.generated_token_ids.size() - 1);
    }
    return result;
}

std::vector<float> MuseGlimmerCore::score_tokens(std::vector<TokenId> tokens,
                                                 std::uint32_t first_target) {
    std::lock_guard<std::mutex> lock(mu_);
    auto& runner        = *instance_.runner;
    const std::size_t n = tokens.size();
    std::vector<TokenId> input(tokens.begin(), tokens.end() - 1);
    auto all_logits = runner.forward_logits(input, 0, /*all_tokens=*/true);

    const std::size_t V = static_cast<std::size_t>(MuseGlimmerConfig::kVocabSize);
    std::vector<float> logprobs;
    logprobs.reserve(n - first_target);
    for (std::size_t pos = first_target; pos < n; ++pos) {
        const float* row = all_logits.data() + (pos - 1) * V;
        float m          = row[0];
        for (std::size_t v = 1; v < V; ++v) { m = std::max(m, row[v]); }
        double sum = 0.0;
        for (std::size_t v = 0; v < V; ++v) { sum += std::exp(double(row[v] - m)); }
        const int target = tokens[pos];
        const double lp  = double(row[target] - m) - std::log(sum);
        logprobs.push_back(static_cast<float>(lp));
    }
    return logprobs;
}

MemorySummary MuseGlimmerCore::memory_summary() const {
    const auto& rep = instance_.runner->load_report();
    const auto cs   = instance_.runner->prefix_cache_stats();
    MemorySummary ms;
    ms.device                  = instance_.options.device;
    ms.max_context             = instance_.capacity;
    ms.kv_capacity_mode        = instance_.options.kv_capacity.mode;
    ms.kv_capacity             = instance_.capacity;
    ms.kv_cache                = (instance_.runner->options().kv_type ==
                                  ops::muse_glimmer::KvCacheDType::FP16)
                                     ? KvCacheStorage::BFloat16
                                     : KvCacheStorage::Int8Group64;
    ms.weights.capacity_bytes  = rep.weight_bytes;
    ms.weights.used_bytes      = rep.weight_bytes;
    ms.weights.peak_used_bytes = rep.weight_bytes;
    ms.sequence.capacity_bytes = rep.kv_bytes + cs.budget_bytes;
    ms.sequence.used_bytes     = rep.kv_bytes + cs.used_vram_bytes;
    ms.sequence.peak_used_bytes = rep.kv_bytes + cs.used_vram_bytes;
    ms.kv_payload_bytes        = rep.kv_bytes;
    ms.available_after_startup_bytes = rep.free_vram;
    // Zero host RAM leaked!
    ms.host_kv_capacity_bytes = 0;
    ms.host_kv_occupied_bytes = 0;
    return ms;
}

RuntimeStats MuseGlimmerCore::runtime_stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    RuntimeStats out                = stats_;
    const auto cs                   = instance_.runner->prefix_cache_stats();
    out.device_state_occupied_slots = static_cast<std::uint32_t>(cs.slots);
    out.host_kv_occupied_bytes      = 0;
    return out;
}

} // namespace ninfer::targets::muse_glimmer
