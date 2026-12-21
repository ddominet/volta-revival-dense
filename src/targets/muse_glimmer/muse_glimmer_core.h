#pragma once

#include "ninfer/types.h"
#include "runtime/contract/types.h"
#include "targets/muse_glimmer/muse_glimmer_engine.h"
#include "targets/muse_glimmer/muse_glimmer_frontend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ninfer::targets::muse_glimmer {

struct MuseGlimmerInstance {
    std::unique_ptr<MuseGlimmerRunner> runner;
    std::unique_ptr<MuseGlimmerFrontend> frontend;
    std::uint32_t capacity = 0;
    EngineOptions options;
};

class MuseGlimmerCore {
public:
    struct PendingRequest;

    struct Submission {
        MuseGlimmerCore* core = nullptr;
        MusePreparedPrompt prepared;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        runtime::ResolvedRequestOptions resolved;
        OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
        GenerationObservationOptions observation;
        std::chrono::steady_clock::time_point pending_deadline;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation);
    };

    explicit MuseGlimmerCore(MuseGlimmerInstance& instance);
    ~MuseGlimmerCore();

    MuseGlimmerCore(const MuseGlimmerCore&)            = delete;
    MuseGlimmerCore& operator=(const MuseGlimmerCore&) = delete;

    Submission submit(MusePreparedPrompt prepared, PromptSummary prompt_summary,
                      double prepare_seconds, runtime::ResolvedRequestOptions resolved,
                      OutputConsumerMode consumer_mode, GenerationObservationOptions observation,
                      std::chrono::steady_clock::time_point pending_deadline);

    std::vector<float> score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target);

    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const noexcept { return instance_.runner != nullptr; }
    void reset_memory_peaks() noexcept {}

private:
    GenerationResult execute_request_single(const MusePreparedPrompt& prepared,
                                            const PromptSummary& prompt_summary,
                                            double prepare_seconds,
                                            const runtime::ResolvedRequestOptions& resolved,
                                            OutputConsumerMode consumer_mode,
                                            const GenerationObservationOptions& observation,
                                            OutputSink* sink, const CancellationView& cancellation);

    GenerationResult enqueue_and_wait_batched(MusePreparedPrompt&& prepared,
                                              PromptSummary prompt_summary, double prepare_seconds,
                                              runtime::ResolvedRequestOptions&& resolved,
                                              OutputConsumerMode consumer_mode,
                                              GenerationObservationOptions observation,
                                              std::chrono::steady_clock::time_point pending_deadline,
                                              OutputSink* sink,
                                              const CancellationView& cancellation);

    void worker_loop();

    MuseGlimmerInstance& instance_;
    mutable std::mutex mu_;
    RuntimeStats stats_;
    // Live lane counts published by the batch worker for /status and the throughput log. Atomics so
    // a reader never waits on mu_, which the single-slot path holds for a whole request.
    std::atomic<std::uint32_t> live_running_{0};
    std::atomic<std::uint32_t> live_prefilling_{0};
    std::atomic<std::uint32_t> live_decoding_{0};

    // Continuous-batching scheduler state (active when max_batch_slots() > 1)
    bool use_batch_worker_ = false;
    bool stop_worker_      = false;
    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<PendingRequest>> pending_;
    std::thread worker_;
};

} // namespace ninfer::targets::muse_glimmer
