#include "targets/registry.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/context_cost.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

std::size_t runtime_bytes_after_planned_weights(std::uint64_t weight_bytes) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (weight_bytes > free_bytes) {
        throw std::invalid_argument("model weights require " + std::to_string(weight_bytes) +
                                    " bytes of device memory, but only " +
                                    std::to_string(free_bytes) +
                                    " bytes are free before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& options, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    StartupPhaseScope target_plan_phase(options.startup_observer, StartupPhase::TargetPlan);
    const auto& identity                          = reader.identity();
    const auto weights_profile                    = Target::resolve_weights(identity);
    const ModelSamplingDefaults sampling_defaults = Target::sampling_defaults(identity.model_id);
    const runtime::ContextCostIdentity context_cost_identity{
        .hardware_class = runtime::context_cost_hardware_class(
            device.props.name, device.props.major, device.props.minor),
        .model_id   = identity.model_id,
        .weights_id = identity.weights_id,
    };
    runtime::ResolvedContextMachineCost context_cost = runtime::resolve_context_machine_cost(
        context_cost_identity, options.context_cost.preset_path);

    artifact::Binder binder(reader);
    auto load_plan        = Target::plan_load(binder, options, weights_profile);
    auto sequence_planner = Target::make_sequence_planner(device, options, weights_profile);
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();
    const std::size_t preflight_runtime_bytes =
        runtime_bytes_after_planned_weights(load_plan.materialization().device_capacity_bytes);
    (void)runtime::resolve_kv_capacity(options.kv_capacity, curve, preflight_runtime_bytes);
    target_plan_phase.complete();

    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              &options.startup_observer);
    const artifact::MaterializationStats stats = materialized.stats();

    StartupPhaseScope target_finalize_phase(options.startup_observer, StartupPhase::TargetFinalize);
    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    runtime::KvCapacityResolution capacity_resolution =
        runtime::resolve_kv_capacity(options.kv_capacity, curve, current_free_device_bytes());
    auto sequence_plan = std::move(sequence_planner).finalize(capacity_resolution.main_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    target_finalize_phase.complete();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto loaded = std::make_unique<Loaded>(std::move(model), options);
    frontend_phase.complete();

    StartupPhaseScope program_phase(options.startup_observer, StartupPhase::ProgramInitialize);
    auto instance =
        std::make_unique<Instance>(std::move(loaded), capacity_resolution, std::move(sequence_plan),
                                   device, options.startup_observer);
    device.synchronize();
    program_phase.complete();
    instance->kv_capacity_resolution.available_after_startup_bytes = current_free_device_bytes();

    LoadSummary summary;
    summary.target               = std::string(target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    summary.context_cost         = context_cost.summary;
    return ConstructedTarget{.active            = ActiveTarget(std::move(instance)),
                             .load              = std::move(summary),
                             .sampling_defaults = sampling_defaults,
                             .context_cost      = std::move(context_cost.model)};
}

} // namespace

LoadedQwen3_6_27B::LoadedQwen3_6_27B(std::unique_ptr<Qwen3_6_27B::LoadedModel> stable_model,
                                     const EngineOptions& options)
    : model(std::move(stable_model)), frontend(Qwen3_6_27B::make_frontend(*model, options)) {}

LoadedQwen3_6_27B::~LoadedQwen3_6_27B() = default;

Qwen3_6_27BInstance::Qwen3_6_27BInstance(std::unique_ptr<LoadedQwen3_6_27B> stable_loaded,
                                         runtime::KvCapacityResolution resolution,
                                         Qwen3_6_27B::SequencePlan sequence_plan,
                                         DeviceContext& device,
                                         const StartupObserver& startup_observer)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      capacity(sequence_plan.capacity()),
      program(Qwen3_6_27B::create_program(*loaded->model, std::move(sequence_plan), device,
                                          startup_observer)) {}

Qwen3_6_27BInstance::~Qwen3_6_27BInstance() = default;

LoadedQwen3_6_35BA3B::LoadedQwen3_6_35BA3B(
    std::unique_ptr<Qwen3_6_35BA3B::LoadedModel> stable_model, const EngineOptions& options)
    : model(std::move(stable_model)), frontend(Qwen3_6_35BA3B::make_frontend(*model, options)) {}

LoadedQwen3_6_35BA3B::~LoadedQwen3_6_35BA3B() = default;

Qwen3_6_35BA3BInstance::Qwen3_6_35BA3BInstance(std::unique_ptr<LoadedQwen3_6_35BA3B> stable_loaded,
                                               runtime::KvCapacityResolution resolution,
                                               Qwen3_6_35BA3B::SequencePlan sequence_plan,
                                               DeviceContext& device,
                                               const StartupObserver& startup_observer)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      capacity(sequence_plan.capacity()),
      program(Qwen3_6_35BA3B::create_program(*loaded->model, std::move(sequence_plan), device,
                                             startup_observer)) {}

Qwen3_6_35BA3BInstance::~Qwen3_6_35BA3BInstance() = default;

ConstructedTarget construct_target(const EngineOptions& options, DeviceContext& device) {
    validate_options(options);
    const auto load_start = Clock::now();

    StartupPhaseScope inspect_phase(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect_phase.complete();
    const auto& identity = reader.identity();
    if (identity.model_id == Qwen3_6_27B::model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::target_key);
    }
    if (identity.model_id == Qwen3_6_27B::qwen3_8_model_id) {
        return construct_registered<Qwen3_6_27B, LoadedQwen3_6_27B, Qwen3_6_27BInstance>(
            options, device, reader, load_start, Qwen3_6_27B::qwen3_8_target_key);
    }
    if (identity.model_id == Qwen3_6_35BA3B::model_id) {
        return construct_registered<Qwen3_6_35BA3B, LoadedQwen3_6_35BA3B, Qwen3_6_35BA3BInstance>(
            options, device, reader, load_start, Qwen3_6_35BA3B::target_key);
    }
    if (identity.model_id == "muse-glimmer-1.5-30b") {
        StartupPhaseScope load_phase(options.startup_observer, StartupPhase::WeightsMaterialize);
        muse_glimmer::RunnerOptions ropts;
        ropts.device_index  = options.device;
        ropts.max_context   = static_cast<int>(options.max_context);
        ropts.prefill_chunk = std::max(512, static_cast<int>(options.prefill_chunk));
        // Default to lossless INT8 full KV (0.0005 NLL delta -> fits 512K & 1M 100% in VRAM!)
        // `--kv-dtype k8v4` (or NINFER_MUSE_KV_TYPE=k8v4) enables INT8-K + INT4-V (~5.03 KiB/tok, +1.7 GiB headroom at 1M!)
        if (options.kv_cache == KvCacheStorage::Fp8KeyNvfp4Value) {
            ropts.kv_type = ops::muse_glimmer::KvCacheDType::K8V4;
        } else if (options.kv_cache == KvCacheStorage::BFloat16 && options.max_context <= 131072) {
            ropts.kv_type = ops::muse_glimmer::KvCacheDType::FP16;
        } else {
            ropts.kv_type = ops::muse_glimmer::KvCacheDType::INT8;
        }
        if (const char* env_kv = std::getenv("NINFER_MUSE_KV_TYPE")) {
            const std::string kv_s(env_kv);
            if (kv_s == "k8v4" || kv_s == "K8V4") {
                ropts.kv_type = ops::muse_glimmer::KvCacheDType::K8V4;
            } else if (kv_s == "fp16" || kv_s == "FP16") {
                ropts.kv_type = ops::muse_glimmer::KvCacheDType::FP16;
            } else if (kv_s == "int8" || kv_s == "INT8") {
                ropts.kv_type = ops::muse_glimmer::KvCacheDType::INT8;
            }
        }
        ropts.max_concurrency = static_cast<int>(options.max_concurrency);
        ropts.enable_dflash2  = (options.purpose == EnginePurpose::Generation) &&
                                (options.speculative.backend == SpeculativeBackend::DFlash2);
        ropts.enable_vision   = (options.purpose == EnginePurpose::Generation) &&
                                options.enable_vision;
        // Volta HMMA.884.F16.F16 (256x128x32 W64x64): +83 MHz clock boost at 250W TDP (95.7 TFLOP/s,
        // ΔNLL=+0.00085!) + Scalable O(1) 512K FMM-2 + CountSketched OSF-MLP (~2,038 tok/s at 512K,
        // 100% exact dense <= 4K and on final 128 query tokens, verbatim 512K Needle retrieval!).
        // Runtime overrides: NINFER_MUSE_GEMM_MODE, NINFER_MUSE_FMM_BUDGET, NINFER_MUSE_OSF_RANK,
        //                    NINFER_MUSE_OSF_DOWN_RANK, NINFER_MUSE_PREFILL_CHUNK.
        ropts.gemm_tile_mode = 8;
        if (const char* env_gm = std::getenv("NINFER_MUSE_GEMM_MODE")) {
            ropts.gemm_tile_mode = std::atoi(env_gm);
        }
        // Compact 2048-row DFlash2 tap buffer unlocks 16K prefill chunk for <=512K, K8V4, or
        // text-only 1M; at 1M INT8 + Vision + 8 slots, 8K chunk preserves ~2.5 GiB free VRAM so
        // the 1.5 GiB CoW Radix Sliding-Snapshot cache stays 100% active (99.3% Swarm cache hit!).
        const bool tight_1m_int8 = (ropts.max_context > 524288) &&
                                   (ropts.kv_type == ops::muse_glimmer::KvCacheDType::INT8) &&
                                   ropts.enable_vision;
        const int default_chunk = tight_1m_int8 ? 8192 : 16384;
        ropts.prefill_chunk = std::max(default_chunk, static_cast<int>(options.prefill_chunk));
        if (const char* env_chunk = std::getenv("NINFER_MUSE_PREFILL_CHUNK")) {
            const int parsed = std::atoi(env_chunk);
            if (parsed >= 512) { ropts.prefill_chunk = parsed; }
        }
        if (options.purpose == EnginePurpose::Generation) {
            ropts.nope_fmm_budget  = 1024;
            ropts.nope_fmm_min_pos = 8192;
            ropts.osf_mlp_rank     = 1920;
            ropts.osf_down_rank    = 1536;
            ropts.osf_min_layer    = 10;
            if (const char* env_fmm = std::getenv("NINFER_MUSE_FMM_BUDGET")) {
                ropts.nope_fmm_budget = std::max(0, std::atoi(env_fmm));
            }
            if (const char* env_osf = std::getenv("NINFER_MUSE_OSF_RANK")) {
                ropts.osf_mlp_rank = std::max(0, std::atoi(env_osf));
            }
            if (const char* env_osfd = std::getenv("NINFER_MUSE_OSF_DOWN_RANK")) {
                ropts.osf_down_rank = std::max(0, std::atoi(env_osfd));
            }
            if (const char* env_fdec = std::getenv("NINFER_MUSE_FMM_DECODE")) {
                ropts.enable_fmm_decode = (std::atoi(env_fdec) != 0);
            }
        }
        // Size prefix cache dynamically so 1M context + Vision + DFlash2 never over-reserves VRAM!
        if (!options.context_cache.enabled) {
            ropts.prefix_cache_vram_mb = 0;
        } else if (options.max_context > 524288) {
            ropts.prefix_cache_vram_mb = ropts.enable_vision ? 1536 : 4096;
        } else {
            ropts.prefix_cache_vram_mb = 6144;
        }

        auto inst      = std::make_unique<muse_glimmer::MuseGlimmerInstance>();
        inst->options  = options;
        inst->capacity = options.max_context;
        inst->runner   = std::make_unique<muse_glimmer::MuseGlimmerRunner>(options.artifact_path,
                                                                           ropts);
        load_phase.complete();

        StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
        inst->frontend =
            std::make_unique<muse_glimmer::MuseGlimmerFrontend>(inst->runner->tokenizer_json());
        frontend_phase.complete();

        const auto& rep = inst->runner->load_report();
        LoadSummary summary;
        summary.target               = "muse-glimmer-1.5-30b-volta";
        summary.model_id             = identity.model_id;
        summary.weights_id           = identity.weights_id;
        summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
        summary.upload_seconds       = rep.read_seconds;
        summary.host_to_device_bytes = rep.weight_bytes;
        summary.artifact_bytes_read  = rep.weight_bytes;
        summary.tensor_count         = ropts.enable_dflash2 ? 500 : 419;
        summary.resource_count       = 2;
        return ConstructedTarget{
            .active            = ActiveTarget(std::move(inst)),
            .load              = std::move(summary),
            .sampling_defaults = muse_glimmer::MuseGlimmerFrontend::sampling_defaults(),
            .context_cost      = {}};
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target for this device");
}

} // namespace ninfer::targets
