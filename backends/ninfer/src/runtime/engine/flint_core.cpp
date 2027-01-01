#include "runtime/engine/flint_core.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/pinned_memory.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/flint/kv_format.h"
#include "models/kv_storage_name.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/mtp_adaptive.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/bad_words_rewind.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/session_slots.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/worker_fault.h"
#include "runtime/engine/worker_recovery.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

} // namespace

bool is_flint_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    try {
        const artifact::Reader reader(path);
        return models::flint::is_flint(reader);
    } catch (const std::exception&) { return false; }
}

ConstructedFlint construct_flint(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Flint sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    if (options.enable_vision) { throw std::invalid_argument("Flint has no vision tower"); }
    // Flint's release has no draft head: a speculative round verifies what a context lookup or
    // a standalone DSpine drafter (--spec dspine --draft-model) proposes.
    const SpeculativeOptions& speculative = options.speculative;
    const bool dspine = speculative.backend == SpeculativeBackend::DSpine;
    if (speculative.backend != SpeculativeBackend::None && !dspine) {
        throw std::invalid_argument("Flint drafts with a DSpine drafter (--spec dspine "
                                    "--draft-model) or by context lookup (--lookup-ngram)");
    }
    // A context lookup's drafts a round, apart from the drafter's: a verification takes at most
    // eight rows, the anchor and seven drafts.
    const std::uint32_t lookup_drafts = runtime::lookup_round_width(
        speculative, 7, SpeculativeOptions::kAutomaticLookupDraftTokens, "Flint");
    if (dspine && (speculative.draft_tokens == 0 || speculative.draft_tokens > 7)) {
        throw std::invalid_argument("Flint verifies 1 to 7 drafts a round (--draft-tokens)");
    }
    if (!dspine && speculative.draft_tokens != 0) {
        throw std::invalid_argument("Flint: --draft-tokens sizes a DSpine drafter's rounds; a "
                                    "context lookup's take --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dspine) ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.proposal_head != ProposalHead::Auto && !dspine) ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument("Flint has no --adaptive-mtp, n-gram copy proposals or "
                                    "archive, --mtp-attention-window or proposal head, and "
                                    "--draft-min-p only with --spec dspine");
    }
    const models::flint::KvFormat flint_kv = models::flint::kv_format(options.kv_cache);
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("Flint has no mapped misses, tail skip, prefill buffers or "
                                    "adaptive expert cache (Qwen3.8-Flash-Next options)");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 ||
         (!hybrid.routing_profile.empty() && !hot) || !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk), except "
                                    "a profile for --expert-placement hot");
    }
    if (hot && !options.tensor_parallel) {
        throw std::invalid_argument("--expert-placement needs --tensor-parallel");
    }
    check_expert_route_bias(options);
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Flint runs on one device, or divides its routed experts over "
                                    "several with --tensor-parallel");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    inspect.complete();
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    models::flint::LoadOptions load{.artifact          = options.artifact_path,
                                    .experts_per_token = hybrid.experts_per_token,
                                    .experts           = options.expert_residency,
                                    .expert_host_bytes = options.hybrid_experts.host_bytes,
                                    .expert_locked_bytes = options.hybrid_experts.locked_bytes,
                                    .expert_pinning = {hybrid.routing_profile, options.expert_cache_bytes}};
    if (dspine) { load.dspine = speculative.draft_model; }
    // Expert parallelism: the routed experts divided over the devices, everything else on the
    // first. Without --tensor-split each device takes a share of its speed that fits beside what
    // it holds.
    if (options.tensor_parallel) {
        load.expert_split = options.tensor_split;
        if (load.expert_split.empty()) {
            load.expert_split = models::flint::default_expert_split(
                reader, rank_free_bytes(device), rank_copy_bandwidth(device), load.dspine);
        }
        if (hot) {
            const auto config = models::flint::parse_text_config(
                reader.directory().component("text").config);
            const std::vector<std::size_t> widths(config.moe_layers(),
                                                  std::size_t(config.num_experts));
            load.expert_counts =
                models::placement_profile(hybrid.routing_profile, reader.artifact_id(), "flint",
                                          widths, reader.directory().expert_counts);
        }
    }
    auto model = models::flint::load_model(reader, load, device, &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<FlintInstance>(FlintInstance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path = options.chat_template_path,
                                 .architecture       = models::Architecture::Flint,
                                 .vision_enabled     = false,
                                 .max_context        = options.max_context}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::flint::ExecutorOptions executor;
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context   = options.max_context;
    executor.sequences     = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs   = resolve_cuda_graphs(options, !model->expert_banks().empty());
    executor.draft_tokens  = dspine ? speculative.draft_tokens : 0;
    executor.lookup_tokens = lookup_drafts;
    executor.dspine        = dspine;
    executor.expert_cache_bytes = options.expert_cache_bytes;
    executor.expert_dma_share   = hybrid.dma_share;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_route_bias  = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};
    executor.expert_map         = hybrid.map;
    executor.kv_cache           = options.kv_cache;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    // The full-attention blocks carry no rotation and the sliding ones never rotate a distance past
    // their window, so no position takes scaling.
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("Flint takes no rotation scaling: its full-attention blocks "
                                    "have no rotary positions");
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Flint: --max-context %u is past the %u positions it was trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().artifact_id, "flint",
                                   widths, model->info().expert_counts);
    }
    // Causal scoring keeps no context between requests.
    executor.checkpoints   = options.context_cache.enabled &&
                           options.purpose == EnginePurpose::Generation;
    // Prompt chunks of 2048 tokens whatever was requested: the routed
    // experts' matrix kernel fills its widest tile only at wide chunks, and larger chunks grow the
    // sliding-window rings (window + chunk). Where the device cache lacks experts, host and disk
    // experts' prompt steps are spans of several chunks run block by block (Executor::prompt_step),
    // each chunk computing the bits it would alone. A device without room for that chunk's
    // workspace takes the widest of 1024 and 512 that fits. Where the sequences' growing
    // full-attention caches do not all reach max_context even at the narrowest chunk, they share
    // the room there is (ExecutorOptions::share_context), as Qwen3.8-Flash-Next's sequences share
    // their sparse-attention KV: a request waits for the rows of its prompt and output. Drafts the
    // Engine chose go first (Engine::construct). A KV page pool (--kv-page-budget) takes the place
    // of the growing caches, and its budget is the room.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (executor.share_context = false;; executor.share_context = true) {
        for (const std::uint32_t chunk : {2048u, 1024u, 512u}) {
            executor.prefill_chunk = chunk;
            try {
                instance->executor =
                    std::make_unique<models::flint::Executor>(*model, device, executor);
                break;
            } catch (const models::flint::InsufficientMemory& error) {
                if (chunk != 512) { continue; }
                if (executor.share_context || chosen_drafts || executor.sequences < 2 ||
                    model->expert_banks().empty() || executor.expert_cache_bytes ||
                    executor.kv_page_budget_bytes) {
                    throw;
                }
                unshared = error.what();
            }
        }
        if (instance->executor) { break; }
    }
    device.synchronize();
    program.complete();
    {
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    const std::string spans =
        instance->executor->prompt_step() > executor.prefill_chunk
            ? " block by block in spans of " + std::to_string(instance->executor->prompt_step()) +
                  " tokens"
            : std::string();
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "Flint: %u sequence(s), prompt chunks of %u tokens%s, %s KV %.0f MiB%s, "
                       "workspace %.0f MiB",
                       executor.sequences, executor.prefill_chunk, spans.c_str(),
                       flint_kv.quantized() || flint_kv.sealed()
                           ? models::kv_storage_name(options.kv_cache)
                           : "F16",
                       double(instance->executor->memory().kv_bytes) / 1048576.0,
                       instance->executor->memory().kv_grows
                           ? " at most, growing with the sequences beside an elastic expert cache"
                           : "",
                       double(instance->executor->memory().workspace_bytes) / 1048576.0);
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Flint: %u sequences of %u positions do not fit (%s); they share the "
                           "full-attention caches of %u positions, and a request waits for the "
                           "rows of its prompt and output",
                           executor.sequences, executor.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (model->expert_parallel()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Flint: expert parallelism, routed experts by device %s%s",
            models::describe_expert_owners(model->expert_owners(), load.expert_counts).c_str(),
            hot ? " a block, the most routed first" : "");
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto memory = instance->executor->memory().experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "Flint: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk ? "artifact files"
            : model->expert_file_bytes() > 0                 ? "pinned host memory and artifact files"
                                                             : "pinned host memory",
            double(memory.cache_bytes) / 1048576, memory.cache_slots, memory.banks,
            double(memory.bank_bytes) / 1048576, double(memory.metadata_bytes) / 1048576,
            double(memory.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "Flint: missing experts %s; cache seeded %s",
            cpu.empty() ? "copied to the GPU"
                        : ("split between copies and " + cpu +
                           (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                              .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from the model profile"
                                                                      : "from --expert-profile")
                                    : "by the first requests");
    }
    instance->record_profile = hybrid.record_profile;
    if (lookup_drafts != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Flint: context-lookup speculative decoding, %u-token match, up to %u "
                           "drafts a round",
                           speculative.lookup_ngram, lookup_drafts);
    }
    if (dspine) {
        const auto& drafter = *model->dspine();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Flint: DSpine drafter %s, up to %u drafts a round%s, ring of %u "
                           "positions; weights %.0f MiB, ring, table and workspace %.0f MiB",
                           drafter.name().c_str(), speculative.draft_tokens,
                           lookup_drafts != 0 ? " where no context lookup matches" : "",
                           models::dspine::ring_capacity(drafter.config(), options.max_context),
                           double(drafter.device_bytes()) / 1048576.0,
                           double(instance->executor->memory().drafter_bytes) / 1048576.0);
    }
    ConstructedFlint out;
    const auto& stats              = model->storage_stats();
    out.load.architecture          = std::string(models::architecture_name(models::Architecture::Flint));
    out.load.model_name            = model->info().name;
    out.load.prefill_signature     = "flint";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds         = seconds(start, Clock::now());
    out.load.upload_seconds       = stats.upload_seconds;
    out.load.artifact_bytes_read  = stats.read_bytes;
    out.load.host_to_device_bytes = stats.h2d_bytes;
    out.load.peak_staging_bytes   = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes  = stats.pinned_bytes;
    out.load.device_object_count  = stats.device_object_count;
    out.load.host_object_count    = stats.host_object_count;
    out.load.rope                 = rope.summary;
    const auto& config                = model->config();
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = config.vocab_size;
    out.model_metadata.embedding_size = config.hidden_size;
    out.model_metadata.native_context = config.max_position_embeddings;
    std::set<std::string> tensor_formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (tensor == nullptr) { continue; }
        std::uint64_t elements = 1;
        for (const auto dimension : tensor->shape) { elements *= dimension; }
        out.model_metadata.parameters += elements;
        out.model_metadata.weight_bytes += tensor->bytes;
        tensor_formats.emplace(tensor->format);
    }
    for (const auto& format : tensor_formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
