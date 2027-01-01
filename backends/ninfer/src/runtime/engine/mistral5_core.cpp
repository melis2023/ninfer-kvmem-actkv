#include "runtime/engine/mistral5_core.h"

#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/weight_values.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <set>
#include <string_view>

namespace ninfer::runtime {
namespace {

// The target layers' rows for a --kv-dtype (models/mistral5/kv_rows.h). The engine stores int8,
// mxfp8 and bf16p as the exact E4M3 rows and f16 as BF16 rows (engine.cpp).
models::mistral5::KvForm kv_form(KvCacheStorage storage) {
    using models::mistral5::KvForm;
    switch (storage) {
    case KvCacheStorage::BFloat16: return KvForm::Bf16;
    case KvCacheStorage::Fp8E4M3Row256: return KvForm::Exact;
    case KvCacheStorage::Fp8KeyNvfp4Value: return KvForm::K8v4;
    case KvCacheStorage::Nvfp4Group16: return KvForm::Nvfp4;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return KvForm::Rk8v4;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return KvForm::Rk4v4;
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8: return KvForm::Rk4v4E8;
    case KvCacheStorage::RotatedE8RootKeyInt4Value: return KvForm::Rk2v4E8;
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2: return KvForm::Index;
    default: break;
    }
    throw std::invalid_argument(
        "Mistral 5's caches: --kv-dtype fp8 (the default), bf16, f16, bf16p, int8, mxfp8, k8v4, "
        "nvfp4, rk8v4, rk4v4, rk4v4-e8, rk2v4-e8, sk4v4, sk4v2 or sk2v2");
}

} // namespace

bool is_mistral5_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    try {
        return models::mistral5::is_mistral5(artifact::Reader(path));
    } catch (const std::exception&) { return false; }
}

ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device) {
    using namespace models::mistral5;
    const auto start   = std::chrono::steady_clock::now();
    const auto& hybrid = options.hybrid_experts;
    const auto& spec   = options.speculative;
    const bool mtp     = spec.backend == SpeculativeBackend::Mtp;
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("Mistral 5 sizes its own prefill steps; "
                                    "--prefill-stall-budget-ms applies to Qwen3.5-family models");
    }
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("Mistral 5 runs on one GPU, or divides its routed experts "
                                    "over several with --tensor-parallel");
    }
    if (options.tensor_parallel && (hybrid.dma_share || hybrid.cpu_threads != 0)) {
        throw std::invalid_argument("--tensor-parallel divides Mistral 5's experts over the "
                                    "devices, every device holding or copying its own (no "
                                    "--expert-dma-share or --expert-cpu-threads)");
    }
    const bool hot = options.expert_placement == ExpertPlacement::Hot;
    if (hot && (!options.tensor_parallel || options.expert_residency != ExpertResidency::Device)) {
        throw std::invalid_argument("--expert-placement hot deals Mistral 5's experts over the "
                                    "devices of --tensor-parallel with --expert-residency device");
    }
    if (options.enable_vision && options.vision_residency == VisionResidency::Cpu) {
        throw std::invalid_argument("Mistral 5's image encoder runs on the GPU: "
                                    "--vision-residency resident or overlay");
    }
    if ((!mtp && (spec.backend != SpeculativeBackend::None || spec.draft_tokens != 0)) ||
        (mtp && (spec.draft_tokens == 0 || spec.draft_tokens > 3)) ||
        (!mtp && spec.mtp_policy != MtpDraftPolicy::Fixed) || spec.mtp_attention_window.value_or(0) ||
        (!mtp && spec.ngram_draft_tokens) || spec.ngram_archive_bytes || spec.draft_confidence ||
        spec.draft_experts || !spec.draft_model.empty() ||
        (!mtp && spec.proposal_head == ProposalHead::Optimized)) {
        throw std::invalid_argument(
            "Mistral 5 runs with context lookup or up to three MTP drafts");
    }
    const float floor = spec.draft_min_p.value_or(0.0F);
    if (!(floor >= 0.0F && floor <= 1.0F) || (!mtp && floor > 0.0F)) {
        throw std::invalid_argument(
            "Mistral 5 requires --spec mtp for --draft-min-p in [0,1]");
    }
    if (mtp && spec.ngram_draft_tokens) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 uses MTP. For copy proposals, use --lookup-ngram. "
                           "This model ignores --ngram-draft-tokens.");
    }
    if (!options.max_context || options.max_context > context || options.rope_yarn ||
        options.rope_yarn_factor > 1 || options.rope_scaling_factor > 1) {
        throw std::invalid_argument("Mistral 5 uses NoPE with 1 to 1048576 positions");
    }
    const models::mistral5::KvForm form = kv_form(options.kv_cache);
    if (hybrid.mapped_misses || hybrid.tail_skip_rank || hybrid.prefill_buffers ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument(
            "Mistral 5 runs without mapped misses, prefill buffers or an adaptive cache");
    }
    if (hybrid.experts_per_token.value_or(1) > std::uint32_t(most_selected)) {
        throw std::invalid_argument("Mistral 5 routes 1 to 16 experts a token");
    }
    check_expert_route_bias(options);
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads || !hybrid.record_profile.empty() ||
         (!hybrid.routing_profile.empty() && !hot))) {
        throw std::invalid_argument("Expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk), except "
                                    "a profile for --expert-placement hot");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    inspect.complete();
    const auto& proposal = reader.directory().component("text").proposal;
    const bool draft_head =
        proposal && !proposal->indexed && spec.proposal_head != ProposalHead::Full;
    if (spec.proposal_head == ProposalHead::Optimized && !draft_head) {
        throw std::invalid_argument("--lm-head-draft: the artifact stores no draft head over the "
                                    "whole vocabulary");
    }
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    const bool stream_vision =
        options.enable_vision && options.vision_residency == VisionResidency::Overlay;
    const bool host_embedding = options.embedding_residency == EmbeddingResidency::Host;
    // Expert parallelism with the experts on the devices: each device's share, by --tensor-split
    // or by speed within its free memory, and with a hot placement the routing profile that deals
    // each layer's experts by their routes.
    std::vector<double> split;
    models::ExpertRouteCounts counts;
    if (options.tensor_parallel && options.expert_residency == ExpertResidency::Device) {
        split = options.tensor_split;
        if (split.empty()) {
            split = models::default_expert_split(
                reader,
                [&](std::string_view name) {
                    if (name.starts_with("vision/")) { return options.enable_vision && !stream_vision; }
                    if (name.starts_with("mtp/")) { return mtp; }
                    return name.starts_with("text/") &&
                           !(host_embedding && name == "text/tok_embeddings/weight");
                },
                [](std::string_view name) {
                    return name.ends_with("/experts/w1") || name.ends_with("/experts/w2");
                },
                rank_free_bytes(device), rank_copy_bandwidth(device));
        }
        if (hot) {
            const std::string layout =
                reader.directory().component("text").config.at("hybrid_layer_pattern");
            const auto layers = std::size_t(std::count(layout.begin(), layout.end(), 'E'));
            const std::vector<std::size_t> widths(layers, experts);
            counts = models::placement_profile(hybrid.routing_profile, reader.artifact_id(),
                                               "mistral5", widths,
                                               reader.directory().expert_counts);
        }
    }
    auto model = load(reader, options.artifact_path, options.expert_residency, hybrid.host_bytes,
                      hybrid.locked_bytes, mtp, draft_head, options.enable_vision, stream_vision,
                      host_embedding, device, &options.startup_observer, split, counts);
    device.synchronize();
    materialize.complete();
    // --lora: the adapters' directions for the executor, and what the frontend resolves a
    // request's `lora` scales and cache identity from.
    std::optional<models::mistral5::LoadedLora> lora;
    std::shared_ptr<const models::qwen3_5::Steering> steering;
    if (!options.lora_adapters.empty()) {
        lora.emplace(models::mistral5::load_lora(options.lora_adapters, *model));
        steering = std::make_shared<const models::qwen3_5::Steering>(lora->steering);
    }
    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const auto cells =
        options.enable_vision
            ? std::min(
                  {3025U, options.max_context,
                   options.vision_max_merged_tokens ? options.vision_max_merged_tokens : 3025U})
            : 0U;
    StartupPhaseScope front(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Mistral5Instance>(Mistral5Instance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::Mistral5,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = cells,
                                 .steering                 = steering}),
        .executor           = nullptr,
        .capacity           = options.max_context,
        .free_after_weights = free_bytes(),
        .record_profile     = hybrid.record_profile});
    front.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    Options run;
    run.max_context   = options.max_context;
    run.kv_form       = form;
    run.sealed_kv     = options.kv_cache;
    run.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    run.image_cells   = cells;
    run.sequences     = options.max_concurrency;
    run.mtp_tokens    = spec.draft_tokens;
    run.lookup_tokens = lookup_round_width(spec, 7, SpeculativeOptions::kAutomaticLookupDraftTokens,
                                           "Mistral 5");
    run.trail_rows = verification_rows(run.sequences, std::max(run.lookup_tokens, run.mtp_tokens));
    run.checkpoints = options.context_cache.enabled && options.purpose == EnginePurpose::Generation;
    run.image_blocks = options.context_cache.host_cache_sharing.value();
    run.cuda_graphs = resolve_cuda_graphs(options, !model->banks.empty());
    run.experts_per_token = hybrid.experts_per_token.value_or(0);
    run.holds = options.structured_output;
    run.expert_cache_bytes = options.expert_cache_bytes;
    run.expert_dma_share   = hybrid.dma_share;
    run.expert_cpu_threads = hybrid.cpu_threads;
    run.disk               = {hybrid.mirror, hybrid.direct};
    run.expert_map         = hybrid.map;
    run.expert_parallel    = options.tensor_parallel;
    run.expert_split       = options.tensor_split;
    run.embeddings = models::qwen3_5::VisionEmbeddings(instance->frontend.vision_embedding_cache(),
                                                       options);
    run.expert_route_bias  = hybrid.route_bias;
    run.expert_route_bias_prompts = hybrid.route_bias_prompts;
    run.fast_prefill              = options.fast_prefill;
    if (lora) {
        run.lora = std::make_shared<const models::mistral5::Lora>(std::move(lora->edits));
        instance->default_lora =
            models::qwen3_5::resolve_lora_scales(lora->steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(lora->steering, instance->default_lora);
    }
    if (!model->banks.empty()) {
        const std::vector<std::size_t> widths(model->banks.size(), experts);
        run.profile = models::expert_profile(hybrid.routing_profile, reader.artifact_id(),
                                             "mistral5", widths, reader.directory().expert_counts);
    }
    // A prompt takes chunks of up to 8192 tokens, so each expert multiplies four times the rows of a
    // 2048-token chunk a launch, and every expert placement computes the same bits. Beside an elastic
    // cache of host or disk experts, a chunk wider than 2048 tokens borrows its workspace from the
    // cache while it runs. RTX 5090, host experts, no drafts, a 64,000-token prompt: the first token
    // after 5.79 instead of 6.77 s. --prefill-chunk takes up to 8192.
    const auto ceiling = std::min({8192U, options.prefill_chunk ? options.prefill_chunk : 8192U,
                                   std::max(256U, options.max_context)});
    // Where the sequences' growing caches do not all reach max_context even at the narrowest
    // chunk, they share the room there is (Options::share_context), as Qwen3.8-Flash-Next's
    // sequences share their sparse-attention KV: a request waits for the rows of its prompt and
    // output. Drafts the Engine chose go first (Engine::construct). A KV page pool
    // (--kv-page-budget) takes the place of the growing caches, and its budget is the room.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (run.share_context = false;; run.share_context = true) {
        for (auto chunk = ceiling;; chunk = std::max(256U, chunk / 2)) {
            run.prefill_chunk = chunk;
            try {
                instance->executor = std::make_unique<Executor>(*model, device, run);
                break;
            } catch (const DeviceMemoryExhausted& error) {
                if (chunk > 256) { continue; }
                if (run.share_context || chosen_drafts || run.sequences < 2 ||
                    model->banks.empty() || options.expert_cache_bytes ||
                    options.kv_page_budget_mib) {
                    throw;
                }
                unshared = error.what();
                break;
            }
        }
        if (instance->executor) { break; }
    }
    program.complete();
    StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
    instance->executor->warm_up();
    device.synchronize();
    warm.complete();
    instance->free_after_startup = free_bytes();
    const auto memory            = instance->executor->memory();
    const auto step              = instance->executor->prompt_step();
    const std::string spans =
        step > run.prefill_chunk ? " layer by layer in spans of " + std::to_string(step) : "";
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Mistral 5, %u sequences, %u prompt rows%s, %.0f MiB state%s, %.0f MiB expert cache",
        run.sequences, run.prefill_chunk, spans.c_str(), double(memory.kv_bytes) / 1048576,
        memory.kv_grows ? " at most, growing with the sequences beside an elastic expert cache" : "",
        double(memory.experts.cache_bytes) / 1048576);
    if (run.trail_rows) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 verification trail, %u rows shared across slots, %.1f MiB",
                           run.trail_rows, double(memory.trail_bytes) / 1048576);
    }
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Mistral 5: %u sequences of %u positions do not fit (%s); they share "
                           "the attention caches of %u positions, and a request waits for the rows "
                           "of its prompt and output",
                           run.sequences, run.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (const auto& stored = model->storage_stats(); stored.files_bytes > 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: host experts %.0f MiB pinned, %.0f MiB outside the pinned block%s",
                           double(stored.pinned_or_files_bytes) / 1048576,
                           double(stored.files_bytes) / 1048576,
                           pinned_block_end_note(stored).c_str());
    }
    if (memory.vision_window_bytes) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: image encoder blocks in pinned memory (%.0f MiB), "
                           "streamed through a %.0f MiB window",
                           double(memory.vision_pinned_bytes) / 1048576,
                           double(memory.vision_window_bytes) / 1048576);
    }
    if (const auto& lora = instance->executor->options().lora) {
        for (std::uint32_t id = 0; id < lora->adapters; ++id) {
            std::size_t directions = 0, sites = 0;
            for (const auto& layer : lora->sites) {
                for (const models::mistral5::LoraSite& site : layer) {
                    const auto count = std::size_t(std::count(
                        lora->owners.begin() + site.first,
                        lora->owners.begin() + site.first + site.count, std::int32_t(id)));
                    directions += count;
                    sites += count != 0 ? 1 : 0;
                }
            }
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Mistral 5: LoRA adapter %u removes %zu directions at %zu sites, "
                               "scale %g unless a request chooses",
                               id, directions, sites, double(instance->default_lora[id]));
        }
    }
    if (const auto ranges = instance->executor->expert_ranges(); !ranges.empty()) {
        std::string list;
        for (const auto& [first, last] : ranges) {
            if (!list.empty()) { list += ", "; }
            list += first == last ? "none"
                                  : std::to_string(first) + "-" + std::to_string(last - 1);
        }
        if (!model->owners.empty()) {
            std::vector<std::vector<std::vector<std::uint32_t>>> owners(
                model->owners.begin(), model->owners.begin() + std::ptrdiff_t(counts.empty()
                                                                                  ? model->owners.size()
                                                                                  : counts.size()));
            list = models::describe_expert_owners(owners, counts);
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: expert parallelism, routed experts by device %s%s",
                           list.c_str(),
                           model->owners.empty() ? ", each served by its own delivery and cache"
                           : hot                 ? " a layer, the most routed first, each device's "
                                                   "on that device"
                                                 : ", each device's on that device");
    }
    if (!model->banks.empty()) {
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5: missing experts %s",
                           cpu.empty()
                               ? "copied to the GPU"
                               : ("split between copies and " + cpu +
                                  (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                                     .c_str());
    }
    ConstructedMistral5 out;
    const auto& stats          = model->storage_stats();
    out.load.architecture      = "Mistral5ForCausalLM";
    out.load.model_name        = model->info().name;
    out.load.prefill_signature = "mistral5";
    out.load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.load.upload_seconds           = stats.upload_seconds;
    out.load.artifact_bytes_read      = stats.read_bytes;
    out.load.host_to_device_bytes     = stats.h2d_bytes;
    out.load.peak_staging_bytes       = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes      = stats.pinned_bytes;
    out.load.device_object_count      = stats.device_object_count;
    out.load.host_object_count        = stats.host_object_count;
    out.load.rope.native_context      = context;
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = vocab;
    out.model_metadata.embedding_size = model->hidden();
    out.model_metadata.native_context = context;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (!tensor) { continue; }
        std::uint64_t count = 1;
        for (auto dim : tensor->shape) { count *= dim; }
        out.model_metadata.parameters += count;
        out.model_metadata.weight_bytes += tensor->bytes;
        formats.emplace(tensor->format);
    }
    for (const auto& format : formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
