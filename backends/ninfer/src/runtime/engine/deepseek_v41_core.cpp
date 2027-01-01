#include "runtime/engine/deepseek_v41_core.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/pinned_memory.h"
#include "core/startup.h"
#include "core/tensor_split.h"
#include "models/expert_profile.h"
#include "models/direction.h"
#include "models/qwen3_5/frontend/steering.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/mtp_adaptive.h"
#include "runtime/contract/draft_sampling.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/bad_words_rewind.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/session_slots.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/numerical_failure.h"
#include "runtime/engine/worker_fault.h"
#include "runtime/engine/worker_recovery.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/kv_page_pool.h"
#include "runtime/engine/shared_context.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/prompt_scores.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// A DSpark round verifies the drafts while each one's confidence is at least this (Strata's
// default for the release's drafter), unless --draft-confidence sets another floor.
constexpr float kDSparkConfidenceFloor = 0.5F;

bool request_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError&) { return true; } catch (const std::invalid_argument&) {
        return true;
    } catch (const text::GrammarViolation&) {
        // Raised by the output policy before anything of the round is committed.
        return true;
    } catch (...) {}
    return false;
}

} // namespace

bool is_deepseek_v41_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    if (models::deepseek_v41::is_engram_table_artifact(*reader)) {
        throw std::invalid_argument(path.string() +
                                    " is a DeepSeek-V4.1 Engram table, not a model; pass it with "
                                    "--ngram-table next to the model");
    }
    return models::deepseek_v41::is_deepseek_v41(*reader);
}

ConstructedDeepSeekV41 construct_deepseek_v41(const EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument("DeepSeek-V4.1-Flash sizes its own prefill steps; --prefill-stall-budget-ms "
                                    "applies to Qwen3.5-family models");
    }
    // The release's vision tower (the artifact's `vision` component, --vision): its matrices on the
    // device, or in pinned host memory through a window of two device slots (--vision-residency
    // overlay).
    auto vision = models::deepseek_v41::VisionPlacement::None;
    if (options.enable_vision) {
        switch (options.vision_residency) {
        case VisionResidency::Resident:
            vision = models::deepseek_v41::VisionPlacement::Device;
            break;
        case VisionResidency::Overlay:
            vision = models::deepseek_v41::VisionPlacement::Pinned;
            break;
        case VisionResidency::Cpu:
            throw std::invalid_argument("DeepSeek-V4.1's vision tower runs on the GPU "
                                        "(--vision-residency resident|overlay)");
        }
    }
    // A speculative round verifies what the release's DSpark drafter proposes (--spec dspark, an
    // artifact converted with it), what a standalone DSpine drafter does (--spec dspine
    // --draft-model, where no context lookup matches) or what a context lookup does
    // (--lookup-ngram).
    const SpeculativeOptions& speculative = options.speculative;
    const bool dspark = speculative.backend == SpeculativeBackend::DSpark;
    const bool dspine = speculative.backend == SpeculativeBackend::DSpine;
    if (speculative.backend != SpeculativeBackend::None && !dspark && !dspine) {
        throw std::invalid_argument("DeepSeek-V4.1 drafts with its DSpark drafter (--spec dspark), a "
                                    "DSpine drafter (--spec dspine --draft-model) or by context "
                                    "lookup (--lookup-ngram)");
    }
    if (dspark && speculative.lookup_ngram != 0) {
        throw std::invalid_argument("DeepSeek-V4.1: --spec dspark and --lookup-ngram exclude each other");
    }
    // A context lookup's drafts a round, apart from the drafter's: a verification takes at most
    // eight rows, the anchor and seven drafts. Three by default, the width measured on it.
    const std::uint32_t lookup_drafts = runtime::lookup_round_width(
        speculative, 7, SpeculativeOptions::kNarrowLookupDraftTokens, "DeepSeek-V4.1");
    if (dspine && (speculative.draft_tokens == 0 || speculative.draft_tokens > 7)) {
        throw std::invalid_argument("DeepSeek-V4.1 verifies 1 to 7 drafts a round (--draft-tokens)");
    }
    if (!dspine && !dspark && speculative.draft_tokens != 0) {
        throw std::invalid_argument("DeepSeek-V4.1: --draft-tokens sizes a drafter's rounds; a "
                                    "context lookup's take --lookup-draft-tokens");
    }
    if ((speculative.draft_min_p.value_or(0.0F) != 0 && !dspine) ||
        speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_draft_tokens != 0 ||
        speculative.ngram_archive_bytes != 0 ||
        speculative.proposal_head == ProposalHead::Optimized ||
        (speculative.proposal_head != ProposalHead::Auto && !dspine) ||
        speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
        throw std::invalid_argument("DeepSeek-V4.1 has no --adaptive-mtp, n-gram copy proposals or "
                                    "archive, --mtp-attention-window or proposal head, and "
                                    "--draft-min-p only with --spec dspine");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("DeepSeek-V4.1 keeps its attention caches in the release's "
                                    "FP8/FP4 codes, which its attention arithmetic defines "
                                    "(--kv-dtype bf16, the default, only)");
    }
    const auto& hybrid = options.hybrid_experts;
    if (hybrid.mapped_misses || hybrid.tail_skip_rank != 0 || hybrid.prefill_buffers != 0 ||
        hybrid.adaptive_cache) {
        throw std::invalid_argument("DeepSeek-V4.1 has no mapped misses, tail skip, prefill buffers "
                                    "or adaptive expert cache (Qwen3.8-Flash-Next options)");
    }
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads != 0 || !hybrid.routing_profile.empty() ||
         !hybrid.record_profile.empty())) {
        throw std::invalid_argument("expert DMA shares, CPU threads and routing profiles require "
                                    "host or disk experts (--expert-residency host|disk)");
    }
    check_expert_route_bias(options);
    if (options.tensor_parallel ? device.size() < 2 : device.size() != 1) {
        throw std::invalid_argument("DeepSeek-V4.1 runs on one device, or divides its routed "
                                    "experts over several with --tensor-parallel");
    }
    if (options.tensor_parallel && (options.expert_residency == ExpertResidency::Device ||
                                    hybrid.dma_share || hybrid.cpu_threads != 0)) {
        throw std::invalid_argument("--tensor-parallel divides DeepSeek-V4.1's experts over the "
                                    "devices from host memory or the files "
                                    "(--expert-residency host|disk), every device copying its "
                                    "misses (no --expert-dma-share or --expert-cpu-threads)");
    }
    if (options.rope_yarn || options.rope_yarn_factor > 1.0F || options.rope_scaling_factor > 1.0F) {
        throw std::invalid_argument("DeepSeek-V4.1 takes no rotation scaling: its compressed "
                                    "blocks carry the release's own YaRN");
    }
    const NgramTableOptions& table = options.ngram_table;
    const NgramTableOptions defaults;
    if (table.disabled &&
        (!table.path.empty() || table.residency != defaults.residency || table.io != defaults.io ||
         table.ram_budget_bytes || !table.hot_profile.empty() || table.lock ||
         table.io_depth != defaults.io_depth || table.dedupe != defaults.dedupe ||
         table.read_ahead != defaults.read_ahead)) {
        throw std::invalid_argument("--no-ngram-table excludes the other n-gram table options");
    }
    if (table.residency != NgramResidency::RamHot && !table.hot_profile.empty()) {
        throw std::invalid_argument(
            "--ngram-hot-profile belongs to --ngram-residency ram-hot");
    }
    if (table.residency == NgramResidency::Ram && table.ram_budget_bytes) {
        throw std::invalid_argument("--ngram-ram-mib needs --ngram-residency disk or ram-hot");
    }
    if (table.lock && table.residency == NgramResidency::Disk) {
        throw std::invalid_argument("--ngram-lock needs --ngram-residency ram or ram-hot");
    }
    if (table.io_depth == 0 || table.io_depth > 1024) {
        throw std::invalid_argument("--ngram-io-depth takes 1..1024 reads");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    // A loop adapter overlay joins the artifact's directory: its `loop` component replaces the
    // artifact's (artifact::Reader).
    std::vector<std::filesystem::path> overlays;
    if (!options.loop_depth.adapter.empty()) { overlays.push_back(options.loop_depth.adapter); }
    const artifact::Reader reader(options.artifact_path, overlays, weight_values(options));
    const auto text = models::deepseek_v41::parse_text_config(reader.directory(), options.loop_depth);
    if (dspark && !models::deepseek_v41::has_dspark(reader)) {
        throw std::invalid_argument("DeepSeek-V4.1: --spec dspark needs an artifact converted with "
                                    "the DSpark drafter (--components text,dspark)");
    }
    if (options.enable_vision && !models::deepseek_v41::has_vision(reader)) {
        throw std::invalid_argument("--vision: the artifact holds no DeepSeek-V4.1 vision tower "
                                    "(convert with --components text,dspark,vision)");
    }
    // The Engram table, and the hot-row profile of a ram-hot table, are located before anything
    // loads, so a model without them fails at once.
    std::optional<models::qwen4_exp::NgramTableLayout> engram;
    std::vector<std::uint32_t> hot_rows;
    if (!table.disabled) {
        const bool ram_hot = table.residency == NgramResidency::RamHot;
        auto source        = models::deepseek_v41::engram_table_source(
            reader, options.artifact_path, text, table.path, ram_hot && table.hot_profile.empty());
        if (ram_hot && !table.hot_profile.empty()) {
            auto profile = models::qwen4_exp::read_ngram_profile(table.hot_profile);
            models::deepseek_v41::check_engram_profile(profile, reader, text, table.hot_profile);
            hot_rows = std::move(profile.rows);
        } else if (ram_hot && source.hot_profile) {
            hot_rows = std::move(source.hot_profile->rows);
        } else if (ram_hot) {
            throw std::invalid_argument("--ngram-residency ram-hot needs a profile in the Engram "
                                        "table artifact or --ngram-hot-profile PATH "
                                        "(ninfer-ngram-profile makes one)");
        }
        engram = std::move(source.layout);
    }
    inspect.complete();
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    auto model = models::deepseek_v41::load_model(
        reader,
        {.artifact = options.artifact_path,
         .experts_per_token = hybrid.experts_per_token,
         .experts  = options.expert_residency,
         .expert_host_bytes = options.hybrid_experts.host_bytes,
         .expert_locked_bytes = options.hybrid_experts.locked_bytes,
         .expert_pinning = {hybrid.routing_profile, options.expert_cache_bytes},
         .dspark   = dspark,
         .draft_experts = speculative.draft_experts,
         .vision   = vision,
         .dspine   = dspine ? std::filesystem::path(speculative.draft_model)
                            : std::filesystem::path(),
         .loop_depth = options.loop_depth},
        device, &options.startup_observer);
    // An image's span takes the release's 1024 prompt positions at most, fewer with
    // --vision-max-merged.
    std::uint32_t vision_budget = 0;
    if (vision != models::deepseek_v41::VisionPlacement::None) {
        vision_budget = model->vision_config()->max_image_tokens;
        if (options.vision_max_merged_tokens != 0) {
            vision_budget = std::min(vision_budget, options.vision_max_merged_tokens);
        }
    }
    // The drafter proposes its block's drafts a round, or fewer with --draft-tokens.
    std::uint32_t drafts = dspine ? speculative.draft_tokens : 0;
    if (dspark) {
        const std::uint32_t block = model->dspark_config()->block_size;
        drafts = speculative.draft_tokens != 0 ? speculative.draft_tokens : block;
        if (drafts > std::min<std::uint32_t>(block, 7)) {
            throw std::invalid_argument("DeepSeek-V4.1: --spec dspark verifies 1 to " +
                                        std::to_string(std::min<std::uint32_t>(block, 7)) +
                                        " drafts a round (--draft-tokens), the drafter's block");
        }
    }
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    auto steering        = std::make_shared<models::qwen3_5::Steering>();
    const auto& geometry = model->config();
    if (!options.lora_adapters.empty()) {
        // Both releases of the model share one geometry. The converter names the release.
        const std::string& name = model->info().name;
        if (name.find("1214") == std::string::npos) {
            const std::string what = "--lora: the adapter's directions were measured on "
                                     "DeepSeek-V4.1-Flash-1214, and the model is '" + name + "'";
            if (name.find("1017") != std::string::npos) { throw std::invalid_argument(what); }
            std::fprintf(stderr, "engine | %s; its output may be wrong\n", what.c_str());
        }
    }
    auto directions =
        models::load_directions(models::DirectionModel::DeepSeek1214, geometry.hidden_size,
                                geometry.num_hidden_layers, options.lora_adapters, *steering);
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<DeepSeekV41Instance>(DeepSeekV41Instance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(),
            {.chat_template_path       = options.chat_template_path,
             .architecture             = models::Architecture::DeepSeekV41,
             .vision_enabled           = options.enable_vision,
             .max_context              = options.max_context,
             .media_cache_bytes        = options.media_cache_bytes,
             .media_live_bytes         = options.media_live_bytes,
             .media_preprocess_threads = options.media_preprocess_threads,
             .vision_max_merged_tokens = options.vision_max_merged_tokens,
             .steering                 = directions ? steering : nullptr,
             .loop_cd = text.loop && text.loop->looping() && text.loop->cd_omega != 0}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::deepseek_v41::ExecutorOptions executor;
    if (directions) {
        executor.directions    = std::move(directions);
        instance->default_lora = models::qwen3_5::resolve_lora_scales(*steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(*steering, instance->default_lora);
    }
    // One more position than the Engine admits: scoring puts <bos> in front of a window.
    executor.image_blocks = options.context_cache.host_cache_sharing.value();
    executor.max_context        = options.max_context + 1;
    executor.sequences          = std::clamp<std::uint32_t>(options.max_concurrency, 1, kMaximumConcurrency);
    executor.cuda_graphs        = resolve_cuda_graphs(options, !model->expert_banks().empty());
    executor.draft_tokens       = drafts;
    executor.lookup_tokens      = lookup_drafts;
    executor.kv_page_budget_bytes = std::uint64_t(options.kv_page_budget_mib) << 20;
    executor.dspine             = dspine;
    executor.sampled_drafts     = dspark && options.gumbel_sampling;
    executor.expert_cache_bytes = options.expert_cache_bytes;
    executor.expert_dma_share   = hybrid.dma_share;
    executor.nvfp4_a4                  = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.expert_cpu_threads = hybrid.cpu_threads;
    executor.expert_route_bias  = hybrid.route_bias;
    executor.expert_route_bias_prompts = hybrid.route_bias_prompts;
    executor.record_expert_profile     = !hybrid.record_profile.empty();
    executor.expert_disk        = {hybrid.mirror, hybrid.direct};
    executor.expert_map         = hybrid.map;
    // Expert parallelism: every device serves a share of the routed experts from host memory or
    // the files over its own bus; without --tensor-split the executor sizes the shares by each
    // device's room for its expert cache and its bus speed.
    if (options.tensor_parallel) { executor.expert_split = options.tensor_split; }
    executor.engram_table       = std::move(engram);
    // ram-hot holds the profile's leading rows in 4 GiB unless --ngram-ram-mib says otherwise.
    executor.engram_read = {
        .residency    = table.residency,
        .io           = table.io,
        .budget_bytes = table.ram_budget_bytes.value_or(
            table.residency == NgramResidency::RamHot ? std::uint64_t{4} << 30U : 0),
        .hot_rows  = std::move(hot_rows),
        .lock      = table.lock,
        .depth     = table.io_depth,
        .dedupe    = table.dedupe,
        .zero_rows = options.memory_plan};
    executor.engram_read_ahead  = table.read_ahead;
    executor.prefill_tail       = options.prefill_tail;
    executor.prefill_tail_rows  = options.prefill_tail_rows;
    executor.iq1m_matrix        = options.iq1m_expert_matrix;
    // A span of `budget` positions holds rows x (columns + 1) + 2 of them, so its rows x columns
    // aligner cells, of r x r patches each, are at most budget - 3.
    if (vision_budget >= 4) {
        const std::uint32_t r       = model->vision_config()->downsample_ratio;
        executor.vision_max_patches = r * r * (vision_budget - 3);
    }
    runtime::RopeScalingPlan rope;
    rope.summary.native_context = model->config().max_position_embeddings;
    if (options.max_context > model->config().max_position_embeddings) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: --max-context %u is past the %u positions it was "
                           "trained on",
                           options.max_context, model->config().max_position_embeddings);
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const std::vector<std::size_t> widths(model->expert_banks().size(),
                                              std::size_t(model->config().num_experts));
        executor.expert_profile =
            models::expert_profile(hybrid.routing_profile, model->info().artifact_id,
                                   "deepseek-v4.1", widths, model->info().expert_counts);
    }
    // Causal scoring keeps no context between requests. A banned word's hold (structured output)
    // keeps its state as a stop string's does.
    executor.checkpoints = (options.context_cache.enabled || options.structured_output) &&
                           options.purpose == EnginePurpose::Generation;
    // Prompt chunks of 2048 tokens unless --prefill-chunk asks for another count, at most 4096:
    // the routed experts' matrix kernel fills its widest tile only at wide chunks, and the staging
    // ring holds the window and one chunk. A device without room for that chunk's workspace takes
    // the widest of 2048, 1024 and 512 below it that fits.
    constexpr std::uint32_t kLargestChunk = 4096;
    const std::uint32_t asked =
        options.prefill_chunk != 0 ? std::min(options.prefill_chunk, kLargestChunk) : 2048u;
    std::vector<std::uint32_t> chunks{asked};
    for (const std::uint32_t smaller : {2048u, 1024u, 512u}) {
        if (smaller < asked) { chunks.push_back(smaller); }
    }
    // Where the sequences' growing compressed caches do not all reach max_context even at the
    // narrowest chunk, they share the room there is (ExecutorOptions::share_context): a request
    // waits for the rows of its prompt and output. Drafts the Engine chose go first
    // (Engine::construct); a KV page pool (--kv-page-budget) takes the place of the growing caches.
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    std::string unshared;
    for (executor.share_context = false;; executor.share_context = true) {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            executor.prefill_chunk = chunks[i];
            try {
                instance->executor =
                    std::make_unique<models::deepseek_v41::Executor>(*model, device, executor);
                break;
            } catch (const models::deepseek_v41::InsufficientMemory& error) {
                if (i + 1 != chunks.size()) { continue; }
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
    const std::uint32_t chunk_tokens = instance->executor->options().prefill_chunk;
    if (options.prefill_chunk != 0 && chunk_tokens != options.prefill_chunk) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: --prefill-chunk %u %s; prompt chunks of %u tokens",
                           options.prefill_chunk,
                           chunk_tokens == asked ? "is above the largest chunk"
                                                 : "has no room for its workspace",
                           chunk_tokens);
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
    instance->vision_budget      = vision_budget;
    const auto memory = instance->executor->memory();
    std::string spans;
    if (instance->executor->prompt_step() > chunk_tokens) {
        spans = " block by block in spans of " + std::to_string(instance->executor->prompt_step()) +
                " tokens";
        if (memory.span_borrow_bytes != 0) {
            spans += " (" + std::to_string(memory.span_borrow_bytes >> 20) +
                     " MiB borrowed from the expert cache while one runs)";
        }
    }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "DeepSeek-V4.1: %u sequence(s), prompt chunks of %u tokens%s, FP8/FP4 "
                       "latent caches %.0f MiB%s, workspace %.0f MiB",
                       executor.sequences, chunk_tokens, spans.c_str(),
                       double(memory.kv_bytes) / 1048576.0,
                       memory.kv_grows
                           ? " at most, growing with the sequences beside an elastic expert cache"
                           : "",
                       double(memory.workspace_bytes) / 1048576.0);
    if (instance->executor->shared_bytes()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1: %u sequences of %u positions do not fit (%s); they "
                           "share the compressed caches of %u positions, and a request waits for "
                           "the rows of its prompt and output",
                           executor.sequences, executor.max_context, unshared.c_str(),
                           instance->executor->shared_positions());
    }
    if (const auto& loop = model->config().loop) {
        std::string contrast;
        if (loop->looping() && loop->cd_omega != 0) {
            char line[160];
            std::snprintf(line, sizeof(line),
                          ", LoopCD-Hidden with omega %g against pass %u (off for prompts with "
                          "thinking off)",
                          double(loop->cd_omega),
                          loop->cd_reference_first && loop->passes >= 3 ? 1U : loop->passes - 1);
            contrast = line;
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: loop adapter, core blocks %u-%u in %u pass(es), %zu "
                           "block visits a token%s",
                           loop->core_begin, loop->core_end - 1, loop->passes,
                           loop->visits.size(), contrast.c_str());
    }
    {
        const auto& ex          = *instance->executor;
        const std::uint32_t all = ex.exact_tail_rows();
        if (ex.prefill_tail_rows() == 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "DeepSeek-V4.1: the blocks after the last key-value source run "
                               "every prompt row (--prefill-tail full)");
        } else if (executor.prefill_tail == PrefillTail::Exact) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "DeepSeek-V4.1: the blocks after the last key-value source run a "
                               "prompt step's last %u rows, from the prompt chunk at or below them "
                               "(--prefill-tail exact)",
                               all);
        } else {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "DeepSeek-V4.1: the blocks after the last key-value source run a "
                               "prompt step's last %u rows (--prefill-tail %u, lossy: the output "
                               "changes%s)",
                               ex.prefill_tail_rows(), ex.prefill_tail_rows(),
                               ex.prefill_tail_rows() < all ? "; fewer rows than the state depends on"
                                                            : "");
        }
    }
    if (!executor.expert_split.empty()) {
        const std::uint32_t experts = model->config().num_experts;
        const auto ends             = split_experts(experts, executor.expert_split);
        std::string ranges;
        for (std::size_t rank = 0; rank + 1 < ends.size(); ++rank) {
            if (rank != 0) { ranges += ", "; }
            ranges += ends[rank] == ends[rank + 1]
                          ? "none"
                          : std::to_string(ends[rank]) + "-" + std::to_string(ends[rank + 1] - 1);
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: expert parallelism, routed experts by device %s, each "
                           "served by its own delivery and cache",
                           ranges.c_str());
    }
    if (table.disabled) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "DeepSeek-V4.1 runs WITHOUT its Engram table (--no-ngram-table): a "
                           "non-standard experimental mode. The model was trained with the "
                           "table and its output degrades without it; use it only for "
                           "experiments");
    } else {
        const std::string file = table.path.empty() ? "the artifact" : "its table artifact";
        const std::string io   = table.io == NgramIo::Direct   ? " (direct I/O)"
                                 : table.io == NgramIo::Mapped ? " (mapped)"
                                                               : "";
        const std::string resident = std::to_string(memory.engram_resident_bytes >> 20U) + " MiB" +
                                     (table.lock ? ", locked" : "");
        const std::string place =
            table.residency == NgramResidency::Ram ? "in RAM (" + resident + ")"
            : table.residency == NgramResidency::RamHot
                ? "hot rows in RAM (" + resident + "), the rest read from " + file + io +
                      " through the page cache"
                : "read from " + file + io + " through the page cache, row cache " + resident;
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: Engram table %s, %s reads", place.c_str(),
                           instance->executor->engram_description().c_str());
    }
    if (options.expert_residency != ExpertResidency::Device) {
        const auto experts = memory.experts;
        const std::string pinned_end = pinned_block_end_note(model->storage_stats());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
            "DeepSeek-V4.1: experts in %s, cache %.0f MiB (%u slots), %u layer bank(s) %.0f MiB, "
            "metadata %.1f MiB, pinned delivery %.1f MiB, pinned expert sources %.0f MiB, "
            "expert sources in the files %.0f MiB%s",
            options.expert_residency == ExpertResidency::Disk
                ? "the artifact's files, read into bounded buffers through the page cache"
            : model->expert_file_bytes() > 0 ? "pinned host memory and the artifact's files"
                                             : "pinned host memory",
            double(experts.cache_bytes) / 1048576, experts.cache_slots, experts.banks,
            double(experts.bank_bytes) / 1048576, double(experts.metadata_bytes) / 1048576,
            double(experts.pinned_bytes) / 1048576, double(model->expert_pinned_bytes()) / 1048576,
            double(model->expert_file_bytes()) / 1048576, pinned_end.c_str());
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "DeepSeek-V4.1: missing experts %s; cache seeded %s",
            cpu.empty()
                ? (options.expert_residency == ExpertResidency::Disk && !hybrid.dma_share
                       ? "copied to the GPU (disk experts: a CPU share needs --expert-dma-share)"
                       : "copied to the GPU")
                : ("split between copies and " + cpu +
                   (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                      .c_str(),
            executor.expert_profile ? (hybrid.routing_profile.empty() ? "from the model profile"
                                                                      : "from --expert-profile")
                                    : "by the first requests");
    }
    if (vision_budget != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: vision tower %s (%.0f MiB of device memory beside the "
                           "weights, %.0f MiB of workspace an image), up to %u prompt positions "
                           "per image",
                           vision == models::deepseek_v41::VisionPlacement::Pinned
                               ? "in pinned host memory through a window of two device slots"
                               : "on the device",
                           double(memory.vision_owned_bytes) / 1048576.0,
                           double(memory.vision_encode_bytes) / 1048576.0, vision_budget);
    }
    instance->record_profile = hybrid.record_profile;
    if (lookup_drafts != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: context-lookup speculative decoding, %u-token match, up "
                           "to %u drafts a round",
                           speculative.lookup_ngram, lookup_drafts);
    }
    if (dspark) {
        const auto& kept = model->dspark_kept();
        const std::string experts =
            kept.empty() ? std::string("every expert on the GPU")
                         : std::to_string(kept.front().size()) + " of " +
                               std::to_string(model->dspark_config()->experts) +
                               " experts a block on the GPU (" +
                               std::to_string(instance->executor->memory().drafter_expert_bytes >> 20) +
                               " MiB), the rest in pinned memory";
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: DSpark speculative decoding, up to %u drafts a round "
                           "while their confidence is at least %.2f, one decoding request at a "
                           "time, %s",
                           drafts,
                           double(speculative.draft_confidence.value_or(kDSparkConfidenceFloor)),
                           experts.c_str());
    }
    if (dspine) {
        const auto& drafter = *model->dspine();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "DeepSeek-V4.1: DSpine drafter %s, up to %u drafts a round%s, ring of "
                           "%u positions; weights %.0f MiB, ring, table and workspace %.0f MiB",
                           drafter.name().c_str(), drafts,
                           lookup_drafts != 0 ? " where no context lookup matches" : "",
                           models::dspine::ring_capacity(drafter.config(), options.max_context + 1),
                           double(drafter.device_bytes()) / 1048576.0,
                           double(instance->executor->memory().dspine_bytes) / 1048576.0);
    }
    ConstructedDeepSeekV41 out;
    const auto& stats         = model->storage_stats();
    out.load.architecture     = std::string(models::architecture_name(models::Architecture::DeepSeekV41));
    out.load.model_name       = model->info().name;
    out.load.prefill_signature = "deepseek_v41";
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

// A prompt's image: its span [begin, begin + count) and a key of its content (its item's digest
// and grid).
using MediaMark = ContextMediaMark;

// An image's Engram history, and whether it ran without the loop adapter's LoopCD-Hidden, cross a
// record beside its position.
struct DeepSeekImageHeader : LoraImageHeader<models::deepseek_v41::SequenceImage> {
    static void write(const models::deepseek_v41::SequenceImage& header,
                      std::vector<std::byte>& extra) {
        extra.resize(sizeof(header.history) + 1);
        std::memcpy(extra.data(), &header.history, sizeof(header.history));
        extra.back() = std::byte{header.loop_cd_off ? std::uint8_t(1) : std::uint8_t(0)};
        if (header.lora != ContextImageIdentity{}) {
            extra.resize(extra.size() + sizeof(header.lora));
            std::memcpy(extra.data() + sizeof(header.history) + 1, header.lora.data(),
                        sizeof(header.lora));
        }
    }

    static bool read(std::span<const std::byte> extra,
                     models::deepseek_v41::SequenceImage& header) {
        header.lora = {};
        if (extra.size() == sizeof(header.history) + 1 + sizeof(header.lora)) {
            std::memcpy(header.lora.data(), extra.data() + sizeof(header.history) + 1,
                        sizeof(header.lora));
            extra = extra.first(sizeof(header.history) + 1);
        }
        if (extra.size() != sizeof(header.history) + 1 || std::to_integer<int>(extra.back()) > 1) {
            return false;
        }
        std::memcpy(&header.history, extra.data(), sizeof(header.history));
        header.loop_cd_off = std::to_integer<int>(extra.back()) == 1;
        return header.history.count <= std::size(header.history.ids);
    }
};

static std::uint64_t image_key(const models::qwen3_5::VisionItem& item) {
    std::uint64_t key = 1469598103934665603ULL; // FNV-1a over the digest and grid
    const auto mix    = [&](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            key ^= (value >> (8 * i)) & 0xFFu;
            key *= 1099511628211ULL;
        }
    };
    for (const std::uint8_t byte : item.content_digest) { mix(byte); }
    mix(std::uint64_t(item.grid.height));
    mix(std::uint64_t(item.grid.width));
    return key;
}

struct DeepSeekV41Core::Request {
    std::array<float, kMaximumLoraAdapters> lora_scales{};
    ContextImageIdentity lora_key{};
    std::uint64_t id = 0;
    models::qwen3_5::PreparedPrompt prompt;
    std::vector<TokenId> prompt_tokens;
    models::qwen3_5::OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    ResolvedRequestOptions options;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point deadline;
    Clock::time_point submitted;
    std::atomic<bool> cancelled{false};

    std::mutex mutex;
    std::condition_variable cv;
    std::optional<GenerationStart> stream_start;
    std::optional<PromptProgress> stream_progress;
    std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
    bool response_done = false;
    std::exception_ptr error;
    GenerationResult result;
    std::string content, reasoning;
    std::vector<TokenLogprob> content_logprobs;
    // ExecutionOptions::prompt_logprobs: the prompt tokens' records, filled step by step as
    // the prompt runs (score_prompt).
    bool scores_prompt = false;
    std::vector<TokenLogprob> prompt_logprobs;

    std::uint32_t anchor_at = 0;
    bool reusable           = true;
    // The prompt's images in prompt order, and each image's span rows (BF16 [span][hidden], by
    // vision item), encoded once when a prompt chunk first reaches the image and dropped once a
    // chunk begins past it.
    std::vector<MediaMark> media;
    std::vector<runtime::VisionEmbeddingLease> image_rows;
    double vision_seconds = 0.0;
    // CacheRetentionHint::Disposable: no request continues where this one ends (a decision read),
    // so the store keeps no image of its end.
    bool disposable = false;
    // A chat prompt with thinking off runs without the loop adapter's LoopCD-Hidden
    // (PreparedPromptData::loop_cd_off); it resumes only from states computed so.
    bool loop_cd_off = false;
    // Engine::submit_branches: the prompt is the branches' shared prefix, and once it is in, each
    // branch runs from the snapshot at its end and its first token is read. branch_fed counts the
    // current branch's tokens fed, branch_results the branches read; the first branch's token and
    // record are what the content publishes.
    std::shared_ptr<const std::vector<runtime::ReadBranch>> branches;
    std::uint32_t branch_fed = 0;
    std::vector<BranchResult> branch_results;
    TokenId branch_token = 0;
    runtime::RawTokenLogprob branch_record;
    // With a grammar (structured output): the mask of the token it samples next, started once a
    // token is accepted when the request decodes plainly, else by the plain step that needs it. A
    // decode step runs without waiting for it: when the mask is late, the row's logits are kept
    // (saved_logits) and the token is sampled once the mask is ready. A speculative round fills
    // its own masks, one per column after its drafts.
    bool constrained = false;
    std::shared_ptr<runtime::GrammarMaskJob> mask;
    runtime::GrammarMaskCost mask_cost;
    bool awaiting_sample           = false;
    std::int32_t awaiting_purpose  = 0;
    // The last prompt chunk or accepted token, which the progress watchdog measures from.
    Clock::time_point progress;
    // Prefixes other prompts are expected to share (the end of the leading system messages, of
    // tool declarations, of a declared cache boundary) and the checkpoint of the prompt's last
    // messages, ascending and below anchor_at: a prompt chunk ends at each, and the state there
    // goes to the store for them.
    std::vector<std::uint32_t> shared_at;
    // Last image publication considered before the first prompt step.
    std::uint64_t seen_publication = 0;
    // The checkpoint among them (MessageCheckpoint), 0 for none.
    std::uint32_t checkpoint_at = 0;
    // Where the prompt departs from what a sequence or the store held when it was admitted (0:
    // nowhere past what it reuses), and the state kept at the prompt step's end before it, among
    // shared_at (place_departure; 0: none).
    std::uint32_t departs = 0, departure_at = 0;
    // The checkpoint as MessageCheckpoint::at places it in the last message, before
    // place_checkpoint() moves it to a prompt step's end (0: none), and where the template closes
    // that message.
    std::uint32_t message_checkpoint = 0, closed_at = 0;

    std::uint32_t slot         = 0;
    std::uint32_t reused       = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint32_t prefilled    = 0;
    runtime::LookupIndex lookup_index;
    bool decoding              = false;
    bool penalties             = false;
    bool post_thinking         = false;
    std::uint32_t position     = 0;
    std::vector<TokenId> feed;
    // A stop string's match began at the token the next step feeds: the step first keeps the
    // sequence's state (Slot::hold). In a speculative round the match began after `hold_after` of
    // the round's verified tokens (the anchor, then the accepted ones): the round's commit keeps
    // the state there. And the turn ended at a stop string inside a speculative round: the
    // sequence goes back to the kept state after the round commits.
    bool hold_wanted = false;
    bool stop_rewind = false;
    std::optional<std::uint32_t> hold_after;
    // A speculative round ended the request (its output policy, or a cancellation): it finishes
    // once the round has committed what its sequence keeps, so the session it reports is its
    // slot's.
    std::optional<FinishReason> finish_after_commit;
    // Banned words (bad_words) with rewinds: the tokens its sequence had read before the generated
    // token where a banned word's hold begins, and the purpose of the draw that took that token,
    // whose logits the slot's hold_logits keep. The hold takes the slot's held state before a
    // stop string's (words_wanted: the next step keeps it first, as hold_wanted does; a round
    // keeps it with hold_after). words_rewind: a rewind to that generated token which a
    // speculative round completes once it commits; redrawing: the deferred draw is the rewind's.
    std::optional<std::size_t> words_fed;
    std::int32_t words_purpose = 0;
    bool words_wanted          = false;
    std::optional<std::uint32_t> words_rewind;
    bool redrawing = false;
    std::vector<TokenId> generated;
    std::optional<GenerationBudget> budget;
    Clock::time_point admitted, prefill_start, prefill_end, first_token, last_token;
    // The prompt tokens and the prompt time the stats hold so far (count_prefill).
    std::uint32_t prefill_counted = 0;
    Clock::time_point prefill_counted_at;
    SpeculativeStats speculative; // an Engine with --spec dspark or --lookup-ngram
};

struct DeepSeekV41Core::Impl {
    struct Slot {
        std::shared_ptr<Request> request;
        std::vector<TokenId> fed;
        std::vector<TokenId> anchor;
        // runtime::lookup_draft's copy source, as its distance from the end of `fed`.
        runtime::LookupCursor lookup_cursor;
        // The pictures among fed and anchor (an image token does not tell one from another).
        std::vector<MediaMark> media, anchor_media;
        models::deepseek_v41::SequenceSnapshot snapshot;
        // What `anchor` is: the prompt's turn closure, or its end where a next turn keeps it
        // (the rewrite checkpoint's response replay).
        PrefixReusePath anchor_path = PrefixReusePath::PrivateTurnClosure;
        // The sequence's state after its first hold_tokens tokens, where a stop string's match
        // began in the request it serves (0: none): the visible text of a turn the stop string
        // ends continues that state, not the live one, which has read the tokens the cut removed.
        models::deepseek_v41::SequenceSnapshot hold;
        std::uint32_t hold_tokens = 0;
        std::uint64_t last_used = 0;
        bool disposable         = false; // its last request's
    };

    struct SampleRow {
        const ResolvedSamplingParameters* params = nullptr;
        std::uint32_t position                   = 0;
        std::uint32_t slot                       = 0;
        bool counts                              = false;
        bool exempt_penalties                    = false;
        bool logprobs                            = false;
        const std::uint32_t* mask                = nullptr; // a grammar's next-token mask
        // The typed readout's token ids, on a request's first generated token only.
        const std::vector<TokenId>* readout = nullptr;
    };

    DeepSeekV41Instance& instance;
    DeviceContext& device;
    const std::uint32_t max_context;
    const std::size_t max_outstanding;
    const std::chrono::milliseconds pending_timeout;
    const std::uint32_t domain;
    const bool structured_output;
    const models::qwen3_5::VisionEmbeddings encoded_media;
    const bool reuse_prefixes;
    const bool holds_ready; // every slot's hold (Executor::hold) has its buffers
    const std::uint32_t drafts;       // a round's drafts at most; 0 without speculation
    const std::uint32_t lookup_ngram; // --lookup-ngram: tokens a context lookup matches; 0 is off
    // A context lookup's drafts a round (--lookup-draft-tokens) and the drafter's (--draft-tokens;
    // DSpark's keep to dspark_block too).
    const std::uint32_t lookup_drafts, drafter_drafts;
    const std::uint32_t dspark_block; // --spec dspark: the drafter's block; 0 is off
    const float dspark_floor;         // the confidence a kept draft reaches
    const bool dspine;                // --spec dspine: the drafter proposes where no lookup does
    // --draft-min-p: a DSpine round verifies through its first draft at or below this probability.
    const float draft_floor;
    const DiagnosticObserver diagnostics;
    static constexpr TokenId kBos = 0; // <｜begin▁of▁sentence｜>

    mutable std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::size_t outstanding = 0;
    bool stopping           = false;
    bool failed             = false;
    std::uint64_t next_id   = 1;

    // Whether a step of that many requests, all drafting, runs a round or a plain step.
    runtime::BatchSpeculationGate batch_gate;
    mutable std::mutex stats_mutex;
    RuntimeStats stats;

    std::vector<Slot> slots;
    std::uint64_t use_clock                 = 0;

    // The context cache past the sequences (context_image_store.h): images of the prefixes they
    // give up (the state a turn closed at, and where a sequence ended), of shared prefixes and of
    // the checkpoint of a prompt's last messages. A prompt resumes from the longest stored prefix
    // when no free sequence serves more of it. The host pages are pinned at startup: pinning and
    // unpinning each image would stall every sequence, and the executor's stream orders a page's
    // reuse after the copies before it.
    using Store = ContextImageStore<models::deepseek_v41::SequenceImage, DeepSeekImageHeader>;
    Store store;
    // Each sequence\'s host pages that its state still holds (--host-cache-sharing).
    std::vector<Store::Lineage> lineages;
    // The host images' budget bytes that could not be pinned at startup (pin_reserve).
    std::uint64_t host_refused = 0;
    // Session slots (session_slots.h).
    SessionSlots session;
    // --prefix-cache-file: the store written at a clean stop and read at startup.
    std::filesystem::path cache_file;
    std::string cache_identity;
    PrefixCacheSaveControl cache_save;
    // An image holds the window rings whatever its length (10.5 MiB of BF16) and the compressed
    // rows of its positions, which copy back far faster than prefill computes them (at least
    // 0.2 ms a token): the bound is the budget. A
    // conversation's prefixes are many and keep 1024 tokens or more; a shared prefix, which many
    // requests reuse, once its image pays (image_pays).
    static constexpr std::size_t kMinStoredTokens = 1024;
    // Host copies of an image each way, about PCIe 4.0 x16's; and the prefill time per token.
    static constexpr double kImageCopyBytesPerSecond = 12e9;
    static constexpr double kPrefillSecondsPerToken  = 2e-4;
    // The fewest tokens of a prompt step cut to the room a shared prompt pass has left.
    static constexpr std::uint32_t kMinSharedPiece = 64;
    std::uint32_t decode_run                = 0;
    std::uint32_t decode_rounds_per_prefill = 1;

    DeviceBuffer sample_config, sample_position, sample_out, token_counts, score_targets, score_out;
    // A row's logits kept while its grammar mask is late (one per sequence), and those of the rows
    // sampled together afterwards, side by side.
    DeviceBuffer saved_logits, deferred_logits;
    // The logits that drew the token where a banned word's hold begins, one row per sequence.
    DeviceBuffer hold_logits;
    std::size_t vocab_rows = 0; // logits per row
    DeviceBuffer token_mask;
    DeviceBuffer logprob_ids, logprob_values, logprob_lse, logprob_flag;
    DeviceBuffer readout_ids, readout_values;
    std::unique_ptr<PinnedHostBuffer> host_readout;
    std::unique_ptr<PinnedHostBuffer> host_mask, host_sample, host_logprobs;
    // EngineOptions::prompt_logprobs: a scored prompt's steps, a column per token.
    std::optional<runtime::PromptScores> prompt_scores;
    std::unique_ptr<WorkspaceArena> sample_workspace;
    // A speculative round's acceptance, a row per verified sequence: its drafts, the verification's
    // greedy targets, the live draft count and the tokens fed before the round, and the licensed
    // run (tokens, count, accepted drafts, last token); and every slot's token counts before the
    // round, which a round that keeps fewer tokens than it licensed restores.
    DeviceBuffer spec_drafts, spec_targets, spec_extents, spec_lengths, spec_licensed, spec_counts,
        spec_accepted, spec_anchors, spec_columns, counts_backup;
    std::unique_ptr<PinnedHostBuffer> host_spec;

    std::thread worker;

    Impl(DeepSeekV41Instance& i, DeviceContext& d, const EngineOptions& options)
        : instance(i), device(d), max_context(options.max_context),
          max_outstanding(std::size_t(options.max_concurrency) + options.max_pending_requests),
          pending_timeout(options.pending_timeout_ms),
          domain(i.model->resources().public_token_count),
          structured_output(options.structured_output),
          encoded_media(i.frontend.vision_embedding_cache(), options),
          reuse_prefixes(i.executor->options().checkpoints && options.context_cache.enabled),
          holds_ready(i.executor->options().checkpoints), drafts(i.executor->verify_tokens()),
          lookup_ngram(options.speculative.lookup_ngram),
          lookup_drafts(i.executor->options().lookup_tokens),
          drafter_drafts(i.executor->draft_tokens()), dspark_block(i.executor->dspark_block()),
          dspark_floor(options.speculative.draft_confidence.value_or(kDSparkConfidenceFloor)),
          dspine(options.speculative.backend == SpeculativeBackend::DSpine),
          draft_floor(options.speculative.draft_min_p.value_or(0.0F)),
          diagnostics(options.diagnostic_observer), slots(i.executor->options().sequences),
          decode_rounds_per_prefill(
              options.decode_rounds_per_prefill != 0
                  ? options.decode_rounds_per_prefill
                  : std::max<std::uint32_t>(1, i.executor->options().prefill_chunk / 64)) {
        if (reuse_prefixes) {
            // The host tier's budget, sized here once the weights are loaded when it is
            // automatic, and pinned now in whole pages.
            const ContextCacheOptions& cache = options.context_cache;
            const ContextCacheOptions sized  = resolve_auto_host_cache_now(cache, 0U, device);
            const std::uint64_t budget =
                sized.host_cache_budget_bytes.value_or(cache.host_kv_capacity_bytes);
            auto* executor            = i.executor.get();
            const auto* spine_model   = i.model->dspine();
            // A loop adapter (in the artifact identity, an overlay's included) changes the states
            // with its passes and LoopCD-Hidden's weight and reference.
            std::string loop;
            if (const auto& run = i.model->config().loop; run && run->looping()) {
                loop = "-loop" + std::to_string(run->passes) + "-cd" +
                       std::to_string(std::bit_cast<std::uint32_t>(run->cd_omega)) +
                       (run->cd_reference_first ? "f" : "p");
            }
            const std::string profile = context_image_profile(
                "deepseek_v41", i.model->info().artifact_id, options.kv_cache,
                executor->image_bytes(0),
                executor->image_bytes(1),
                (spine_model != nullptr ? "-dspine" + spine_model->artifact_hex() : std::string()) +
                    loop,
                cache.host_cache_sharing.value());
            store.configure(
                context_image_store_options(cache, budget, budget, profile, device,
                                            [executor](std::uint32_t position) {
                                                return executor->image_stable_bytes(position);
                                            }),
                profile,
                [executor](std::uint32_t position) { return executor->image_bytes(position); },
                [executor] { CUDA_CHECK(ninfer::wait_for_stream(executor->head_stream())); });
            lineages.resize(slots.size());
            host_refused   = store.pin_reserve();
            cache_file     = cache.hybrid.persistent_file;
            cache_identity = cache.hybrid.persistent_identity;
            cache_save     = cache.hybrid.persistent_save;
            restore_prefix_cache(store, cache_file, cache_identity, diagnostics);
            stats.host_kv_occupied_bytes = store.host_used();
        }
        const std::size_t rows = slots.size();
        // A sampling call's columns per row: one, or a verification's drafts and bonus.
        const std::size_t width = std::size_t(drafts) + 1;
        if (structured_output) {
            token_mask = DeviceBuffer(rows * width * mask_words() * sizeof(std::uint32_t));
            host_mask  = std::make_unique<PinnedHostBuffer>(rows * width * mask_words() *
                                                            sizeof(std::uint32_t));
        }
        // A prompt pass holds one logits column per request that ends its prompt there, and
        // finish_prompt() finds a request's column by this, with structured output or without.
        vocab_rows = static_cast<std::size_t>(instance.executor->logits(1).ne[0]);
        if (structured_output) {
            saved_logits    = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            deferred_logits = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            hold_logits     = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
        }
        sample_config   = DeviceBuffer(rows * sizeof(ops::SamplingConfig));
        sample_position = DeviceBuffer(rows * sizeof(std::int32_t));
        sample_out      = DeviceBuffer(rows * sizeof(std::int32_t));
        host_sample     = std::make_unique<PinnedHostBuffer>(
            rows * (sizeof(ops::SamplingConfig) + 2 * sizeof(std::int32_t)));
        token_counts  = DeviceBuffer(rows * domain * sizeof(std::int32_t));
        score_targets = DeviceBuffer(models::deepseek_v41::Executor::kMaxLogitRows * sizeof(std::int32_t));
        score_out     = DeviceBuffer(models::deepseek_v41::Executor::kMaxLogitRows * sizeof(float));
        const std::size_t top = rows * width * kMaximumTokenLogprobs;
        logprob_ids    = DeviceBuffer(top * sizeof(std::int32_t));
        logprob_values = DeviceBuffer(top * sizeof(float));
        logprob_lse    = DeviceBuffer(rows * width * sizeof(float));
        logprob_flag   = DeviceBuffer(sizeof(std::int32_t));
        readout_ids           = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(std::int32_t));
        readout_values        = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(float));
        host_readout = std::make_unique<PinnedHostBuffer>(rows * kMaximumReadoutTokens *
                                                          (sizeof(std::int32_t) + sizeof(float)));
        host_logprobs =
            std::make_unique<PinnedHostBuffer>(top * (sizeof(std::int32_t) + sizeof(float)));
        const std::int32_t enabled = 1;
        CUDA_CHECK(ninfer::copy_and_wait(logprob_flag.p, &enabled, sizeof(enabled),
                                         cudaMemcpyHostToDevice));
        if (options.prompt_logprobs) {
            prompt_scores.emplace(std::min(models::deepseek_v41::Executor::kMaxLogitRows,
                                           i.executor->options().prefill_chunk),
                                  static_cast<std::int32_t>(domain));
        }
        std::size_t workspace = std::max<std::size_t>(
            {ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(domain), 1,
                                                    static_cast<std::int32_t>(rows)),
             ops::logprob_topk_workspace_capacity_bytes(static_cast<std::int32_t>(domain),
                                                        static_cast<std::int32_t>(rows * width)),
             std::size_t{256}});
        if (drafts > 0) {
            workspace =
                std::max(workspace, ops::speculative_accept_coupled_drafts_workspace_capacity_bytes(
                                        static_cast<std::int32_t>(domain), 1,
                                        static_cast<std::int32_t>(drafts), 1,
                                        static_cast<std::int32_t>(rows)));
            const auto plane = [&](std::size_t count) {
                return DeviceBuffer(rows * count * sizeof(std::int32_t));
            };
            spec_drafts   = plane(drafts);
            spec_targets  = plane(width);
            spec_licensed = plane(width);
            spec_extents  = plane(1);
            spec_lengths  = plane(1);
            spec_counts   = plane(1);
            spec_accepted = plane(1);
            spec_anchors  = plane(1);
            spec_columns  = plane(1);
            counts_backup = DeviceBuffer(rows * domain * sizeof(std::int32_t));
            host_spec     = std::make_unique<PinnedHostBuffer>(rows * (drafts + width + 5) *
                                                               sizeof(std::int32_t));
        }
        sample_workspace = std::make_unique<WorkspaceArena>(workspace);
        load_sampling_kernels();
        worker = std::thread([this] {
            const DeviceWaitWatch watched(device, "DeepSeek-V4.1 worker");
            device.bind_to_current_thread();
            loop();
        });
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stopping = true;
        }
        queue_cv.notify_all();
        if (worker.joinable()) { worker.join(); }
    }

    [[nodiscard]] std::size_t mask_words() const noexcept { return (std::size_t(domain) + 31) / 32; }

    // Launches every sampling kernel a step or a speculative round may launch once now, on scratch
    // inputs. CUDA loads a kernel at its first launch, and a load while a decode or verification
    // graph waits on the device for the host experts' service waits for that graph, whose service
    // needs the driver lock the load holds: the first round after startup would never finish.
    void load_sampling_kernels() {
        const cudaStream_t stream = instance.executor->head_stream();
        const ops::SamplingConfig greedy{};
        CUDA_CHECK(ninfer::copy_and_wait(sample_config.p, &greedy, sizeof(greedy),
                                         cudaMemcpyHostToDevice));
        CUDA_CHECK(ninfer::fill_and_wait(sample_position.p, 0, sizeof(std::int32_t)));
        const auto* config  = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const auto vocab    = static_cast<std::int32_t>(domain);
        const Tensor flag(logprob_flag.p, DType::I32, {1});
        const auto gather = [&](const Tensor& logits, std::int32_t columns, const Tensor* drafted) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, 1});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, 1});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, 1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, 1}), config, drafted, vocab, ids,
                              values, lse, flag, *sample_workspace, stream);
        };
        {
            const Tensor logits = instance.executor->logits(1);
            Tensor sampled(sample_out.p, DType::I32, {1});
            const Tensor logical(sample_position.p, DType::I32, {1});
            gather(logits, 1, nullptr);
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, vocab, config, logical, ops::kSamplePurposeDecode,
                        *sample_workspace, stream);
            // The sampled id may be the non-finite marker; the zeroed position is a valid id.
            Tensor counts(token_counts.p, DType::I32, {vocab});
            ops::increment_token_counts(logical, counts, stream);
        }
        if (drafts > 0) {
            for (DeviceBuffer* plane : {&spec_drafts, &spec_extents, &spec_lengths, &spec_anchors}) {
                CUDA_CHECK(ninfer::fill_and_wait(plane->p, 0, plane->bytes));
            }
            // A round's width is its drafts and the bonus column, one draft to all of them.
            for (std::uint32_t k = 1; k <= drafts; ++k) {
                const auto columns  = static_cast<std::int32_t>(k + 1);
                const Tensor logits = instance.executor->logits(k + 1);
                const Tensor drafted(spec_drafts.p, DType::I32, {static_cast<std::int32_t>(k), 1});
                gather(logits, columns, &drafted);
                Tensor targets(spec_targets.p, DType::I32, {columns});
                ops::argmax(logits, targets, vocab, stream);
                Tensor extents(spec_extents.p, DType::I32, {1});
                Tensor lengths(spec_lengths.p, DType::I32, {1});
                Tensor anchors(spec_anchors.p, DType::I32, {1});
                Tensor licensed(spec_licensed.p, DType::I32, {columns, 1});
                Tensor counts(spec_counts.p, DType::I32, {1});
                Tensor accepted(spec_accepted.p, DType::I32, {1});
                auto scope = sample_workspace->scope();
                ops::speculative_accept_coupled_drafts(
                    targets.view({columns, 1}), logits.view({logits.ne[0], columns, 1}), drafted,
                    extents, lengths, anchors, licensed, counts, accepted, vocab, config,
                    *sample_workspace, stream);
            }
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        // Each request clears its own row of the counts; the scratch increment leaves no trace.
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
    }

    // A decoding request that accepts no token for this long fails with an explicit error rather
    // than holding its sequence, so a stall surfaces as errors. A prompt waiting for its chunks is
    // not measured: up to 64 prompts take their steps one at a time between decode rounds.
    static constexpr auto kProgressTimeout = std::chrono::seconds(120);
    Clock::time_point progress_checked{};

    // Starts the mask of a structured-output request's next token, from its grammar's state now.
    void schedule_mask(Request& r) {
        const auto grammar = r.output.grammar_state();
        if (grammar) { allow_rewinds(r); }
        r.mask = grammar ? runtime::GrammarMaskJob::start(*grammar, mask_words()) : nullptr;
    }

    // Banned words: whether the request may take its output back to where a banned word began
    // (OutputSession::allow_bad_words_rewind): its sequence still stands there, or the slot's held
    // state is that one; a hold that begins takes the held state.
    void allow_rewinds(Request& r) {
        bool can = holds_ready && !r.branches;
        if (can && r.decoding && r.words_fed) {
            const Slot& slot = slots[r.slot];
            can = r.words_wanted || slot.fed.size() == *r.words_fed ||
                  slot.hold_tokens == *r.words_fed;
        }
        r.output.allow_bad_words_rewind(can);
    }

    // After a structured request's accepted tokens: one that decodes plainly starts its next mask
    // now, a step ahead; one that speculates fills its round's columns during the verification.
    // A request whose token waits for a rewind's draw needs that token's mask.
    void next_mask(const std::shared_ptr<Request>& request) {
        Request& r = *request;
        if (r.constrained && active(request) &&
            (r.awaiting_sample || !(drafts > 0 && r.mask_cost.speculates()))) {
            schedule_mask(r);
        } else {
            r.mask.reset();
        }
    }

    [[nodiscard]] static bool mask_ready(const Request& r) { return !r.mask || r.mask->ready(); }

    // After its mask is ready: false (the request failed) when the grammar had no admissible token
    // or took over the budget.
    bool mask_usable(const std::shared_ptr<Request>& request) {
        const auto& job = request->mask;
        if (!job) { return true; }
        request->mask_cost.observe(job->seconds());
        const std::string problem = runtime::grammar_mask_problem(*job);
        if (problem.empty()) { return true; }
        fail(request, std::make_exception_ptr(RequestError(
                          RequestErrorKind::Unavailable, "structured output: " + problem)));
        return false;
    }

    // Fails each decoding request that has made no progress for kProgressTimeout.
    void check_progress() {
        const auto now = Clock::now();
        if (now - progress_checked < std::chrono::seconds(1)) { return; }
        progress_checked = now;
        for (const Slot& slot : slots) {
            const auto request = slot.request;
            if (!request || !request->decoding || now - request->progress < kProgressTimeout) {
                continue;
            }
            fail(request, std::make_exception_ptr(RequestError(
                              RequestErrorKind::Unavailable,
                              "inference request made no progress for " +
                                  std::to_string(kProgressTimeout.count()) + " s")));
        }
    }

    void complete(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = std::move(error);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    void complete(const std::shared_ptr<Request>& request, GenerationResult result) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->result        = std::move(result);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    [[nodiscard]] bool any_active() const {
        return std::any_of(slots.begin(), slots.end(),
                           [](const Slot& slot) { return slot.request != nullptr; });
    }

    // Not a request's own error: the Engine stops serving, and the cause is logged here, where it
    // is the operator's only lead.
    void fail_engine(std::exception_ptr error) {
        const auto running = std::count_if(
            slots.begin(), slots.end(), [](const Slot& slot) { return slot.request != nullptr; });
        publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                           "worker failure: %s - failing %td running request(s), the Engine "
                           "stops serving",
                           exception_text(error).c_str(), running);
        {
            std::lock_guard lock(queue_mutex);
            failed   = true;
            stopping = true;
        }
        for (auto& slot : slots) {
            if (slot.request) { complete(std::exchange(slot.request, {}), error); }
        }
        queue_cv.notify_all();
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock lock(queue_mutex);
                queue_cv.wait(lock, [&] {
                    return stopping || !pending.empty() || any_active() || session.tasks.pending();
                });
                if (stopping) {
                    session.tasks.close(lock);
                    auto waiting = std::move(pending);
                    pending.clear();
                    lock.unlock();
                    const auto unavailable = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is stopping"));
                    for (auto& item : waiting) { complete(item, unavailable); }
                    for (auto& slot : slots) {
                        if (slot.request) { complete(std::exchange(slot.request, {}), unavailable); }
                    }
                    persist();
                    publish_stats();
                    return;
                }
                session.tasks.run_queued(lock);
            }
            bool worked = true;
            try {
                // An admitted prompt shows as running while its first step computes, which
                // can take as long as the whole prompt.
                if (admit()) { publish_stats(); }
                worked = step();
                check_progress();
            } catch (...) { fail_engine(std::current_exception()); }
            publish_stats();
            if (!worked) {
                // Every active request waits for its grammar mask.
                std::unique_lock lock(queue_mutex);
                queue_cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return stopping || !pending.empty(); });
            }
        }
    }

    void publish_queue() {
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests = static_cast<std::uint32_t>(pending.size());
    }

    void publish_stats() {
        publish_slot_states(*this);
        const auto engram = instance.executor->engram_stats();
        std::uint32_t running = 0, prefilling = 0, decoding = 0;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            ++running;
            ++(slot.request->decoding ? decoding : prefilling);
        }
        const std::uint64_t kv_tokens = device_kv_tokens(*this);
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests      = static_cast<std::uint32_t>(pending.size());
        stats.running_requests      = running;
        stats.prefilling_requests   = prefilling;
        stats.decode_ready_requests = decoding;
        stats.device_kv_occupied_tokens = kv_tokens;
        if (engram) { stats.ngram_table = *engram; }
    }

    // Drops every stored image of a prefix of the request's prompt.
    void drop_stored_prefixes(const Request& r) {
        store.drop_if([&](const Store::Image& image) {
            return image.tokens.size() <= r.prompt_tokens.size() &&
                   std::equal(image.tokens.begin(), image.tokens.end(), r.prompt_tokens.begin());
        });
        std::lock_guard lock(stats_mutex);
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // A clean stop: what the sequences hold goes to the store, the store to the prefix cache file,
    // and what only host pages hold to the disk tier. A failed Engine writes nothing.
    void persist() noexcept {
        if (failed || !store.enabled() || (cache_file.empty() && !store.has_disk_tier())) {
            return;
        }
        try {
            for (std::uint32_t s = 0; s < slots.size(); ++s) { retire(s); }
            if (!cache_file.empty()) {
                save_prefix_cache(store, cache_file, cache_identity, cache_save, diagnostics);
            }
            spill_to_disk_tier(store, diagnostics);
        } catch (...) {}
    }

    // Ends one request whose logits came out non-finite, or whose sampled or licensed token lies
    // outside the vocabulary: thrown where the request's own handler (fail) ends it alone, so the
    // other requests and the Engine go on. Before its first token the request may have computed
    // its prompt wrong or resumed from a wrong prefix, and no later logits have vouched for the
    // images it stored on the way: every stored prefix of its prompt goes, so the same prompt
    // computes again. Later the prompt's logits were finite, and its images stay.
    [[noreturn]] void throw_numerical_failure(const Request& r, TokenId token) {
        if (r.generated.empty()) { drop_stored_prefixes(r); }
        const auto index = r.branch_results.size();
        const bool reading = r.branches && index < r.branches->size();
        const auto prompt = r.prompt_tokens.size() + (reading ? (*r.branches)[index].tokens.size() : 0);
        fail_sample(diagnostics, r.id, token == ops::kSamplerNonFiniteToken, r.generated.size(),
                    numerical_prompt_context(prompt, r.reused, r.reuse_path, reading ? index + 1 : 0));
    }

    void fail(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        if (!request_error(error)) { std::rethrow_exception(error); }
        Slot& slot = slots.at(request->slot);
        if (slot.request == request) {
            slot.request = nullptr;
            if (instance.executor->paged_kv()) { instance.executor->reset(request->slot); }
            slot.fed.clear();
            slot.anchor.clear();
            slot.media.clear();
            slot.anchor_media.clear();
        }
        complete(request, std::move(error));
    }

    // The tokens `held` the prompt starts with, when its images among them are exactly
    // `held_media`.
    static std::uint32_t prefix_reuse(const std::vector<TokenId>& held,
                                      const std::vector<MediaMark>& held_media,
                                      const Request& prompt) {
        // A prompt's last token is fed, since its first sample needs the logits there; a
        // branched read's branches bring their own, so it can resume at its prompt's end.
        const auto& tokens     = prompt.prompt_tokens;
        const std::size_t most = prompt.branches ? tokens.size() : tokens.size() - 1;
        if (held.empty() || tokens.empty() || held.size() > most ||
            !std::equal(held.begin(), held.end(), tokens.begin())) {
            return 0;
        }
        std::size_t marks = 0;
        while (marks < prompt.media.size() && prompt.media[marks].begin < held.size()) { ++marks; }
        if (marks != held_media.size() ||
            !std::equal(held_media.begin(), held_media.end(), prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(held.size());
    }

    // The stored image that serves the most of the prompt, and how much.
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> find_stored(const Request& prompt) const {
        return store.best([&](const Store::Image& image) -> std::uint32_t {
            if (image.header.lora != prompt.lora_key) { return std::uint32_t(0); }
            if (image.header.loop_cd_off != prompt.loop_cd_off) { return 0; }
            return prefix_reuse(image.tokens, image.media, prompt);
        });
    }

    // The message checkpoint at a prompt step's end when the steps copy or read the experts
    // (MessageCheckpoint::on_steps); where they stay on the GPU, as placed.
    [[nodiscard]] std::uint32_t checkpoint_on_steps(std::uint32_t at,
                                                    std::span<const std::uint32_t> frontiers,
                                                    std::span<const ContextMediaMark> media,
                                                    std::uint32_t from) const {
        if (instance.model->expert_residency() == ExpertResidency::Device) { return at; }
        return MessageCheckpoint::on_steps(at, frontiers, media, instance.executor->prompt_step(),
                                           from);
    }

    // Where the prompt departs from what a sequence read (`held`, with `held_media`): their
    // common prefix, at most what prefix_reuse() allows, cut back to the start of a media unit it
    // would split; 0 when the media units before it differ.
    static std::uint32_t departure(const std::vector<TokenId>& held,
                                   const std::vector<MediaMark>& held_media,
                                   const Request& prompt) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty()) { return 0; }
        const std::size_t most =
            std::min(held.size(), prompt.branches ? tokens.size() : tokens.size() - 1);
        std::size_t at = std::size_t(
            std::mismatch(held.begin(), held.begin() + std::ptrdiff_t(most), tokens.begin()).first -
            held.begin());
        for (const MediaMark& mark : held_media) {
            if (mark.begin < at && at < mark.begin + mark.count) { at = mark.begin; }
        }
        std::size_t a = 0, b = 0;
        while (a < held_media.size() && held_media[a].begin < at) { ++a; }
        while (b < prompt.media.size() && prompt.media[b].begin < at) { ++b; }
        if (a != b || !std::equal(held_media.begin(), held_media.begin() + std::ptrdiff_t(a),
                                  prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(at);
    }

    // Where the prompt departs furthest into what any sequence or stored image read (departure).
    [[nodiscard]] std::uint32_t furthest_departure(const Request& r) const {
        std::uint32_t most = 0;
        for (const Slot& held : slots) {
            if (held.request && !held.request->reusable) { continue; }
            most = std::max(most, departure(held.fed, held.media, r));
        }
        for (const auto& image : store.images()) {
            most = std::max(most, departure(image.tokens, image.media, r));
        }
        return most;
    }

    // The state before r.departs (on MessageCheckpoint's grain), kept for the next request of the
    // conversation, which likely keeps the prefix up to there and departs after it, where no
    // rewind or checkpoint would serve it (#547): placed where the prompt resumes before that
    // departure. A prompt step ends there, so with the experts off the GPU the prompt passes them
    // once more.
    void place_departure(Request& r, std::uint32_t from) const {
        if (r.departure_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.departure_at));
            r.departure_at = 0;
        }
        std::uint32_t at = r.departs / MessageCheckpoint::kGrain * MessageCheckpoint::kGrain;
        for (const MediaMark& mark : r.media) {
            if (at > mark.begin && at < mark.begin + mark.count) { at = mark.begin; }
        }
        if (at <= from || at < kMinStoredTokens || at >= r.anchor_at || !image_pays(at)) {
            return;
        }
        for (const std::uint32_t other : kept_states(r)) {
            if (other + MessageCheckpoint::kSeparation > at &&
                at + MessageCheckpoint::kSeparation > other) {
                return;
            }
        }
        r.departure_at = at;
        r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
    }

    // The states a request keeps besides its checkpoint: the shared prefixes, and the anchor when
    // it moved inside the last message's closure.
    [[nodiscard]] static std::vector<std::uint32_t> kept_states(const Request& r) {
        std::vector<std::uint32_t> kept = r.shared_at;
        if (r.checkpoint_at != 0) {
            kept.erase(std::find(kept.begin(), kept.end(), r.checkpoint_at));
        }
        if (r.anchor_at < r.closed_at) {
            kept.insert(std::upper_bound(kept.begin(), kept.end(), r.anchor_at), r.anchor_at);
        }
        return kept;
    }

    // The message checkpoint on the prompt steps that run from `from`: placed when the request is
    // made (from 0) and again where its prompt resumes, whose steps would otherwise end on both
    // sides of a checkpoint placed for steps from 0 and add one.
    void place_checkpoint(Request& r, std::uint32_t from) const {
        const std::vector<std::uint32_t> kept = kept_states(r);
        if (r.checkpoint_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.checkpoint_at));
            r.checkpoint_at = 0;
        }
        if (r.message_checkpoint == 0) { return; }
        if (const std::uint32_t at = checkpoint_on_steps(r.message_checkpoint, kept, r.media, from);
            at > from && at >= kMinStoredTokens && at < r.anchor_at && image_pays(at) &&
            !std::binary_search(r.shared_at.begin(), r.shared_at.end(), at)) {
            r.checkpoint_at = at;
            r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
        }
    }

    // Whether a shared prefix or a checkpoint of `tokens` is worth an image: saving it and copying
    // it back take less time than computing its tokens again. The prompt's chunks end where such
    // images lie, so the answer depends on the prefix alone, never on what ran before or beside it:
    // a prompt computes in the same chunks, and to the same values, under any load.
    [[nodiscard]] bool image_pays(std::uint32_t tokens) const {
        const double copy =
            2.0 * double(instance.executor->image_bytes(tokens)) / kImageCopyBytesPerSecond;
        return double(tokens) * kPrefillSecondsPerToken > copy;
    }

    // Keeps the state of sequence `s` up to `tokens` (its live state, or its checkpoint `at`) in
    // the store, unless the store already holds that prefix or it is too short to be worth it.
    void store_image(std::uint32_t s, const std::vector<TokenId>& tokens,
                     const std::vector<MediaMark>& media,
                     const models::deepseek_v41::SequenceSnapshot* at, PrefixReusePath path) {
        if (!store.enabled()) { return; }
        const bool frontier = path == PrefixReusePath::SharedStablePrefix ||
                              path == PrefixReusePath::PrivateLongAnchor;
        if (frontier ? !image_pays(static_cast<std::uint32_t>(tokens.size()))
                     : tokens.size() < kMinStoredTokens) {
            return;
        }
        auto& executor      = *instance.executor;
        const auto position = at != nullptr ? at->position : executor.position(s);
        if (position != tokens.size()) { return; } // the state holds other tokens
        store.trim(lineages[s], executor.take_image_floor(s));
        const auto bytes = store.put(
            tokens, media, path, position, lineages[s],
            [&](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
                return executor.save_image(s, at, pages, page_bytes, first);
            },
            ImageAdmission::BestEffort, executor.lora_key(s));
        if (!bytes) { return; }
        std::lock_guard lock(stats_mutex);
        stats.state_d2h_count += 1;
        stats.state_d2h_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // Keeps what sequence `s` holds before its state goes: the prefix its last prompt's turn
    // closed at, and where it ended.
    void retire(std::uint32_t s) {
        Slot& slot          = slots[s];
        const bool anchored = !slot.anchor.empty() && slot.anchor.size() <= slot.fed.size() &&
                              std::equal(slot.anchor.begin(), slot.anchor.end(), slot.fed.begin());
        if (anchored) {
            store_image(s, slot.anchor, slot.anchor_media, &slot.snapshot,
                        slot.anchor_path);
        }
        // A request stopped inside a prefill step leaves the decoder blocks' state incomplete.
        if (slot.fed != slot.anchor && !slot.disposable && instance.executor->resumable(s)) {
            store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
        }
    }

    // The store's identity of sequence `s`'s state: the LoRA scales it was computed with.
    [[nodiscard]] ContextImageIdentity state_identity(std::uint32_t s, std::nullptr_t) const {
        return instance.executor->lora_key(s);
    }

    // Loads the stored image of `tokens` into sequence `s`; false when the store no longer holds
    // it.
    bool restore_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                        const std::vector<MediaMark>& media, const ContextImageIdentity& identity) {
        auto& executor   = *instance.executor;
        const auto bytes = store.load(
            tokens, media, lineages[s],
            [&](const models::deepseek_v41::SequenceImage& header,
                std::span<std::byte* const> pages,
                std::size_t page_bytes) { executor.load_image(s, header, pages, page_bytes); },
            identity);
        if (!bytes) { return false; }
        std::lock_guard lock(stats_mutex);
        stats.state_h2d_count += 1;
        stats.state_h2d_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
        return true;
    }

    // Sequence `s` resumes from the stored image of `tokens` and `media`, as a request would;
    // false when the store no longer holds it.
    bool resume_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                       const std::vector<MediaMark>& media, const ContextImageIdentity& identity) {
        auto& executor = *instance.executor;
        const auto n   = static_cast<std::uint32_t>(tokens.size());
        if (!context_fits(s, n)) {
            throw std::invalid_argument(std::string(executor.paged_kv()
                                                        ? "the KV page pool"
                                                        : "the shared attention caches") +
                                        " has no room for the session beside the running requests");
        }
        hold_context(s, n);
        if (!restore_stored(s, tokens, media, identity)) { return false; }
        if (executor.paged_kv()) {
            executor.trim_pages(s, static_cast<std::uint32_t>(tokens.size()));
        }
        Slot& slot = slots[s];
        slot.fed   = tokens;
        slot.media = media;
        slot.anchor.clear();
        slot.anchor_media.clear();
        slot.disposable = false;
        return true;
    }

    // Sequence `s` holds nothing.
    void clear_session(std::uint32_t s) {
        instance.executor->reset(s);
        forget(slots[s]);
    }

    // Idle sequence `s` gives its KV pages back, what it holds going to the store first.
    void release(std::uint32_t s) {
        if (reuse_prefixes) { retire(s); }
        clear_session(s);
    }

    // The positions request `r` can write (runtime/engine/kv_page_pool.h).
    [[nodiscard]] std::uint32_t grant(const Request& r) const {
        const auto& options = instance.executor->options();
        return runtime::kv_page_grant(static_cast<std::uint32_t>(r.prompt_tokens.size()),
                                      r.options.execution.requested_output_tokens, max_context,
                                      std::max(options.draft_tokens, options.lookup_tokens));
    }

    // The sequences may share their attention caches' room: the pages of a KV page pool
    // (--kv-page-budget, runtime/engine/kv_page_pool.h), or the growing compressed caches beside an
    // elastic expert cache (Executor::shared_bytes, runtime/engine/shared_context.h). A request
    // holds the rows of its grant while it runs, and an idle sequence keeps its rows until a grant
    // needs them. Whether sequence `s` can hold `positions` beside the running requests' grants,
    // the idle sequences giving theirs back; always true where nothing is shared.
    [[nodiscard]] bool context_fits(std::uint32_t s, std::uint32_t positions) const {
        const auto& executor = *instance.executor;
        if (executor.paged_kv()) { return runtime::kv_pages_fit(executor, slots, s, positions); }
        return runtime::shared_context_fits(executor, slots, s, positions,
                                            [&](const Request& q) { return grant(q); });
    }

    // Gives sequence `s` room for its first `positions` positions, taking it from the idle
    // sequences, the least recently used first: what each holds goes to the store before its rows.
    void hold_context(std::uint32_t s, std::uint32_t positions) {
        auto& executor  = *instance.executor;
        const auto give = [&](std::uint32_t i) { release(i); };
        if (executor.paged_kv()) {
            runtime::grant_kv_pages(executor, slots, s, positions, give);
            return;
        }
        runtime::hold_shared_context(executor, slots, s, positions,
                                     [&](const Request& q) { return grant(q); }, give);
    }

    static void forget(Slot& slot) {
        slot.hold_tokens = 0;
        slot.fed.clear();
        slot.anchor.clear();
        slot.media.clear();
        slot.anchor_media.clear();
    }

    // The tokens of `prompt` that sequence `s` holds: its live state when complete (not stopped
    // inside a prefill step), or its checkpoint at its last prompt's anchor.
    [[nodiscard]] std::uint32_t live_reuse(std::uint32_t s, const Request& prompt) const {
        const Slot& slot = slots[s];
        return instance.executor->resumable(s) && same_loop_cd(s, prompt)
                   ? prefix_reuse(slot.fed, slot.media, prompt)
                   : 0;
    }

    // Whether sequence s's states ran with LoopCD-Hidden on or off as the prompt runs (its live
    // state and its checkpoint alike: restoring the checkpoint keeps the sequence's setting).
    [[nodiscard]] bool same_loop_cd(std::uint32_t s, const Request& prompt) const {
        return instance.executor->lora_key(s) == prompt.lora_key &&
               instance.executor->loop_cd_off(s) == prompt.loop_cd_off;
    }

    // The reuse path of an anchor at the request's anchor_at: its turn closure before the prompt's
    // end, else the end, which the template keeps for a next turn.
    static PrefixReusePath anchor_path(const Request& r) {
        return r.anchor_at < r.prompt_tokens.size() ? PrefixReusePath::PrivateTurnClosure
                                                   : PrefixReusePath::PrivateResponseReplay;
    }

    [[nodiscard]] std::uint32_t reuse(std::uint32_t s, const Request& prompt) const {
        if (!reuse_prefixes || !prompt.reusable || !same_loop_cd(s, prompt)) { return 0; }
        return std::max(live_reuse(s, prompt),
                        prefix_reuse(slots[s].anchor, slots[s].anchor_media, prompt));
    }

    // Moves queued requests into free sequences; returns whether a request left the queue.
    bool admit() {
        bool moved = false;
        for (;;) {
            std::optional<std::uint32_t> best;
            std::shared_ptr<Request> request;
            {
                std::lock_guard lock(queue_mutex);
                if (pending.empty()) { return moved; }
                for (std::uint32_t s = 0; s < slots.size(); ++s) {
                    if (slots[s].request) { continue; }
                    if (!best) {
                        best = s;
                        continue;
                    }
                    const Request& prompt = *pending.front();
                    const auto candidate  = reuse(s, prompt);
                    const auto current   = reuse(*best, prompt);
                    if (candidate > current ||
                        (candidate == current && slots[s].last_used < slots[*best].last_used)) {
                        best = s;
                    }
                }
                if (!best) { return moved; }
                if (Clock::now() <= pending.front()->deadline &&
                    !context_fits(*best, grant(*pending.front()))) {
                    return moved;
                }
                request = std::move(pending.front());
                pending.pop_front();
                moved = true;
            }
            if (Clock::now() > request->deadline) {
                complete(request, std::make_exception_ptr(
                                      RequestError(RequestErrorKind::QueueTimeout,
                                                   "inference request expired in the queue")));
                continue;
            }
            try {
                begin(request, *best);
            } catch (...) { fail(request, std::current_exception()); }
        }
    }

    void begin(const std::shared_ptr<Request>& request, std::uint32_t s) {
        Request& r          = *request;
        Slot& slot          = slots[s];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        r.slot              = s;
        if (prompt_n == 0) { throw std::invalid_argument("prepared prompt is empty"); }
        if (prompt_n > max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prepared prompt exceeds Engine max_context");
        }
        hold_context(s, grant(r));
        r.admitted           = Clock::now();
        // Resume from the sequence's live state when the prompt continues it, else from its
        // checkpoint at the end of its last prompt when the prompt continues that, else from the
        // longest prefix the store keeps; what the sequence held goes to the store first.
        std::uint32_t reused = 0;
        r.departs            = reuse_prefixes && r.reusable ? furthest_departure(r) : 0;
        if (reuse_prefixes && r.reusable) {
            const std::uint32_t live     = live_reuse(s, r);
            const std::uint32_t anchored =
                same_loop_cd(s, r) ? prefix_reuse(slot.anchor, slot.anchor_media, r) : 0;
            const auto [image, from_store] = find_stored(r);
            if (from_store > std::max(live, anchored)) {
                std::vector<TokenId> tokens  = store.images()[image].tokens;
                std::vector<MediaMark> media = store.images()[image].media;
                const PrefixReusePath path   = store.images()[image].path;
                retire(s);
                // Retiring may have dropped or moved the image: restore_stored finds it again.
                if (restore_stored(s, tokens, media, r.lora_key)) {
                    slot.fed   = std::move(tokens);
                    slot.media = std::move(media);
                    slot.anchor.clear();
                    slot.anchor_media.clear();
                    reused       = from_store;
                    r.reuse_path = path;
                }
            } else if (anchored > live) {
                if (slot.fed != slot.anchor && !slot.disposable &&
                    slot.anchor_path != PrefixReusePath::PrivateResponseReplay &&
                    instance.executor->resumable(s)) {
                    store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
                }
                executor.restore(s, slot.snapshot);
                slot.fed     = slot.anchor;
                slot.media   = slot.anchor_media;
                reused       = anchored;
                r.reuse_path = slot.anchor_path;
            } else if (live > 0) {
                reused       = live;
                r.reuse_path = PrefixReusePath::PrivateEndpoint;
            }
        }
        if (reused == 0) {
            if (reuse_prefixes) { retire(s); }
            executor.reset(s, /*keep_pages=*/executor.paged_kv());
            slot.fed.clear();
            slot.anchor.clear();
            slot.media.clear();
            slot.anchor_media.clear();
        }
        // retire() and restore_stored() have read the former prefix: what the grant does not
        // cover goes back.
        if (executor.paged_kv()) { executor.trim_pages(s, grant(r)); }
        // The sequence runs LoopCD-Hidden as the prompt does from here on.
        executor.set_loop_cd(s, !r.loop_cd_off);
        executor.set_lora(s, r.lora_scales, r.lora_key);
        slot.request     = request;
        slot.hold_tokens = 0;
        slot.last_used   = ++use_clock;
        slot.disposable  = r.disposable;
        r.reused = r.prefilled = reused;
        r.seen_publication = store.publication();
        place_departure(r, reused);
        if (reused > 0 || r.departure_at != 0) { place_checkpoint(r, reused); }
        if (drafts > 0) {
            r.speculative.enabled      = true;
            r.speculative.draft_window = drafts;
            r.speculative.accepted_per_position.assign(drafts, 0);
            if (dspark_block != 0) { r.speculative.backend = SpeculativeBackend::DSpark; }
            if (dspine) { r.speculative.backend = SpeculativeBackend::DSpine; }
        }
        r.prefill_start        = Clock::now();
        r.progress             = r.prefill_start;
        r.constrained          = r.output.grammar_state() != nullptr;
        if (r.constrained) { schedule_mask(r); } // the first token's, while the prompt prefills
        {
            std::lock_guard lock(stats_mutex);
            stats.reused_prompt_tokens += reused;
        }
        if (r.consumer_mode == OutputConsumerMode::Streaming) {
            {
                std::lock_guard lock(r.mutex);
                r.stream_start =
                    GenerationStart{.prompt = r.prompt_summary, .reused_prompt_tokens = reused};
            }
            r.cv.notify_all();
        }
    }

    // The shortest remaining prompt first, so a short or cached request is not held behind a
    // long one; ties go to the earlier request.
    static bool prefills_before(const Request& a, const Request& b) {
        const auto priority = [](const Request& r) {
            return PrefillPriority::prompt(r.prompt_tokens.size(), r.prefilled, r.id);
        };
        return priority(a) < priority(b);
    }

    // One prompt chunk or one decode round; false when there was nothing to run (every active
    // request waits for its grammar mask).
    bool step() {
        std::shared_ptr<Request> prefilling;
        bool decoding = false;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            if (slot.request->decoding) {
                // A request runs a decode step unless its kept logits still wait for their mask.
                decoding = decoding || !slot.request->awaiting_sample || mask_ready(*slot.request);
            } else if (!prefilling || prefills_before(*slot.request, *prefilling)) {
                prefilling = slot.request;
            }
        }
        if (prefilling && (!decoding || decode_run >= decode_rounds_before(*prefilling))) {
            decode_run = 0;
            try {
                shared_prefill_step(prefilling);
            } catch (...) { fail(prefilling, std::current_exception()); }
            return true;
        }
        if (!decoding) { return false; }
        decode_run += decode_run != UINT32_MAX;
        decode_step();
        return true;
    }

    // The prompt tokens the request's next prefill step computes.
    [[nodiscard]] std::uint32_t prefill_step_tokens(const Request& r) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.branches && r.prefilled == prompt_n) {
            const std::size_t left =
                (*r.branches)[r.branch_results.size()].tokens.size() - r.branch_fed;
            return static_cast<std::uint32_t>(
                std::min<std::size_t>(left, instance.executor->options().prefill_chunk));
        }
        // A scored prompt keeps no state on the way, and each of its steps' columns is a record.
        if (r.scores_prompt) { return std::min(prompt_scores->columns(), prompt_n - r.prefilled); }
        return prefill_extent(r, r.prefilled).tokens;
    }

    // A prompt step from position `from`: the tokens it computes, and the position its run of
    // steps ends at (the anchor, the next shared prefix or the prompt's end), whose state is kept.
    struct PrefillExtent {
        std::uint32_t tokens = 0, until = 0;
    };

    [[nodiscard]] PrefillExtent prefill_extent(const Request& r, std::uint32_t from) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        std::uint32_t until = from < r.anchor_at ? r.anchor_at : prompt_n;
        for (const std::uint32_t frontier : r.shared_at) {
            if (frontier > from) {
                until = std::min(until, frontier);
                break;
            }
        }
        return {std::min(instance.executor->prompt_step(), until - from), until};
    }

    // A flag for each prompt position in [begin, end) an image's span takes (empty: none does).
    [[nodiscard]] static std::vector<std::uint8_t> image_flags(const Request& r, std::uint32_t begin,
                                                               std::uint32_t end) {
        std::vector<std::uint8_t> flags;
        if (r.media.empty()) { return flags; }
        const auto& data = models::qwen3_5::PreparedPromptAccess::view(r.prompt);
        for (const auto& item : data.vision_items) {
            for (const auto& span : item.token_spans) {
                const std::size_t first = std::max<std::size_t>(span.begin, begin);
                const std::size_t last  = std::min<std::size_t>(span.begin + span.count, end);
                if (first >= last) { continue; }
                if (flags.empty()) { flags.assign(end - begin, 0); }
                std::fill(flags.begin() + std::ptrdiff_t(first - begin),
                          flags.begin() + std::ptrdiff_t(last - begin), std::uint8_t(1));
            }
        }
        return flags;
    }

    // Decode rounds that run before a prefill step while other requests generate: the configured
    // rounds per full chunk, proportionally fewer (at least one) before a shorter step, so a short
    // prompt is not held behind a long chunk's worth of decode rounds.
    [[nodiscard]] std::uint32_t decode_rounds_before(const Request& r) const {
        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,
                             prefill_step_tokens(r));
    }

    void push_events(Request& r, models::qwen3_5::PublishedOutput published,
                     std::optional<GenerationTimingObservation> timing) {
        const bool streaming               = r.consumer_mode == OutputConsumerMode::Streaming;
        std::vector<TokenLogprob> logprobs = r.output.take_content_logprobs();
        if (published.empty() && !timing && logprobs.empty()) { return; }
        if (streaming && !logprobs.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : published) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content == nullptr) {
                published.push_back(OutputDelta{.channel = OutputChannel::Content});
                content = &published.back();
            }
            content->logprobs = logprobs;
        }
        {
            std::lock_guard lock(r.mutex);
            if (streaming && timing) { r.events.emplace_back(*timing); }
            for (OutputDelta& delta : published) {
                (delta.channel == OutputChannel::Reasoning ? r.reasoning : r.content) += delta.text;
                if (streaming) { r.events.emplace_back(std::move(delta)); }
            }
            r.content_logprobs.insert(r.content_logprobs.end(),
                                      std::make_move_iterator(logprobs.begin()),
                                      std::make_move_iterator(logprobs.end()));
        }
        if (streaming) { r.cv.notify_all(); }
    }

    void sample(std::span<const SampleRow> rows, std::int32_t purpose, std::span<TokenId> out,
                std::span<runtime::RawTokenLogprob> logprobs, const Tensor* source = nullptr) {
        const cudaStream_t stream = instance.executor->head_stream();
        const std::size_t n       = rows.size();
        auto* configs             = static_cast<ops::SamplingConfig*>(host_sample->data());
        auto* positions           = reinterpret_cast<std::int32_t*>(configs + slots.size());
        auto* tokens              = positions + slots.size();
        bool masked               = false;
        for (std::size_t b = 0; b < n; ++b) {
            const SampleRow& row = rows[b];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (row.mask != nullptr) {
                auto* words = static_cast<std::uint32_t*>(host_mask->data()) + b * mask_words();
                std::copy_n(row.mask, mask_words(), words);
                config.token_mask =
                    static_cast<const std::uint32_t*>(token_mask.p) + b * mask_words();
                config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                masked                   = true;
            }
            configs[b]   = config;
            positions[b] = static_cast<std::int32_t>(row.position);
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       n * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sample_config.p, configs, n * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sample_position.p, positions, n * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const auto width = static_cast<std::int32_t>(n);
        Tensor sampled(sample_out.p, DType::I32, {width});
        const Tensor logical(sample_position.p, DType::I32, {width});
        const Tensor logits =
            source != nullptr ? *source : instance.executor->logits(static_cast<std::uint32_t>(n));
        const auto* device_configs = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const bool gather = std::any_of(rows.begin(), rows.end(),
                                        [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = n * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values =
            reinterpret_cast<float*>(host_ids + slots.size() * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, 1, width});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, 1, width});
            Tensor lse(logprob_lse.p, DType::FP32, {1, width});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], 1, width}), device_configs, nullptr,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        auto* readout_host_ids = static_cast<std::int32_t*>(host_readout->data());
        auto* readout_host_values =
            reinterpret_cast<float*>(readout_host_ids + slots.size() * kMaximumReadoutTokens);
        const bool read = std::any_of(rows.begin(), rows.end(),
                                      [](const SampleRow& row) { return row.readout != nullptr; });
        if (read) {
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                std::copy(rows[b].readout->begin(), rows[b].readout->end(),
                          readout_host_ids + b * kMaximumReadoutTokens);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_ids.p, readout_host_ids,
                                       n * kMaximumReadoutTokens * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                const auto offset = b * kMaximumReadoutTokens;
                const Tensor ids(static_cast<std::int32_t*>(readout_ids.p) + offset, DType::I32,
                                 {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                Tensor values(static_cast<float*>(readout_values.p) + offset, DType::FP32,
                              {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                ops::readout_logprobs(logits.slice(1, static_cast<std::int32_t>(b), 1), ids,
                                      static_cast<std::int32_t>(rows[b].readout->size()),
                                      static_cast<std::int32_t>(domain), values, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_host_values, readout_values.p,
                                       n * kMaximumReadoutTokens * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        {
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, static_cast<std::int32_t>(domain), device_configs,
                        logical, purpose, *sample_workspace, stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens, sample_out.p, n * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();
        for (std::size_t b = 0; b < n; ++b) {
            std::int32_t token = tokens[b];
            if (b == 0 && runtime::consume_armed_numerical_fault(
                              purpose == ops::kSamplePurposePrefill
                                  ? runtime::armed_prefill_numerical_faults
                                  : runtime::armed_decode_numerical_faults)) {
                token = ops::kSamplerNonFiniteToken; // the verification seam of worker_fault.h
            }
            if (token < 0 || std::uint32_t(token) >= domain) {
                // Non-finite logits (the sampler's marker) or an id outside the vocabulary: the
                // row's request ends where it takes the token (throw_numerical_failure).
                // Keep invalid IDs distinct from the sampler's non-finite marker.
                out[b] = token == ops::kSamplerNonFiniteToken ? token : kInvalidSampleId;
                continue;
            }
            out[b] = token;
            if (!rows[b].logprobs) { continue; }
            runtime::RawTokenLogprob& record = logprobs[b];
            record = runtime::RawTokenLogprob{.id = token, .logprob = kLogprobSentinel};
            for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
                const std::size_t slot = b * kMaximumTokenLogprobs + k;
                record.top_ids[k]      = host_ids[slot];
                record.top_values[k]   = host_values[slot];
                if (host_ids[slot] == token) { record.logprob = host_values[slot]; }
            }
            if (rows[b].readout != nullptr) {
                record.readout_count = static_cast<std::uint32_t>(rows[b].readout->size());
                std::copy_n(readout_host_values + b * kMaximumReadoutTokens, record.readout_count,
                            record.readout_values.begin());
            }
        }
    }

    [[nodiscard]] SampleRow sample_row(Request& r) {
        const auto& exec = r.options.execution;
        if (!r.post_thinking && exec.post_thinking_sampling && r.output.reasoning_closed()) {
            r.post_thinking = true;
        }
        return SampleRow{.params = r.post_thinking ? &*exec.post_thinking_sampling : &exec.sampling,
                         .position         = r.position,
                         .slot             = r.slot,
                         .counts           = r.penalties,
                         .exempt_penalties = r.output.in_tool_call(),
                         .logprobs         = exec.logprobs,
                         .mask     = r.mask ? r.mask->masks() : nullptr,
                         .readout  = exec.logprobs && !exec.readout_tokens.empty() &&
                                             r.first_token == Clock::time_point{}
                                         ? &exec.readout_tokens
                                         : nullptr};
    }

    // --expert-profile-out: every route since warm-up, rewritten at each request boundary.
    void save_expert_profile() {
        if (instance.record_profile.empty()) { return; }
        models::write_expert_profile(instance.record_profile, instance.model->info().artifact_id,
                                     instance.executor->expert_totals());
    }

    void finish(const std::shared_ptr<Request>& request, FinishReason reason) {
        save_expert_profile();
        Request& r = *request;
        GenerationResult result;
        result.prompt              = r.prompt_summary;
        result.generated_token_ids = std::move(r.generated);
        {
            std::lock_guard lock(r.mutex);
            result.content          = std::move(r.content);
            result.reasoning        = std::move(r.reasoning);
            result.content_logprobs = std::move(r.content_logprobs);
        }
        result.prompt_logprobs = std::move(r.prompt_logprobs);
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = r.last_token = now; }
        if (r.prefill_end == Clock::time_point{}) { r.prefill_end = now; }
        result.tool_calls                      = r.output.take_tool_calls();
        result.tool_call_parse                 = r.output.tool_call_parse_diagnostics();
        result.reasoning_tokens                = r.output.reasoning_tokens();
        result.finish_reason                   = reason;
        result.matched_stop_string             = r.output.matched_stop_string();
        result.thinking                        = r.output.thinking_stats();
        result.bad_words                       = r.output.bad_words_stats();
        result.thinking.post_thinking_sampling = r.post_thinking;
        result.reused_prompt_tokens            = r.reused;
        result.prefix_reuse_path               = r.reuse_path;
        result.branches                        = std::move(r.branch_results);
        if (drafts > 0) { result.speculative = r.speculative; }
        result.timings.prepare_seconds         = r.prepare_seconds;
        result.timings.vision_seconds          = r.vision_seconds;
        result.timings.prefill_seconds = seconds(r.prefill_start, r.prefill_end) - r.vision_seconds;
        result.timings.decode_seconds          = seconds(r.prefill_end, r.last_token);
        result.timings.first_token_seconds = r.prepare_seconds + seconds(r.submitted, r.first_token);
        if (r.observation.phase_timings) {
            result.timings.prompt_wall_seconds     = seconds(r.admitted, r.first_token);
            result.timings.generation_wall_seconds = seconds(r.first_token, r.last_token);
        }
        result.timings.total_seconds = r.prepare_seconds + seconds(r.submitted, now);
        Slot& held = slots.at(r.slot);
        if (reuse_prefixes && !r.reusable) { forget(held); }
        if (instance.executor->paged_kv()) {
            instance.executor->trim_pages(
                r.slot, static_cast<std::uint32_t>(std::max(held.fed.size(), held.anchor.size())));
        }
        held.request = nullptr;
        // The session the sequence keeps, which /slots lists under this slot.
        if (!held.fed.empty()) {
            result.slot           = static_cast<std::int32_t>(r.slot);
            result.session_digest = session_digest(held.fed);
        }
        complete(request, std::move(result));
    }

    void finish_now(const std::shared_ptr<Request>& request, FinishReason reason) {
        (void)request->output.preview_terminal(reason);
        push_events(*request, request->output.commit_preview(), std::nullopt);
        finish(request, reason);
    }

    // Finishes the request once its sequence holds what its tokens leave: at once when it does
    // (`committed`), else after the speculative round's commit (finish_after_commit).
    void finish_committed(const std::shared_ptr<Request>& request, FinishReason reason,
                          bool committed) {
        if (committed) {
            finish(request, reason);
        } else {
            request->finish_after_commit = reason;
        }
    }

    // Before the first step, take a longer match a peer published since admission.
    // Return no step if the request has ended or has run its branch step.
    std::optional<std::uint32_t> begin_prefill(const std::shared_ptr<Request>& request) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.cancelled.load(std::memory_order_acquire)) {
            finish_now(request, FinishReason::Cancelled);
            return std::nullopt;
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.reused &&
            r.seen_publication != store.publication()) {
            r.seen_publication = store.publication();
            const auto [image, from_store] = find_stored(r);
            if (from_store > r.reused) {
                const auto additional = from_store - r.reused;
                auto tokens = store.images()[image].tokens;
                auto media  = store.images()[image].media;
                const auto path = store.images()[image].path;
                if (restore_stored(r.slot, tokens, media, r.lora_key)) {
                    forget(slot);
                    slot.fed     = std::move(tokens);
                    slot.media   = std::move(media);
                    r.reuse_path = path;
                    r.reused = r.prefilled = from_store;
                    place_departure(r, from_store);
                    place_checkpoint(r, from_store);
                    std::lock_guard lock(stats_mutex);
                    stats.reused_prompt_tokens += additional;
                }
            }
        }
        if (r.branches && r.prefilled == prompt_n) {
            branch_step(request);
            return std::nullopt;
        }
        const std::uint32_t n = prefill_step_tokens(r);
        if (n == 0) { throw std::logic_error("deepseek_v41: an empty prefill step"); }
        return n;
    }

    void prefill_step(const std::shared_ptr<Request>& request) {
        const std::optional<std::uint32_t> n = begin_prefill(request);
        if (n) { feed_prompt(request, *n); }
    }

    // Runs the request's next `n` prompt tokens alone, then ends the step.
    void feed_prompt(const std::shared_ptr<Request>& request, std::uint32_t n) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        // A branched read's last chunk takes the first branches into its pass when the first fits
        // beside it: the sequence keeps the chunk's rows and the branches run from its end. A
        // span's branches run in the steps after it.
        std::vector<TokenId> branch_tokens;
        std::vector<std::uint32_t> lengths;
        if (r.branches && r.prefilled + n == prompt_n && n < executor.options().prefill_chunk) {
            next_branches(r, executor.options().prefill_chunk - n, branch_tokens, lengths);
        }
        if (r.scores_prompt) {
            // Every token of a scored prompt's step leaves its logits; the last one's at the
            // prompt's end draw the first token as an ordinary prompt's single column does.
            executor.forward(r.slot, chunk, n);
            NINFER_CUDA_STAGE("prefill");
            score_prompt(r, n);
            end_prefill(request, n, n - 1, n);
            return;
        }
        if (lengths.empty()) {
            // Logits at the prompt's end only. The executor runs the blocks past the last key-value
            // source over the rows the state at `until` depends on (--prefill-tail), and reads the
            // next step's Engram rows while this one computes.
            const std::uint32_t after = r.prefilled + n;
            std::span<const TokenId> next;
            std::vector<std::uint8_t> next_images;
            if (after < prompt_n) {
                const std::uint32_t m = prefill_extent(r, after).tokens;
                next        = std::span<const TokenId>(r.prompt_tokens).subspan(after, m);
                next_images = image_flags(r, after, after + m);
            }
            executor.forward(r.slot, chunk, after == prompt_n ? 1 : 0,
                             chunk_images(r, r.prefilled, after), prefill_extent(r, r.prefilled).until,
                             {next, next_images});
            NINFER_CUDA_STAGE("prefill");
        } else {
            executor.forward_prompt_branches(r.slot, chunk, branch_tokens, lengths);
        }
        end_prefill(request, n, 0, 1, lengths);
    }

    // The records of the prompt tokens that the `n` logits columns of a scored prompt's step
    // predict, before end_prefill() counts the step: column j predicts token r.prefilled + j + 1
    // (PromptScores). The last column of the prompt's last step predicts the first generated
    // token, which finish_prompt() draws.
    void score_prompt(Request& r, std::uint32_t n) {
        auto& executor             = *instance.executor;
        const std::size_t prompt_n = r.prompt_tokens.size();
        std::vector<runtime::RawTokenLogprob> raw;
        if (r.prefilled == 0) {
            r.prompt_logprobs.reserve(prompt_n);
            raw.push_back(runtime::PromptScores::first(r.prompt_tokens.front()));
        }
        if (const std::size_t scored = std::min<std::size_t>(n, prompt_n - r.prefilled - 1)) {
            prompt_scores->read(executor.logits(n),
                                std::span<const TokenId>(r.prompt_tokens)
                                    .subspan(r.prefilled + 1, scored),
                                executor.head_stream(), raw);
            executor.check_experts();
        }
        for (const runtime::RawTokenLogprob& record : raw) {
            r.prompt_logprobs.push_back(instance.frontend.token_logprob(record));
        }
    }

    // A prompt without branches or images, whose step may share a pass with other prompts'. A
    // scored prompt runs alone: its steps keep a column per token.
    [[nodiscard]] static bool plain_prompt(const Request& r) {
        return !r.branches && r.media.empty() && !r.scores_prompt;
    }

    // A prompt step of `lead` that also takes the steps of other plain prompts that are prefilling,
    // in prefills_before order, while they fit one prompt chunk (Executor::forward_pieces): their
    // rows go through every block's mixes, products, routers and experts in one call, so a burst of
    // short prompts reads the weights (and copies the missing experts) once instead of once a
    // prompt, and each first token comes after one pass instead of one pass and its decode rounds a
    // prompt. A step that does not end its prompt may take the room left, at least kMinSharedPiece
    // tokens. A prompt that could start from the prefix a packed prompt is about to store waits for
    // it. A step of a prompt span runs alone.
    void shared_prefill_step(const std::shared_ptr<Request>& lead) {
        auto& executor = *instance.executor;
        if (!plain_prompt(*lead)) {
            prefill_step(lead);
            return;
        }
        const std::optional<std::uint32_t> lead_n = begin_prefill(lead);
        if (!lead_n) { return; }
        const std::uint32_t chunk = executor.options().prefill_chunk;
        // Under a prefill tail only steps whose decoder blocks run every row share a pass: a
        // short prompt's, not an early chunk of a long one.
        const auto every_row = [&](const Request& r, std::uint32_t n) {
            return executor.runs_every_row(r.slot, n, r.prefilled + n == r.prompt_tokens.size(),
                                           prefill_extent(r, r.prefilled).until);
        };
        if (!every_row(*lead, *lead_n)) {
            feed_prompt(lead, *lead_n);
            return;
        }
        struct Packed {
            std::shared_ptr<Request> request;
            std::uint32_t tokens = 0;
        };
        std::vector<Packed> packed{{lead, *lead_n}};
        std::uint32_t total = *lead_n;
        std::vector<std::shared_ptr<Request>> candidates;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request != lead && !slot.request->decoding &&
                plain_prompt(*slot.request)) {
                candidates.push_back(slot.request);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return prefills_before(*a, *b); });
        const auto shares_store = [&](const Request& r) {
            if (!reuse_prefixes || !r.reusable) { return false; }
            const auto frontier = store.next_frontier(r.shared_at, r.prefilled, r.reused);
            if (frontier == 0) { return false; }
            return std::any_of(packed.begin(), packed.end(), [&](const Packed& p) {
                const Request& q = *p.request;
                return q.reusable && q.lora_key == r.lora_key && q.prefilled < frontier &&
                       q.loop_cd_off == r.loop_cd_off &&
                       std::binary_search(q.shared_at.begin(), q.shared_at.end(), frontier) &&
                       std::equal(r.prompt_tokens.begin(), r.prompt_tokens.begin() + frontier,
                                  q.prompt_tokens.begin());
            });
        };
        for (const auto& request : candidates) {
            if (total + kMinSharedPiece > chunk) { break; }
            if (shares_store(*request)) { continue; }
            std::optional<std::uint32_t> n;
            try {
                n = begin_prefill(request);
            } catch (...) {
                fail(request, std::current_exception());
                continue;
            }
            if (!n) { continue; }
            const auto left = static_cast<std::uint32_t>(request->prompt_tokens.size()) -
                              request->prefilled;
            if (*n > chunk - total) {
                // Only a step that does not end its prompt is cut to the room left.
                if (*n == left) { continue; }
                n = chunk - total;
            }
            if (!every_row(*request, *n)) { continue; }
            packed.push_back({request, *n});
            total += *n;
        }
        if (packed.size() == 1) {
            feed_prompt(lead, *lead_n);
            return;
        }
        std::vector<models::deepseek_v41::PromptPiece> pieces;
        std::vector<std::uint32_t> columns;
        std::uint32_t rows = 0;
        for (const Packed& p : packed) {
            const Request& r = *p.request;
            const bool ends  = r.prefilled + p.tokens == r.prompt_tokens.size();
            pieces.push_back(
                {.sequence = r.slot,
                 .tokens   = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, p.tokens),
                 .logits   = ends,
                 .state_at = prefill_extent(r, r.prefilled).until});
            columns.push_back(ends ? rows++ : 0);
        }
        try {
            executor.forward_pieces(pieces);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (std::size_t i = 1; i < packed.size(); ++i) { fail(packed[i].request, error); }
            throw;
        }
        {
            std::lock_guard lock(stats_mutex);
            ++stats.shared_prefill_passes;
            stats.shared_prefill_requests += packed.size();
        }
        for (std::size_t i = 0; i < packed.size(); ++i) {
            try {
                end_prefill(packed[i].request, packed[i].tokens, columns[i], std::max(rows, 1U));
            } catch (...) { fail(packed[i].request, std::current_exception()); }
        }
    }

    // After the request's next `n` prompt tokens ran (their logits, when they end the prompt, in
    // column `column` of `rows`; with `lengths`, the first branches beside them): its bookkeeping,
    // a stored prefix or anchor where the step ends at one, and at the prompt's end its first token.
    void end_prefill(const std::shared_ptr<Request>& request, std::uint32_t n, std::uint32_t column,
                     std::uint32_t rows, std::span<const std::uint32_t> lengths = {}) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        for (const MediaMark& mark : r.media) {
            if (mark.begin >= r.prefilled && mark.begin < r.prefilled + n) {
                slot.media.push_back(mark);
            }
        }
        r.prefilled += n;
        r.progress = Clock::now();
        count_prefill(r, r.prefilled - r.reused, r.progress);
        if (reuse_prefixes && r.reusable &&
            std::binary_search(r.shared_at.begin(), r.shared_at.end(), r.prefilled)) {
            store_image(r.slot, slot.fed, slot.media, nullptr,
                        r.prefilled == r.checkpoint_at || r.prefilled == r.departure_at
                            ? PrefixReusePath::PrivateLongAnchor
                            : PrefixReusePath::SharedStablePrefix);
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.anchor_at) {
            executor.snapshot(r.slot, slot.snapshot);
            slot.anchor_path = anchor_path(r);
            slot.anchor       = slot.fed;
            slot.anchor_media = slot.media;
        }
        if (r.observation.prompt_progress) {
            CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
            executor.check_experts();
            {
                std::lock_guard lock(r.mutex);
                r.stream_progress =
                    PromptProgress{.total_prompt_tokens     = prompt_n,
                                   .reused_prompt_tokens    = r.reused,
                                   .processed_prompt_tokens = r.prefilled,
                                   .elapsed_ns = elapsed_ns(r.admitted, Clock::now())};
            }
            r.cv.notify_all();
        }
        if (r.prefilled < prompt_n) { return; }
        r.image_rows.clear();
        if (!lengths.empty()) {
            read_branches(request, lengths);
            return;
        }
        if (r.branches) { return; } // the next steps run the branches
        finish_prompt(request, column, rows);
    }

    // The image rows of prompt tokens [begin, end) in row order: each image's span, encoded once
    // when a chunk first reaches it, in pieces where chunks or spans divide it.
    std::vector<models::deepseek_v41::ImageRows> chunk_images(Request& r, std::uint32_t begin,
                                                              std::uint32_t end) {
        std::vector<models::deepseek_v41::ImageRows> out;
        if (r.media.empty()) { return out; }
        const auto& data         = models::qwen3_5::PreparedPromptAccess::view(r.prompt);
        const std::size_t hidden = instance.model->config().hidden_size;
        r.image_rows.resize(data.vision_items.size());
        for (std::size_t i = 0; i < data.vision_items.size(); ++i) {
            const auto& item = data.vision_items[i];
            if (item.token_spans.size() != 1) {
                throw std::logic_error("deepseek_v41: an image without one span");
            }
            const auto& span        = item.token_spans.front();
            const std::size_t first = std::max<std::size_t>(span.begin, begin);
            const std::size_t last  = std::min<std::size_t>(span.begin + span.count, end);
            runtime::VisionEmbeddingLease& rows = r.image_rows[i];
            // The rows of an image the prompt has passed are not read again.
            if (span.begin + span.count <= begin) { rows = {}; }
            if (first >= last) { continue; }
            if (!rows) {
                const auto start    = Clock::now();
                const auto& payload = *data.media_payloads.at(i);
                bool encoded        = false;
                rows                = runtime::cached_embeddings(
                    encoded_media.cache, encoded_media.key(item, payload, 0, span.count, hidden),
                    span.count * hidden,
                    [&](std::span<std::uint16_t> out) {
                        instance.executor->encode_image(payload.span(), item.grid.width,
                                                                       item.grid.height, out);
                    },
                    encoded);
                if (encoded) { r.vision_seconds += seconds(start, Clock::now()); }
            }
            out.push_back({.row        = static_cast<std::uint32_t>(first - begin),
                           .embeddings = rows.span().subspan((first - span.begin) * hidden,
                                                             (last - first) * hidden)});
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.row < b.row; });
        return out;
    }

    // One step of a branched read: the current branch's next tokens, from the snapshot at the
    // prompt's end when the branch begins, and once they are in, its first token read. When the
    // last branch is read, the request publishes the first branch's token and finishes.
    void branch_step(const std::shared_ptr<Request>& request) {
        Request& r                        = *request;
        Slot& slot                        = slots[r.slot];
        auto& executor                    = *instance.executor;
        const auto prompt_n               = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const runtime::ReadBranch& branch = (*r.branches)[r.branch_results.size()];
        // Branches that fit a prompt chunk run in shared passes, which leave the sequence at the
        // prompt's end (branch_pass); a longer one runs alone, chunk by chunk, from the snapshot
        // it leaves at the prompt's end.
        const std::size_t room = std::min<std::size_t>(executor.options().prefill_chunk,
                                                       executor.options().max_context - prompt_n);
        if (r.branch_fed == 0 && branch.tokens.size() <= room) {
            if (slot.fed != r.prompt_tokens) {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed   = slot.anchor;
                slot.media = slot.anchor_media;
            }
            branch_pass(request);
            return;
        }
        // A branch starts from the state at the prompt's end: the sequence's own at the first
        // branch, kept in its snapshot (the anchor) for the others.
        if (r.branch_fed == 0) {
            if (slot.fed == r.prompt_tokens) {
                if (slot.anchor != slot.fed) {
                    executor.snapshot(r.slot, slot.snapshot);
                    slot.anchor_path = PrefixReusePath::PrivateResponseReplay;
                    slot.anchor       = slot.fed;
                    slot.anchor_media = slot.media;
                }
            } else {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed   = slot.anchor;
                slot.media = slot.anchor_media;
            }
        }
        const std::uint32_t n = prefill_step_tokens(r);
        const auto chunk      = std::span<const TokenId>(branch.tokens).subspan(r.branch_fed, n);
        executor.forward(r.slot, chunk, 1);
        NINFER_CUDA_STAGE("prefill");
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        r.branch_fed += n;
        r.progress = Clock::now();
        if (r.branch_fed < branch.tokens.size()) { return; }
        SampleRow row = sample_row(r);
        row.readout   = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
        TokenId token = 0;
        runtime::RawTokenLogprob record;
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&record, 1));
        if (token < 0) { throw_numerical_failure(r, token); }
        if (r.branch_results.empty()) {
            r.branch_token  = token;
            r.branch_record = record;
        }
        r.branch_results.push_back(BranchResult{
            .prompt_tokens = prompt_n + static_cast<std::uint32_t>(branch.tokens.size()),
            .first         = instance.frontend.token_logprob(record)});
        r.branch_fed = 0;
        if (r.branch_results.size() < r.branches->size()) { return; }
        finish_prompt(request);
    }

    // The read's next branches that fit `room` tokens of a pass together; the branches take cache
    // slots one after another past the prompt.
    void next_branches(const Request& r, std::size_t room, std::vector<TokenId>& tokens,
                       std::vector<std::uint32_t>& lengths) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        room = std::min<std::size_t>(room, instance.executor->options().max_context - prompt_n);
        for (std::size_t b = r.branch_results.size();
             b < branches.size() && lengths.size() < models::deepseek_v41::Executor::kMaxLogitRows &&
             tokens.size() + branches[b].tokens.size() <= room;
             ++b) {
            tokens.insert(tokens.end(), branches[b].tokens.begin(), branches[b].tokens.end());
            lengths.push_back(static_cast<std::uint32_t>(branches[b].tokens.size()));
        }
    }

    // The next branches of a branched read that fit one prompt chunk together, in one pass from
    // the sequence at the prompt's end (Executor::forward_branches), which leaves it there.
    void branch_pass(const std::shared_ptr<Request>& request) {
        Request& r     = *request;
        auto& executor = *instance.executor;
        std::vector<TokenId> tokens;
        std::vector<std::uint32_t> lengths;
        next_branches(r, executor.options().prefill_chunk, tokens, lengths);
        executor.forward_branches(r.slot, tokens, lengths);
        r.progress = Clock::now();
        read_branches(request, lengths);
    }

    // The first tokens of the branches a pass just ran (`lengths`, the read's next ones), a lane's
    // worth of rows at a time; the request finishes after its last branch.
    void read_branches(const std::shared_ptr<Request>& request,
                       std::span<const std::uint32_t> lengths) {
        Request& r          = *request;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        const std::size_t first                          = r.branch_results.size();
        const Tensor logits =
            instance.executor->logits(static_cast<std::uint32_t>(lengths.size()));
        const std::size_t width = slots.size();
        for (std::size_t at = 0; at < lengths.size(); at += width) {
            const std::size_t n = std::min(width, lengths.size() - at);
            std::vector<SampleRow> rows(n, sample_row(r));
            for (std::size_t k = 0; k < n; ++k) {
                const runtime::ReadBranch& branch = branches[first + at + k];
                rows[k].readout = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
            }
            std::vector<TokenId> sampled(n);
            std::vector<runtime::RawTokenLogprob> records(n);
            const Tensor source =
                logits.slice(1, static_cast<std::int32_t>(at), static_cast<std::int32_t>(n));
            sample(rows, ops::kSamplePurposePrefill, sampled, records, &source);
            for (std::size_t k = 0; k < n; ++k) {
                if (sampled[k] < 0) { throw_numerical_failure(r, sampled[k]); }
                if (r.branch_results.empty()) {
                    r.branch_token  = sampled[k];
                    r.branch_record = records[k];
                }
                const auto own = static_cast<std::uint32_t>(branches[first + at + k].tokens.size());
                r.branch_results.push_back(
                    BranchResult{.prompt_tokens = prompt_n + own,
                                 .first         = instance.frontend.token_logprob(records[k])});
            }
        }
        if (r.branch_results.size() < branches.size()) { return; }
        finish_prompt(request);
    }

    // Adds the prompt tokens the request computed since its last count (`computed` in all) and
    // the time since to the stats, so the throughput line shows a long prompt while it runs.
    void count_prefill(Request& r, std::uint32_t computed, Clock::time_point now) {
        const Clock::time_point from = std::max(r.prefill_start, r.prefill_counted_at);
        std::lock_guard lock(stats_mutex);
        if (computed > r.prefill_counted) {
            stats.computed_prefill_tokens += computed - r.prefill_counted;
            r.prefill_counted = computed;
        }
        if (now > from) { stats.prefill_seconds_total += seconds(from, now); }
        r.prefill_counted_at = now;
    }

    // The prompt is in (and a branched read's branches): the request takes its first token and
    // decodes from there.
    void finish_prompt(const std::shared_ptr<Request>& request, std::uint32_t column = 0,
                       std::uint32_t rows = 1) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
        executor.check_experts();
        r.prefill_end = Clock::now();
        count_prefill(r, prompt_n - r.reused, r.prefill_end);
        const auto& exec = r.options.execution;
        if (exec.requested_output_tokens == 0) {
            // A scored prompt asked for nothing more (ExecutionOptions::prompt_logprobs).
            finish(request, FinishReason::OutputLimit);
            return;
        }
        const std::uint32_t capacity =
            effective_output_capacity(exec.requested_output_tokens, max_context, prompt_n);
        r.budget.emplace(capacity, exec.requested_output_tokens <= capacity
                                       ? FinishReason::OutputLimit
                                       : FinishReason::ContextCapacity);
        r.penalties = exec.sampling.presence_penalty != 0.0F ||
                      exec.sampling.frequency_penalty != 0.0F ||
                      (exec.post_thinking_sampling &&
                       (exec.post_thinking_sampling->presence_penalty != 0.0F ||
                        exec.post_thinking_sampling->frequency_penalty != 0.0F));
        if (r.penalties) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts.p) +
                                           std::size_t(r.slot) * domain,
                                       0, std::size_t(domain) * sizeof(std::int32_t),
                                       executor.head_stream()));
        }
        r.position = prompt_n;
        r.decoding = true;
        // The first token's mask began with the request; when it is not done yet, the prompt's
        // last logits wait for it instead of the engine thread.
        if (r.branches) {
            accept(request, r.branch_token, &r.branch_record, Draws{});
            return;
        }
        const Tensor logits = executor.logits(rows);
        if (!mask_ready(r)) {
            defer_sample(r, logits, column, ops::kSamplePurposePrefill);
            return;
        }
        if (!mask_usable(request)) { return; }
        const SampleRow row = sample_row(r);
        TokenId token       = 0;
        runtime::RawTokenLogprob logprob;
        const Tensor source(static_cast<std::uint8_t*>(logits.data) +
                                std::size_t(column) * vocab_rows * sizeof(__nv_bfloat16),
                            DType::BF16, {logits.ne[0], 1});
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&logprob, 1), &source);
        accept(request, token, row.logprobs ? &logprob : nullptr,
               Draws{.logits = &source, .purpose = ops::kSamplePurposePrefill});
        next_mask(request);
    }

    [[nodiscard]] bool active(const std::shared_ptr<Request>& request) const {
        return slots.at(request->slot).request == request;
    }

    // Where the logits that drew a round's tokens are: token i's in column `column + i` of
    // `logits`, drawn for `purpose`. A banned word's hold keeps its token's.
    struct Draws {
        const Tensor* logits = nullptr;
        std::size_t column   = 0;
        std::int32_t purpose = ops::kSamplePurposeDecode;
    };

    // Applies the output policy to a sampled token: publishes what it accepts, then either
    // finishes the request or queues what its next decode step feeds.
    void accept(const std::shared_ptr<Request>& request, TokenId token,
                const runtime::RawTokenLogprob* logprob, const Draws& draws) {
        if (token < 0) { throw_numerical_failure(*request, token); }
        (void)accept(request, std::span<const TokenId>(&token, 1),
                     logprob != nullptr ? std::span<const runtime::RawTokenLogprob>(logprob, 1)
                                        : std::span<const runtime::RawTokenLogprob>{},
                     true, draws);
        check_capacity(request);
    }

    // Banned words: the round's token `index` begins a hold. The request keeps the logits that
    // drew it and how many tokens its sequence had read before it; the step after the round, or
    // a speculative round's commit (hold_after), keeps the sequence's state there.
    void begin_words_hold(Request& r, std::uint32_t index, bool committed, const Draws& draws) {
        if (draws.logits == nullptr) {
            throw std::logic_error("a banned word's hold began without the logits of its token");
        }
        const std::size_t bytes  = vocab_rows * sizeof(__nv_bfloat16);
        const std::size_t stride = static_cast<std::size_t>(draws.logits->ne[0]) *
                                   sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(draws.logits->data) + (draws.column + index) * stride,
            bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.words_fed     = slots[r.slot].fed.size() + (committed ? 0 : 1) + index;
        r.words_purpose = draws.purpose;
        r.words_wanted  = committed && holds_ready;
        if (!committed && holds_ready) { r.hold_after = index + 1; }
    }

    // Keeps the sequence's state where a banned word's hold began, in the slot's held state.
    void keep_words_hold(Request& r) {
        r.words_wanted = false;
        Slot& slot     = slots[r.slot];
        if (!r.decoding || !r.words_fed || slot.fed.size() != *r.words_fed) { return; }
        slot.hold_tokens = instance.executor->hold(r.slot, slot.hold)
                               ? static_cast<std::uint32_t>(slot.fed.size())
                               : 0;
    }

    // Banned words: takes the request back to the state before generated token `words_rewind`,
    // the hold's, and draws that position again from the hold's logits once the grammar's mask,
    // which bans the dropped token there, is ready (next_mask). A speculative round calls it once
    // it has committed the tokens before the hold.
    void complete_words_rewind(Request& r) {
        const std::uint32_t to = *r.words_rewind;
        r.lookup_index.reset();
        r.words_rewind.reset();
        auto& executor = *instance.executor;
        Slot& slot     = slots[r.slot];
        if (!r.words_fed || to > r.generated.size() || slot.fed.size() < *r.words_fed) {
            throw std::logic_error("banned-word rewind without the hold it returns to");
        }
        const std::size_t back_to = *r.words_fed;
        const std::span<const TokenId> dropped(r.generated.data() + to, r.generated.size() - to);
        if (r.penalties) {
            runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                        std::size_t(r.slot) * domain,
                                    dropped, executor.head_stream());
        }
        r.budget->release(static_cast<std::uint32_t>(dropped.size()));
        r.generated.resize(to);
        r.hold_wanted = false;
        if (slot.fed.size() > back_to) {
            if (r.words_wanted || slot.hold_tokens != back_to) {
                throw std::logic_error("DeepSeek-V4.1 kept no state at a banned word's hold");
            }
            executor.restore_hold(r.slot, slot.hold);
            r.position -= static_cast<std::uint32_t>(slot.fed.size() - back_to);
            slot.fed.resize(back_to);
        }
        r.feed.clear();
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes, bytes,
            cudaMemcpyDeviceToDevice, executor.head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = r.words_purpose;
        r.redrawing        = true;
        r.mask.reset();
    }

    // Keeps the state of a request whose next step feeds the token that begins a stop string's
    // match: the sequence has read everything before it.
    void keep_hold(Request& r) {
        r.hold_wanted = false;
        Slot& slot    = slots[r.slot];
        if (!reuse_prefixes || !r.decoding || r.feed.empty()) { return; }
        // A match that begins without a state kept leaves none of an earlier one either.
        slot.hold_tokens = instance.executor->hold(r.slot, slot.hold)
                               ? static_cast<std::uint32_t>(slot.fed.size())
                               : 0;
    }

    // A turn that ended at a stop string whose match began before its last token: the sequence
    // goes back to the state kept where the match began, which the visible text continues.
    // Without one it keeps its live state, which no later prompt continues.
    void rewind_to_hold(Request& r) {
        r.lookup_index.reset();
        r.stop_rewind = false;
        Slot& slot    = slots[r.slot];
        if (slot.hold_tokens == 0 || slot.hold_tokens > slot.fed.size()) { return; }
        instance.executor->restore_hold(r.slot, slot.hold);
        slot.fed.resize(slot.hold_tokens);
        slot.hold_tokens = 0;
    }

    // A request whose next feed would pass the context finishes.
    void check_capacity(const std::shared_ptr<Request>& request) {
        if (active(request) && request->position + request->feed.size() > max_context) {
            finish_now(request, FinishReason::ContextCapacity);
        }
    }

    // The same for a run of sampled tokens (a speculative round's licensed tokens), without the
    // capacity check, which the caller makes once the round's position is known: returns how many
    // of them the policy accepted. The next step feeds the last accepted one (the first when none
    // was, as a single sampled token is fed whatever the policy decides).
    // `committed`: the sequence already holds the state the tokens leave; a speculative round
    // commits after the policy has decided, and a request the policy ends there finishes
    // after that commit.
    std::uint32_t accept(const std::shared_ptr<Request>& request, std::span<const TokenId> tokens,
                         std::span<const runtime::RawTokenLogprob> logprobs, bool committed,
                         const Draws& draws) {
        Request& r                    = *request;
        const OutputDecision decision = r.output.preview_model(tokens, r.budget->remaining(),
                                                               r.budget->limit_reason(), logprobs);
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = now; }
        r.last_token = now;
        r.progress   = now;
        if (decision.accepted_tokens > tokens.size()) {
            throw std::logic_error("output policy accepted more than the sampled tokens");
        }
        const std::uint32_t accepted = decision.accepted_tokens;
        if (accepted > 0) {
            r.generated.insert(r.generated.end(), tokens.begin(), tokens.begin() + accepted);
            r.budget->commit(accepted);
        }
        std::optional<GenerationTimingObservation> timing;
        if (r.observation.live_timings) {
            timing = GenerationTimingObservation{
                .generated_tokens      = static_cast<std::uint32_t>(r.generated.size()),
                .prompt_elapsed_ns     = elapsed_ns(r.admitted, r.first_token),
                .generation_elapsed_ns = elapsed_ns(r.first_token, now)};
        }
        push_events(r, r.output.commit_preview(), timing);
        {
            std::lock_guard lock(stats_mutex);
            stats.committed_decode_tokens += accepted;
        }
        // The match of a stop string began at accepted token `hold`. A sampled token is not read
        // yet, so the next step keeps the state before it feeds it. A speculative round has
        // verified the anchor and the accepted tokens but the last: its commit keeps the state
        // after those before the match (Executor::commit), where the visible text may end.
        const std::optional<std::uint32_t> hold =
            accepted > 0 && decision.stop_hold_after && *decision.stop_hold_after < accepted
                ? decision.stop_hold_after
                : std::nullopt;
        // A banned word's hold, which takes the held state first.
        if (!decision.bad_words_hold_alive) {
            r.words_fed.reset();
            r.words_wanted = false;
        }
        const bool words_alive = r.words_fed.has_value();
        if (hold && !committed && reuse_prefixes && !words_alive) { r.hold_after = *hold + 1; }
        if (decision.bad_words_hold_after) {
            begin_words_hold(r, *decision.bad_words_hold_after, committed, draws);
        }
        if (decision.bad_words_rewind) {
            // A banned word was completed: the output stands at its hold again.
            r.words_rewind = *decision.bad_words_rewind;
            if (committed) {
                // The draw counted the round's token, which the output did not take.
                if (r.penalties) {
                    runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                                std::size_t(r.slot) * domain,
                                            tokens.subspan(accepted),
                                            instance.executor->head_stream());
                }
                complete_words_rewind(r);
            }
            return accepted;
        }
        if (decision.finished()) {
            // A sampled token that begins and ends the match is not read: the live state is the
            // one the text continues. Any other cut returns to the kept state.
            if (decision.stop_cut && !(committed && hold)) {
                if (committed) {
                    rewind_to_hold(r);
                } else {
                    r.stop_rewind = true;
                }
            }
            finish_committed(request, decision.finish_reason, committed);
            return accepted;
        }
        r.hold_wanted = committed && hold.has_value() && !r.words_fed;
        r.feed.assign(1, tokens[accepted > 0 ? accepted - 1 : 0]);
        if (decision.continuation == ContinuationAction::ApplyTargetControl) {
            // A reached thinking budget, or the loop guard's conclusion, closes the reasoning: the
            // control span follows the sampled token in what the next step feeds.
            const auto pending_control = r.output.pending_control_tokens();
            const std::vector<TokenId> control(pending_control.begin(), pending_control.end());
            const OutputDecision forced = r.output.preview_control(control, r.budget->remaining());
            if (forced.accepted_tokens != control.size() || forced.finished()) {
                throw std::logic_error("thinking control preview returned an invalid decision");
            }
            r.generated.insert(r.generated.end(), control.begin(), control.end());
            r.budget->commit(static_cast<std::uint32_t>(control.size()));
            push_events(r, r.output.commit_preview(), std::nullopt);
            r.feed.insert(r.feed.end(), control.begin(), control.end());
        }
        if (r.cancelled.load(std::memory_order_acquire)) {
            (void)r.output.preview_terminal(FinishReason::Cancelled);
            push_events(r, r.output.commit_preview(), std::nullopt);
            finish_committed(request, FinishReason::Cancelled, committed);
        }
        return accepted;
    }

    // Whether the request's next step can be a speculative round: an Engine with drafts, room for
    // a draft in the context and the output (each proposer keeps to the room it has), and no switch
    // of sampling parameters pending (a reasoning block that has not closed yet when the request
    // samples its answer differently).
    [[nodiscard]] bool speculates(const Request& r) const {
        // A structured row speculates while its masks are cheap enough for the round to fill its
        // columns during the verification; otherwise it decodes plainly, a mask ahead.
        return drafts > 0 && (!r.constrained || r.mask_cost.speculates()) && r.feed.size() == 1 &&
               r.position + 2 <= max_context &&
               r.output.model_token_budget_remaining(r.budget->remaining()) > 1 &&
               !(r.options.execution.post_thinking_sampling && !r.post_thinking);
    }

    // The drafts a round takes, of a proposer that drafts up to `widest`, while `decoding` requests
    // decode at once. Each verified row routes to its own experts, so the rows a round adds cost
    // more as requests join; Gemma 4's measurement of this on an RTX 3090 (two requests gain with
    // one draft each and lose with three, four lose with one) sets the same bounds here, for context
    // lookups and DSpine proposals alike. The DSpark drafter drafts for one request at a time.
    [[nodiscard]] std::uint32_t round_drafts(std::size_t decoding,
                                             std::uint32_t widest) const noexcept {
        if (dspark_block != 0) { return decoding == 1 ? widest : 0U; }
        return decoding == 1 ? widest : decoding <= 3 ? std::min(widest, 1U) : 0U;
    }

    // Context lookup (--lookup-ngram N): when the request's last N tokens, its anchor last, appeared
    // earlier in its sequence, up to `steps` tokens that followed then; verification keeps the
    // output exact. The count proposed, 0 without a match.
    std::uint32_t lookup(Request& r, std::uint32_t steps, TokenId* out) {
        std::vector<TokenId>& ledger = slots[r.slot].fed;
        ledger.push_back(r.feed.front());
        const std::uint32_t found = runtime::lookup_draft(
            ledger, lookup_ngram, steps, out, slots[r.slot].lookup_cursor, &r.lookup_index);
        ledger.pop_back();
        return found;
    }

    // The drafter's drafts after the request's anchor while their confidence holds (the floor
    // Strata's DSpark rounds use), at most `steps`; or a context lookup's. The count proposed.
    // The chain draws them with the keys the verification columns draw the target's tokens with
    // (runtime::draft_sampling).
    std::uint32_t propose(Request& r, std::uint32_t steps, TokenId* out) {
        if (dspark_block == 0) { return lookup(r, steps, out); }
        if (r.position + dspark_block > max_context) { return 0; }
        std::vector<std::int32_t> drafted(dspark_block);
        std::vector<float> confidence(dspark_block);
        const ops::SamplingConfig sampler = runtime::draft_sampling(*sample_row(r).params);
        instance.executor->draft(r.slot, r.feed.front(), drafted, confidence, &sampler,
                                 static_cast<std::int32_t>(r.position));
        NINFER_CUDA_STAGE("draft");
        std::uint32_t kept = 0;
        while (kept < steps && confidence[kept] >= dspark_floor &&
               drafted[kept] >= 0 && std::uint32_t(drafted[kept]) < domain) {
            out[kept] = drafted[kept];
            ++kept;
        }
        return kept;
    }

    // DSpine proposals of `steps` drafts for each request of `rows` at once, each cut after its
    // first draft at or below the floor.
    std::vector<std::vector<TokenId>> drafter_proposals(
        const std::vector<std::shared_ptr<Request>>& rows, std::uint32_t steps) {
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> anchors;
        for (const auto& request : rows) {
            sequences.push_back(request->slot);
            anchors.push_back(request->feed.front());
        }
        std::vector<std::int32_t> drafted(rows.size() * steps);
        std::vector<float> confidence(rows.size() * steps);
        instance.executor->draft(sequences, anchors, steps, drafted, confidence);
        NINFER_CUDA_STAGE("draft");
        std::vector<std::vector<TokenId>> out(rows.size());
        for (std::size_t j = 0; j < rows.size(); ++j) {
            std::uint32_t length = steps;
            for (std::uint32_t i = 0; i < steps; ++i) {
                const float p = confidence[j * steps + i];
                if (!std::isfinite(p)) {
                    throw std::runtime_error("DeepSeek-V4.1: non-finite DSpine draft confidence");
                }
                if (draft_floor > 0 && length == steps && p <= draft_floor) { length = i + 1; }
            }
            out[j].assign(drafted.begin() + std::ptrdiff_t(j * steps),
                          drafted.begin() + std::ptrdiff_t(j * steps + length));
        }
        return out;
    }

    // One step of every decoding request. Those whose context or drafter proposes a continuation
    // run one speculative round together, the rest one batched decode step; one feeding a
    // thinking-control span runs it alone through the prompt route.
    void decode_step() {
        std::vector<std::shared_ptr<Request>> batch, speculative, alone, drafting;
        std::vector<std::vector<TokenId>> proposals;
        // Which of the round's proposals came from a context lookup.
        std::vector<char> looked_up;
        std::size_t decoding = 0;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->decoding) { ++decoding; }
        }
        // The drafter's drafts a round, and a context lookup's.
        const std::uint32_t steps        = round_drafts(decoding, drafter_drafts);
        const std::uint32_t lookup_steps = round_drafts(decoding, lookup_drafts);
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->words_wanted) { keep_words_hold(*slot.request); }
            if (slot.request && slot.request->hold_wanted) { keep_hold(*slot.request); }
        }
        std::vector<std::shared_ptr<Request>> deferred;
        for (const Slot& slot : slots) {
            // A copy: finishing or failing the request clears its slot.
            const std::shared_ptr<Request> request = slot.request;
            if (!request || !request->decoding) { continue; }
            if (request->awaiting_sample) {
                // Its logits wait for its grammar mask; a cancellation need not.
                if (mask_ready(*request)) {
                    if (mask_usable(request)) { deferred.push_back(request); }
                } else if (request->cancelled.load(std::memory_order_acquire)) {
                    finish_now(request, FinishReason::Cancelled);
                }
                continue;
            }
            if (request->feed.size() > 1) {
                alone.push_back(request);
                continue;
            }
            if ((steps > 0 || lookup_steps > 0) && speculates(*request)) {
                // DSpark proposes alone, a context lookup otherwise; the lookup keeps to the
                // context's room.
                const std::uint32_t room =
                    dspark_block != 0
                        ? std::min<std::uint32_t>(steps, max_context - request->position - 1)
                        : std::min<std::uint32_t>(lookup_steps,
                                                  max_context - request->position - 1);
                std::vector<TokenId> proposal(room);
                const std::uint32_t found =
                    room != 0 ? propose(*request, room, proposal.data()) : 0;
                if (found != 0) {
                    proposal.resize(found);
                    proposals.push_back(std::move(proposal));
                    speculative.push_back(request);
                    looked_up.push_back(dspark_block == 0 ? 1 : 0);
                    continue;
                }
                if (steps > 0 && dspine && request->position + steps + 1 <= max_context) {
                    drafting.push_back(request);
                    continue;
                }
            }
            batch.push_back(request);
        }
        if (batch.empty() && speculative.empty() && drafting.empty() && deferred.empty() &&
            alone.empty()) {
            return;
        }
        // The decoding requests alone, every one drafting: a step the batch gate times, plain while
        // plain steps of that many requests commit tokens faster than rounds.
        const bool batch_gated = deferred.empty() && alone.empty() && batch.empty() &&
                                 speculative.size() + drafting.size() == decoding;
        if (batch_gated && decoding == 1) { batch_gate.lone((speculative.empty() ? drafting : speculative).front()->id); }
        if (batch_gated && !batch_gate.speculates(decoding)) {
            batch.insert(batch.end(), speculative.begin(), speculative.end());
            batch.insert(batch.end(), drafting.begin(), drafting.end());
            drafting.clear();
            speculative.clear();
            proposals.clear();
            looked_up.clear();
        }
        std::vector<std::pair<std::shared_ptr<Request>, std::size_t>> gated_from;
        if (batch_gated) {
            for (const auto* group : {&batch, &speculative, &drafting}) {
                for (const auto& request : *group) {
                    gated_from.emplace_back(request, request->generated.size());
                }
            }
        }
        const auto start = Clock::now();
        if (!drafting.empty()) {
            auto drafted = drafter_proposals(drafting, steps);
            for (std::size_t j = 0; j < drafting.size(); ++j) {
                proposals.push_back(std::move(drafted[j]));
                speculative.push_back(drafting[j]);
                looked_up.push_back(0);
            }
        }
        if (!deferred.empty()) { sample_deferred(deferred); }
        for (const auto& request : alone) {
            Request& r = *request;
            // A structured row without its mask yet starts it now, to fill while the step runs.
            if (r.constrained && !r.mask) { schedule_mask(r); }
            instance.executor->forward(r.slot, r.feed, 1);
            NINFER_CUDA_STAGE("decode");
            Slot& slot = slots[r.slot];
            slot.fed.insert(slot.fed.end(), r.feed.begin(), r.feed.end());
            r.position += static_cast<std::uint32_t>(r.feed.size());
            if (!mask_ready(r)) {
                defer_sample(r, instance.executor->logits(1), 0, ops::kSamplePurposeDecode);
                continue;
            }
            const SampleRow row = sample_row(r);
            TokenId token       = 0;
            runtime::RawTokenLogprob logprob;
            sample(std::span(&row, 1), ops::kSamplePurposeDecode, std::span(&token, 1),
                   std::span(&logprob, 1));
            try {
                if (!mask_usable(request)) { continue; }
                const Tensor logits = instance.executor->logits(1);
                accept(request, token, row.logprobs ? &logprob : nullptr, Draws{.logits = &logits});
                next_mask(request);
            } catch (...) { fail(request, std::current_exception()); }
        }
        if (!batch.empty()) { plain_step(batch); }
        if (!speculative.empty()) { speculative_round(speculative, proposals, looked_up); }
        const double step_seconds = seconds(start, Clock::now());
        if (batch_gated) {
            std::size_t tokens = 0;
            for (const auto& [request, before] : gated_from) {
                tokens += request->generated.size() > before ? request->generated.size() - before : 0;
            }
            batch_gate.observe(decoding, static_cast<std::uint32_t>(tokens), step_seconds);
        }
        std::lock_guard lock(stats_mutex);
        stats.decode_rounds += 1;
        stats.decode_row_rounds += batch.size() + speculative.size() + alone.size();
        stats.decode_seconds_total += step_seconds;
    }

    // Keeps logits row `row` of `source` for the request until its grammar mask is ready.
    void defer_sample(Request& r, const Tensor& source, std::size_t row, std::int32_t purpose) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
                                   static_cast<const std::uint8_t*>(source.data) + row * bytes, bytes,
                                   cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = purpose;
    }

    // Samples requests whose kept logits now have their masks.
    void sample_deferred(const std::vector<std::shared_ptr<Request>>& ready) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        for (const std::int32_t purpose : {ops::kSamplePurposePrefill, ops::kSamplePurposeDecode}) {
            std::vector<std::shared_ptr<Request>> group;
            for (const auto& request : ready) {
                if (request->awaiting_purpose == purpose) { group.push_back(request); }
            }
            if (group.empty()) { continue; }
            std::vector<SampleRow> rows;
            for (std::size_t j = 0; j < group.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                    static_cast<const std::uint8_t*>(saved_logits.p) + std::size_t(group[j]->slot) * bytes,
                    bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
                rows.push_back(sample_row(*group[j]));
            }
            const Tensor source(deferred_logits.p, DType::BF16,
                                {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(group.size())});
            std::vector<TokenId> sampled(group.size());
            std::vector<runtime::RawTokenLogprob> logprobs(group.size());
            sample(rows, purpose, sampled, logprobs, &source);
            for (std::size_t j = 0; j < group.size(); ++j) {
                group[j]->awaiting_sample = false;
                if (purpose == ops::kSamplePurposeDecode && drafts > 0 && !group[j]->redrawing) {
                    ++group[j]->speculative.fallback_steps;
                }
                group[j]->redrawing = false;
                try {
                    accept(group[j], sampled[j], rows[j].logprobs ? &logprobs[j] : nullptr,
                           Draws{.logits = &source, .column = j, .purpose = purpose});
                    next_mask(group[j]);
                } catch (...) { fail(group[j], std::current_exception()); }
            }
        }
    }

    void plain_step(const std::vector<std::shared_ptr<Request>>& batch) {
        auto& executor = *instance.executor;
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> tokens;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            tokens.push_back(request->feed.front());
            // A structured row without its mask yet starts it now, to fill while the step runs.
            if (request->constrained && !request->mask) { schedule_mask(*request); }
        }
        executor.decode(sequences, tokens);
        NINFER_CUDA_STAGE("decode");
        // A grammar row whose mask is still being computed keeps its logits for later; the decode
        // step itself did not wait for the mask.
        const Tensor logits = executor.logits(static_cast<std::uint32_t>(batch.size()));
        std::vector<std::shared_ptr<Request>> now;
        std::vector<std::size_t> columns;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const auto& request = batch[b];
            slots[request->slot].fed.push_back(request->feed.front());
            request->position += 1;
            if (mask_ready(*request)) {
                now.push_back(request);
                columns.push_back(b);
            } else {
                defer_sample(*request, logits, b, ops::kSamplePurposeDecode);
            }
        }
        std::vector<SampleRow> rows;
        for (const auto& request : now) { rows.push_back(sample_row(*request)); }
        std::optional<Tensor> source;
        if (now.size() != batch.size() && !now.empty()) {
            const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
            for (std::size_t j = 0; j < now.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                                           static_cast<const std::uint8_t*>(logits.data) + columns[j] * bytes,
                                           bytes, cudaMemcpyDeviceToDevice, executor.head_stream()));
            }
            source.emplace(Tensor(deferred_logits.p, DType::BF16,
                                  {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(now.size())}));
        }
        std::vector<TokenId> sampled(now.size());
        std::vector<runtime::RawTokenLogprob> logprobs(now.size());
        if (!now.empty()) {
            sample(rows, ops::kSamplePurposeDecode, sampled, logprobs, source ? &*source : nullptr);
        }
        for (std::size_t b = 0; b < now.size(); ++b) {
            if (drafts > 0) { ++now[b]->speculative.fallback_steps; }
            try {
                if (!mask_usable(now[b])) { continue; }
                accept(now[b], sampled[b], rows[b].logprobs ? &logprobs[b] : nullptr,
                       Draws{.logits = source ? &*source : &logits,
                             .column = source ? b : columns[b]});
                next_mask(now[b]);
            } catch (...) { fail(now[b], std::current_exception()); }
        }
    }

    // One round of each request: the target verifies the anchor and its context's proposal at once,
    // the acceptance licenses a run of tokens on the device (the accepted drafts and a correction or
    // bonus, each the target's own keyed draw, so the output is what plain decoding samples), the
    // output policy takes what it accepts of the run, and the executor commits the tokens fed up to
    // the last of them.
    void speculative_round(const std::vector<std::shared_ptr<Request>>& batch,
                           const std::vector<std::vector<TokenId>>& proposals,
                           const std::vector<char>& looked_up) {
        auto& executor      = *instance.executor;
        const std::size_t b = batch.size();
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> anchors;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            anchors.push_back(request->feed.front());
        }
        std::vector<TokenId> all_drafts(b * drafts);
        std::vector<std::uint32_t> draft_extents(b);
        for (std::size_t j = 0; j < b; ++j) {
            draft_extents[j] = static_cast<std::uint32_t>(proposals[j].size());
            std::copy(proposals[j].begin(), proposals[j].end(),
                      all_drafts.begin() + std::ptrdiff_t(j * drafts));
        }
        // Each row verifies the drafts its output budget leaves room for (the correction takes one
        // more token).
        for (std::size_t j = 0; j < b; ++j) {
            const auto remaining = batch[j]->output.model_token_budget_remaining(
                batch[j]->budget->remaining());
            draft_extents[j] =
                static_cast<std::uint32_t>(std::min<std::size_t>(draft_extents[j], remaining - 1));
        }
        const std::size_t k = std::max<std::size_t>(
            1, *std::max_element(draft_extents.begin(), draft_extents.end()));
        const std::size_t w = k + 1;
        const auto columns  = static_cast<std::int32_t>(w);
        std::vector<TokenId> proposed;
        proposed.reserve(b * k);
        for (std::size_t j = 0; j < b; ++j) {
            proposed.insert(proposed.end(), all_drafts.begin() + std::ptrdiff_t(j * drafts),
                            all_drafts.begin() + std::ptrdiff_t(j * drafts + k));
        }
        // The rows are packed at their own widths, no row verifying columns it cannot take; a row
        // that gathers logprobs keeps every row at the round's width, the layout their gather reads.
        const bool packed = std::none_of(batch.begin(), batch.end(), [](const auto& request) {
            return request->options.execution.logprobs;
        });
        std::vector<std::uint32_t> widths(b);
        std::vector<std::int32_t> starts(b);
        std::vector<TokenId> tokens;
        for (std::size_t j = 0; j < b; ++j) {
            const std::size_t own = packed ? draft_extents[j] : k;
            starts[j]             = static_cast<std::int32_t>(tokens.size());
            widths[j]             = static_cast<std::uint32_t>(own + 1);
            tokens.push_back(anchors[j]);
            tokens.insert(tokens.end(), proposed.begin() + std::ptrdiff_t(j * k),
                          proposed.begin() + std::ptrdiff_t(j * k + own));
        }
        const auto verified_columns = static_cast<std::int32_t>(tokens.size());
        // A structured row's masks, one per column after its own drafts, fill in parallel while
        // the verification runs.
        std::vector<std::shared_ptr<runtime::GrammarMaskJob>> column_masks(b);
        for (std::size_t j = 0; j < b; ++j) {
            if (!batch[j]->constrained) { continue; }
            const std::size_t own = std::min<std::size_t>(draft_extents[j], k);
            allow_rewinds(*batch[j]);
            column_masks[j] = runtime::GrammarMaskJob::start(
                *batch[j]->output.grammar_state(), mask_words(),
                std::vector<TokenId>(proposed.begin() + std::ptrdiff_t(j * k),
                                     proposed.begin() + std::ptrdiff_t(j * k + own)));
        }
        executor.verify(sequences, tokens, widths);
        NINFER_CUDA_STAGE("verify.target");

        const cudaStream_t stream = executor.head_stream();
        std::vector<SampleRow> rows;
        for (const auto& request : batch) { rows.push_back(sample_row(*request)); }
        // The rows' sampling, each column of a structured row masked as its drafts before it leave
        // the grammar. A row whose grammar cannot serve samples unmasked and fails after the round.
        auto* configs = static_cast<ops::SamplingConfig*>(host_sample->data());
        std::vector<std::string> mask_failures(b);
        bool masked = false;
        for (std::size_t j = 0; j < b; ++j) {
            const SampleRow& row = rows[j];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (const auto& job = column_masks[j]) {
                job->wait();
                batch[j]->mask_cost.observe(job->seconds());
                mask_failures[j] = runtime::grammar_mask_problem(*job);
                if (mask_failures[j].empty()) {
                    // Columns past the row's own drafts are never taken; they stay unrestricted.
                    auto* words = static_cast<std::uint32_t*>(host_mask->data()) + j * w * mask_words();
                    std::copy_n(job->masks(), job->columns() * mask_words(), words);
                    std::fill(words + job->columns() * mask_words(), words + w * mask_words(),
                              ~std::uint32_t{0});
                    config.token_mask =
                        static_cast<const std::uint32_t*>(token_mask.p) + j * w * mask_words();
                    config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                    masked                   = true;
                }
            }
            configs[j] = config;
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       b * w * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sample_config.p, configs, b * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        // Drafts, live draft counts and the tokens each request fed before the round.
        auto* staged = static_cast<std::int32_t*>(host_spec->data());
        std::copy(proposed.begin(), proposed.end(), staged);
        for (std::size_t j = 0; j < b; ++j) {
            staged[b * k + j]     = static_cast<std::int32_t>(draft_extents[j]);
            staged[b * k + b + j] = static_cast<std::int32_t>(batch[j]->position);
        }
        // Past the licensed run (b * (k + 2) + b * w + 2 * b): the rows' first columns.
        auto* staged_starts = staged + b * (k + 4) + b * w;
        std::copy(starts.begin(), starts.end(), staged_starts);
        CUDA_CHECK(
            cudaMemcpyAsync(spec_drafts.p, staged, b * k * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(spec_extents.p, staged + b * k, b * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(spec_lengths.p, staged + b * k + b, b * 4,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(spec_columns.p, staged_starts, b * 4, cudaMemcpyHostToDevice,
                                   stream));
        const auto rows_n         = static_cast<std::int32_t>(b);
        const Tensor logits       = executor.logits(static_cast<std::uint32_t>(verified_columns));
        const auto* device_config = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const Tensor drafted(spec_drafts.p, DType::I32, {static_cast<std::int32_t>(k), rows_n});
        // The tokens' logprob records, from the distributions their columns are drawn from,
        // before the acceptance adds the round's tokens to the penalty counts.
        const bool gather     = std::any_of(rows.begin(), rows.end(),
                                            [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = b * w * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values     = reinterpret_cast<float*>(
            host_ids + slots.size() * (std::size_t(drafts) + 1) * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, rows_n});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, rows_n});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, rows_n});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, rows_n}), device_config, &drafted,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        for (std::size_t j = 0; j < b; ++j) {
            if (!rows[j].counts) { continue; }
            const std::size_t at = std::size_t(rows[j].slot) * domain * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(counts_backup.p) + at,
                                       static_cast<const std::byte*>(token_counts.p) + at,
                                       std::size_t(domain) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        Tensor targets(spec_targets.p, DType::I32, {verified_columns});
        ops::argmax(logits, targets, static_cast<std::int32_t>(domain), stream);
        Tensor extents(spec_extents.p, DType::I32, {rows_n});
        Tensor lengths(spec_lengths.p, DType::I32, {rows_n});
        Tensor round_anchors(spec_anchors.p, DType::I32, {rows_n});
        Tensor licensed(spec_licensed.p, DType::I32, {columns, rows_n});
        Tensor counts(spec_counts.p, DType::I32, {rows_n});
        Tensor accepted(spec_accepted.p, DType::I32, {rows_n});
        {
            auto scope = sample_workspace->scope();
            const Tensor column_starts(spec_columns.p, DType::I32, {rows_n});
            ops::speculative_accept_coupled_drafts(
                targets, logits, drafted, extents, lengths, round_anchors, licensed, counts,
                accepted, static_cast<std::int32_t>(domain), device_config, *sample_workspace,
                stream, &column_starts);
        }
        auto* host = staged + b * (k + 2);
        CUDA_CHECK(
            cudaMemcpyAsync(host, spec_licensed.p, b * w * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(host + b * w, spec_counts.p, b * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host + b * w + b, spec_accepted.p, b * 4, cudaMemcpyDeviceToHost,
                                   stream));
        NINFER_CUDA_STAGE("verify.sample");
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();

        // The output policy takes its part of each licensed run; the executor then keeps the tokens
        // fed up to the last one taken.
        std::vector<std::uint32_t> kept(b, 1);
        std::vector<char> failed(b, 0);
        for (std::size_t j = 0; j < b; ++j) {
            const auto& request           = batch[j];
            Request& r                    = *request;
            const std::int32_t licensed_n = host[b * w + j];
            const std::int32_t drafts_n   = host[b * w + b + j];
            const std::int32_t* run       = host + j * w;
            if (licensed_n < 1 || licensed_n > columns) {
                throw std::runtime_error("DeepSeek-V4.1 verification returned an invalid licensed run");
            }
            // Non-finite logits (the sampler's marker) or an id outside the vocabulary in the run:
            // this request ends, the round's other rows commit.
            const auto bad = std::find_if(run, run + licensed_n, [&](std::int32_t token) {
                return token < 0 || std::uint32_t(token) >= domain;
            });
            if (bad != run + licensed_n) {
                try {
                    throw_numerical_failure(r, *bad);
                } catch (...) { fail(request, std::current_exception()); }
                failed[j] = 1;
                continue;
            }
            std::vector<runtime::RawTokenLogprob> records;
            if (rows[j].logprobs) {
                for (std::int32_t i = 0; i < licensed_n; ++i) {
                    runtime::RawTokenLogprob record{.id = run[i], .logprob = kLogprobSentinel};
                    for (std::size_t t = 0; t < kMaximumTokenLogprobs; ++t) {
                        const std::size_t at = (j * w + std::size_t(i)) * kMaximumTokenLogprobs + t;
                        record.top_ids[t]    = host_ids[at];
                        record.top_values[t] = host_values[at];
                        if (host_ids[at] == run[i]) { record.logprob = host_values[at]; }
                    }
                    records.push_back(record);
                }
            }
            r.speculative.rounds += 1;
            r.speculative.drafted_tokens += draft_extents[j];
            r.speculative.accepted_tokens += std::uint32_t(drafts_n);
            if (looked_up[j] != 0) {
                // Reported with the n-gram proposals as well: the context, not a model, proposed them.
                ++r.speculative.ngram_rounds;
                r.speculative.ngram_drafted_tokens += draft_extents[j];
                r.speculative.ngram_accepted_tokens += std::uint32_t(drafts_n);
            }
            for (std::int32_t i = 0; i < drafts_n; ++i) {
                ++r.speculative.accepted_per_position[i];
            }
            const std::span<const TokenId> run_tokens(run, std::size_t(licensed_n));
            std::uint32_t taken = 0;
            if (!mask_failures[j].empty()) {
                fail(request, std::make_exception_ptr(RequestError(
                                  RequestErrorKind::Unavailable, "structured output: " + mask_failures[j])));
                failed[j] = 1;
            } else {
                try {
                    taken = accept(request, run_tokens, records, false,
                                   Draws{.logits = &logits, .column = std::size_t(starts[j])});
                } catch (...) {
                    fail(request, std::current_exception());
                    failed[j] = 1;
                }
            }
            // The tokens counted as sampled: those taken, or the first when none was. A rewind to
            // a banned word's hold feeds the tokens taken before it and counts only those.
            const bool rewound = r.words_rewind.has_value();
            kept[j] = rewound ? taken + 1 : std::max<std::uint32_t>(taken, 1);
            const std::uint32_t counted = rewound ? taken : kept[j];
            if (counted < std::uint32_t(licensed_n) && active(request) && rows[j].counts) {
                // The acceptance counted the whole run; the request keeps only its prefix.
                const std::size_t at = std::size_t(r.slot) * domain * sizeof(std::int32_t);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(token_counts.p) + at,
                                           static_cast<const std::byte*>(counts_backup.p) + at,
                                           std::size_t(domain) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
                if (counted > 0) {
                    const Tensor ids(static_cast<std::int32_t*>(spec_licensed.p) + j * w,
                                     DType::I32, {static_cast<std::int32_t>(counted)});
                    Tensor row_counts(static_cast<std::int32_t*>(token_counts.p) +
                                          std::size_t(r.slot) * domain,
                                      DType::I32, {static_cast<std::int32_t>(domain)});
                    ops::increment_token_counts(ids, row_counts, stream);
                }
            }
        }
        // A row whose stop string's match began inside its run also keeps the state after the
        // tokens before the match.
        std::vector<std::uint32_t> hold_after(b, 0);
        std::vector<models::deepseek_v41::SequenceSnapshot*> holds(b, nullptr);
        for (std::size_t j = 0; j < b; ++j) {
            const auto after = std::exchange(batch[j]->hold_after, std::nullopt);
            if (!after || failed[j] || !holds_ready) { continue; }
            hold_after[j] = std::min(*after, kept[j]);
            holds[j]      = &slots[batch[j]->slot].hold;
        }
        const std::uint32_t held = executor.commit(sequences, kept, hold_after, holds);
        NINFER_CUDA_STAGE("commit");
        for (std::size_t j = 0; j < b; ++j) {
            Request& r = *batch[j];
            if (failed[j]) { continue; }
            Slot& slot = slots[r.slot];
            if (hold_after[j] != 0) {
                // A match that began without a state kept leaves none of an earlier one either.
                slot.hold_tokens = (held >> j & 1U) != 0
                                       ? static_cast<std::uint32_t>(slot.fed.size()) + hold_after[j]
                                       : 0;
            }
            // The verification fed the anchor and the drafts; the sequence keeps the first ones.
            slot.fed.insert(slot.fed.end(), tokens.begin() + starts[j],
                            tokens.begin() + starts[j] + std::ptrdiff_t(kept[j]));
            r.position += kept[j];
            if (r.stop_rewind) { rewind_to_hold(r); }
            try {
                // A request the round ended finishes on the session its slot keeps now.
                if (const auto reason = std::exchange(r.finish_after_commit, std::nullopt)) {
                    finish(batch[j], *reason);
                }
                if (r.words_rewind) { complete_words_rewind(r); }
                check_capacity(batch[j]);
            } catch (...) {
                fail(batch[j], std::current_exception());
                continue;
            }
            if (r.constrained) { next_mask(batch[j]); }
        }
    }

    std::vector<float> score(const std::vector<TokenId>& window, std::uint32_t window_target) {
        auto& executor = *instance.executor;
        if (window.size() < 2 || window_target == 0 || window_target >= window.size() ||
            window.size() > max_context) {
            throw std::invalid_argument("score: invalid token window");
        }
        // DeepSeek-V4.1 reads every sequence from <｜begin▁of▁sentence｜>: a window that lacks it
        // gets one in front.
        std::vector<TokenId> tokens;
        std::uint32_t first_target = window_target;
        if (window.front() != kBos) {
            tokens.push_back(kBos);
            ++first_target;
        }
        tokens.insert(tokens.end(), window.begin(), window.end());
        executor.reset(0);
        executor.set_lora(0, instance.default_lora, instance.default_lora_key);
        // Scoring reads the model as a completion runs it, LoopCD-Hidden on.
        executor.set_loop_cd(0, true);
        slots[0].fed.clear();
        slots[0].anchor.clear();
        slots[0].media.clear();
        slots[0].anchor_media.clear();
        if (const auto n = static_cast<std::uint32_t>(tokens.size()); !context_fits(0, n)) {
            throw std::invalid_argument(std::string("score: ") +
                                        (executor.paged_kv() ? "the KV page pool"
                                                             : "the shared attention caches") +
                                        " cannot hold the window beside the running requests");
        } else {
            hold_context(0, n);
        }
        std::vector<float> out = score_window(executor, tokens, first_target,
                                              static_cast<std::int32_t>(domain), score_targets,
                                              score_out);
        save_expert_profile();
        return out;
    }
};

DeepSeekV41Core::Submission::Submission(DeepSeekV41Core& owner, std::shared_ptr<Request> request,
                                   std::optional<std::uint32_t> budget) noexcept
    : owner_(&owner), request_(std::move(request)), effective_thinking_budget_(budget) {}

DeepSeekV41Core::Submission::~Submission() {
    if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
}

DeepSeekV41Core::Submission::Submission(Submission&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)),
      effective_thinking_budget_(other.effective_thinking_budget_) {}

DeepSeekV41Core::Submission& DeepSeekV41Core::Submission::operator=(Submission&& other) noexcept {
    if (this != &other) {
        if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
        owner_                     = std::exchange(other.owner_, nullptr);
        request_                   = std::move(other.request_);
        effective_thinking_budget_ = other.effective_thinking_budget_;
    }
    return *this;
}

GenerationResult DeepSeekV41Core::Submission::wait(OutputSink* sink,
                                              const CancellationView& cancellation) {
    if (request_ == nullptr) { throw std::logic_error("submission is empty"); }
    const std::shared_ptr<Request> request = std::move(request_);
    const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
    if (streaming != (sink != nullptr)) {
        request->cancelled.store(true, std::memory_order_release);
        throw std::invalid_argument(
            "GenerationHandle wait sink does not match its submitted consumer mode");
    }
    std::exception_ptr caller_error;
    for (;;) {
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
        bool done = false;
        {
            std::unique_lock lock(request->mutex);
            request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                return request->response_done || request->stream_start.has_value() ||
                       request->stream_progress.has_value() || !request->events.empty();
            });
            start    = std::exchange(request->stream_start, std::nullopt);
            progress = std::exchange(request->stream_progress, std::nullopt);
            events.swap(request->events);
            done = request->response_done;
        }
        if (caller_error == nullptr && sink != nullptr) {
            try {
                if (start) { sink->start(std::move(*start)); }
                if (progress) { sink->progress(std::move(*progress)); }
                for (auto& event : events) {
                    if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                        sink->timing(*timing);
                    } else {
                        sink->publish(std::move(std::get<OutputDelta>(event)));
                    }
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (caller_error == nullptr) {
            try {
                if (cancellation.requested()) {
                    request->cancelled.store(true, std::memory_order_release);
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (!done) { continue; }
        if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
        std::lock_guard lock(request->mutex);
        if (request->error != nullptr) { std::rethrow_exception(request->error); }
        return std::move(request->result);
    }
}

DeepSeekV41Core::DeepSeekV41Core(DeepSeekV41Instance& instance, DeviceContext& device,
                       const EngineOptions& options)
    : impl_(std::make_unique<Impl>(instance, device, options)) {
    if (options.max_concurrency == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine core bounds are invalid");
    }
}

DeepSeekV41Core::~DeepSeekV41Core() = default;

void DeepSeekV41Core::stop() noexcept {
    {
        std::lock_guard lock(impl_->queue_mutex);
        impl_->stopping = true;
    }
    impl_->queue_cv.notify_all();
}

SessionSlotRecord DeepSeekV41Core::save_slot(std::uint32_t slot,
                                             const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return save_slot_record(*impl_, slot, expected_digest);
    });
}

std::pair<std::uint32_t, std::string> DeepSeekV41Core::restore_slot(std::uint32_t slot,
                                                         std::span<const std::uint8_t> record) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return restore_slot_record(*impl_, slot, record);
    });
}

std::uint32_t DeepSeekV41Core::erase_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return erase_slot_session(*impl_, slot, expected_digest);
    });
}

void DeepSeekV41Core::clear_context_cache() {
    impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv,
                             [&] { runtime::clear_context_cache(*impl_); });
}

std::vector<SlotState> DeepSeekV41Core::slot_states() const {
    std::lock_guard lock(impl_->stats_mutex);
    std::vector<SlotState> states = impl_->session.published;
    states.resize(impl_->slots.size());
    return states;
}

std::shared_ptr<DeepSeekV41Core::Request>
DeepSeekV41Core::make_request(GroupMember& member, std::optional<std::uint32_t>& budget_out) {
    models::qwen3_5::PreparedPrompt& prompt         = member.prompt;
    const PromptSummary& prompt_summary             = member.prompt_summary;
    const double prepare_seconds                    = member.prepare_seconds;
    ResolvedRequestOptions& options                 = member.options;
    const OutputConsumerMode consumer_mode          = member.consumer_mode;
    const GenerationObservationOptions& observation = member.observation;
    Clock::time_point& pending_deadline             = member.pending_deadline;
    const auto submitted                            = Clock::now();
    for (const TokenId id : options.execution.readout_tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
            throw std::invalid_argument("readout token is outside the public token domain");
        }
    }
    if (const auto& branches = options.execution.branches) {
        if (branches->empty() || options.execution.grammar ||
            prompt.token_ids().size() + 1 > impl_->max_context) {
            throw std::invalid_argument("a branched read needs branches and a text prompt");
        }
        for (const runtime::ReadBranch& branch : *branches) {
            if (branch.tokens.empty() ||
                prompt.token_ids().size() + branch.tokens.size() > impl_->max_context) {
                throw std::invalid_argument("a branch needs tokens within the context");
            }
            for (const TokenId id : branch.readout_tokens) {
                if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
                    throw std::invalid_argument("readout token is outside the public token domain");
                }
            }
        }
    }
    if (options.execution.structured_output.kind != StructuredOutputKind::None &&
        !impl_->structured_output) {
        throw std::invalid_argument(
            "structured output requires an Engine started with structured_output");
    }
    if (!options.execution.bad_words.empty() && !impl_->structured_output) {
        throw std::invalid_argument("bad_words require an Engine started with structured_output");
    }
    if (!options.execution.banned_scripts.empty() && !impl_->structured_output) {
        throw std::invalid_argument(
            "banned_scripts require an Engine started with structured_output");
    }
    if (pending_deadline == Clock::time_point{}) {
        pending_deadline = submitted + impl_->pending_timeout;
    }
    auto request = std::make_shared<Request>();
    request->prompt_tokens =
        std::vector<TokenId>(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        const auto& data     = models::qwen3_5::PreparedPromptAccess::view(prompt);
        request->lora_scales = data.lora_scales;
        request->lora_key    = data.lora_key;
        const auto& identity = data.identity;
        if (options.execution.branches && data.has_media()) {
            throw std::invalid_argument("a branched read needs a text prompt");
        }
        if (data.has_media() && !impl_->instance.executor->vision()) {
            throw std::invalid_argument("Vision is disabled for this Engine");
        }
        for (const auto& item : data.vision_items) {
            for (const auto& span : item.token_spans) {
                request->media.push_back(MediaMark{.begin = std::uint32_t(span.begin),
                                                   .count = std::uint32_t(span.count),
                                                   .key   = image_key(item)});
            }
        }
        std::sort(request->media.begin(), request->media.end(),
                  [](const MediaMark& a, const MediaMark& b) { return a.begin < b.begin; });
        const auto prompt_n  = static_cast<std::uint32_t>(request->prompt_tokens.size());
        request->scores_prompt = options.execution.prompt_logprobs;
        if (request->scores_prompt && (data.has_media() || options.execution.branches)) {
            throw std::invalid_argument("prompt_logprobs scores text prompts without branches");
        }
        // A scored prompt computes every position and leaves nothing in the context cache.
        request->reusable    = options.execution.allow_prefix_reuse && identity.reusable &&
                               !request->scores_prompt;
        request->disposable  = data.tap_hints.disposable;
        request->loop_cd_off = data.loop_cd_off;
        request->anchor_at   = prompt_n;
        if (identity.rewrite_checkpoint &&
            identity.rewrite_checkpoint->kind ==
                models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            identity.rewrite_checkpoint->frontier > 0 &&
            identity.rewrite_checkpoint->frontier < prompt_n) {
            request->anchor_at = identity.rewrite_checkpoint->frontier;
        }
        // Where the template closes the prompt's last message: the turn closure, or the end.
        const std::uint32_t closed_at = request->anchor_at;
        // Shared prefixes worth an image of their own: a declared or structural boundary, and the
        // protocol's default one (DefaultAutomatic: OpenAI and Anthropic put it where the prompt's
        // last message ends), where a repeat of the prompt resumes, and the next turn when the
        // template rewrites what follows it. DeepSeek-V4.1's images are small (about 1 KB a
        // position), so that one costs little each turn, and the anchor stays where the template
        // closes the prompt: a next turn that keeps the closure resumes after it (the other
        // families move the anchor to the default boundary instead).
        for (const auto& opportunity : data.context_cache.opportunities) {
            const auto evidence   = opportunity.evidence;
            const bool structural = has_shared_candidate_evidence(
                evidence, SharedCandidateEvidence::ExplicitBoundary |
                              SharedCandidateEvidence::RequestedAutomatic |
                              SharedCandidateEvidence::DefaultAutomatic |
                              SharedCandidateEvidence::EngineStructural);
            const std::uint32_t frontier = opportunity.frontier;
            if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && structural &&
                frontier > 0 && frontier < request->anchor_at && impl_->image_pays(frontier)) {
                request->shared_at.push_back(frontier);
            }
        }
        std::sort(request->shared_at.begin(), request->shared_at.end());
        request->shared_at.erase(std::unique(request->shared_at.begin(), request->shared_at.end()),
                                 request->shared_at.end());
        // The checkpoint lies in the last message as the template closes it.
        request->closed_at          = closed_at;
        request->message_checkpoint = MessageCheckpoint::at(
            data.tap_hints.hints, closed_at, Impl::kept_states(*request), request->media);
        impl_->place_checkpoint(*request, 0);
    }
    request->prompt_summary  = prompt_summary;
    request->prepare_seconds = prepare_seconds;
    request->consumer_mode   = consumer_mode;
    request->observation     = observation;
    request->deadline        = pending_deadline;
    request->submitted       = submitted;
    apply_effective_thinking_budget(
        options.execution.thinking,
        effective_output_capacity(options.execution.requested_output_tokens, impl_->max_context,
                                  prompt_summary.prompt_tokens),
        impl_->instance.frontend.thinking_control_token_count());
    request->output = impl_->instance.frontend.make_output_session(
        prompt, options.stop, options.output, options.execution.thinking,
        options.execution.structured_output, options.execution.bad_words,
        options.execution.banned_scripts);
    // Strict tool arguments bring a grammar without a structured final format.
    if (request->output.grammar_state() && !impl_->structured_output) {
        throw std::invalid_argument(
            "strict tool arguments require an Engine started with structured_output");
    }
    const std::optional<std::uint32_t> budget = request->output.thinking_stats().effective_budget;
    request->prompt                           = std::move(prompt);
    request->options                          = std::move(options);
    request->branches                         = request->options.execution.branches;
    budget_out                                = budget;
    return request;
}

DeepSeekV41Core::Submission DeepSeekV41Core::submit(models::qwen3_5::PreparedPrompt prompt,
                                          PromptSummary prompt_summary, double prepare_seconds,
                                          ResolvedRequestOptions options,
                                          OutputConsumerMode consumer_mode,
                                          GenerationObservationOptions observation,
                                          Clock::time_point pending_deadline) {
    std::vector<GroupMember> one;
    one.push_back(GroupMember{.prompt           = std::move(prompt),
                              .prompt_summary   = prompt_summary,
                              .prepare_seconds  = prepare_seconds,
                              .options          = std::move(options),
                              .consumer_mode    = consumer_mode,
                              .observation      = observation,
                              .pending_deadline = pending_deadline});
    return std::move(submit_group(std::move(one)).front());
}

std::vector<DeepSeekV41Core::Submission> DeepSeekV41Core::submit_group(std::vector<GroupMember> group) {
    std::vector<std::shared_ptr<Request>> requests;
    std::vector<std::optional<std::uint32_t>> budgets(group.size());
    requests.reserve(group.size());
    for (std::size_t k = 0; k < group.size(); ++k) {
        requests.push_back(make_request(group[k], budgets[k]));
    }
    if (requests.empty()) { return {}; }
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding + requests.size() > impl_->max_outstanding) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        impl_->outstanding += requests.size();
        for (const auto& request : requests) {
            request->id = impl_->next_id++;
            impl_->pending.push_back(request);
        }
    }
    impl_->queue_cv.notify_one();
    impl_->publish_queue();
    std::vector<Submission> submissions;
    submissions.reserve(requests.size());
    for (std::size_t k = 0; k < requests.size(); ++k) {
        submissions.push_back(Submission(*this, std::move(requests[k]), budgets[k]));
    }
    return submissions;
}

std::vector<float> DeepSeekV41Core::score(models::qwen3_5::PreparedPrompt prompt,
                                     std::uint32_t first_target) {
    if (models::qwen3_5::PreparedPromptAccess::view(prompt).has_media()) {
        throw std::invalid_argument("DeepSeek-V4.1 scores text prompts only");
    }
    const std::vector<TokenId> tokens(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding != 0) {
            throw std::logic_error("score requires an idle DeepSeek-V4.1 Engine");
        }
        ++impl_->outstanding;
    }
    struct Release {
        Impl& impl;
        ~Release() {
            std::lock_guard lock(impl.queue_mutex);
            --impl.outstanding;
        }
    } release{*impl_};

    const DeviceWaitWatch watched(impl_->device, "DeepSeek-V4.1 scoring caller");
    impl_->device.bind_to_current_thread();
    return impl_->score(tokens, first_target);
}

MemorySummary DeepSeekV41Core::memory_summary() const {
    const auto& stats = impl_->instance.model->storage_stats();
    const auto memory = impl_->instance.executor->memory();
    const auto arena  = [](std::uint64_t bytes) { return ArenaMemorySummary{bytes, bytes, bytes}; };
    MemorySummary out;
    out.device      = impl_->device.rank(0).device;
    out.max_context = impl_->max_context;
    out.kv_capacity = device_kv_capacity(*impl_);
    if (const auto memory = impl_->instance.executor->memory(); memory.kv_pages != 0) {
        out.kv_capacity = std::min(out.kv_capacity, memory.kv_page_positions);
        out.kv_capacity_page_groups     = memory.kv_pages;
        out.kv_capacity_max_page_groups = memory.kv_pages;
    }
    out.kv_cache    = KvCacheStorage::BFloat16;
    out.host_kv_capacity_bytes = impl_->store.host_budget();
    out.host_cache_refused_bytes = impl_->host_refused;
    {
        std::lock_guard lock(impl_->stats_mutex);
        out.host_kv_occupied_bytes = impl_->stats.host_kv_occupied_bytes;
    }
    // A DSpine drafter's weights load beside the model's on its first device.
    const auto* drafter = impl_->instance.model->dspine();
    const std::uint64_t drafter_weights = drafter != nullptr ? drafter->device_bytes() : 0U;
    const std::uint64_t model_weights =
        stats.device_capacity_by_rank.empty() ? 0 : stats.device_capacity_by_rank[0];
    out.weights   = arena(model_weights + drafter_weights);
    out.sequence  = {memory.kv_bytes, memory.kv_backed_bytes, memory.kv_backed_bytes};
    out.workspace = arena(memory.workspace_bytes + memory.experts.bank_bytes +
                          memory.experts.metadata_bytes);
    out.kv_payload_bytes              = memory.kv_bytes;
    out.expert_cache_bytes = memory.experts.cache_bytes;
    out.runtime_reservation_bytes = memory.kv_bytes + memory.workspace_bytes +
        memory.experts.cache_bytes + memory.experts.bank_bytes + memory.experts.metadata_bytes +
        memory.dspine_bytes;
    out.available_after_weights_bytes = impl_->instance.free_after_weights;
    out.available_after_startup_bytes = impl_->instance.free_after_startup;
    if (impl_->instance.vision_budget > 0) {
        const bool pinned = impl_->instance.model->vision_placement() ==
                            models::deepseek_v41::VisionPlacement::Pinned;
        VisionWorkspaceMemorySummary vision{
            .aggregate_prompt_tokens = impl_->max_context,
            .max_item_tokens         = impl_->instance.vision_budget,
            .encode_peak_bytes       = memory.vision_encode_bytes,
            .residency = pinned ? VisionResidency::Overlay : VisionResidency::Resident};
        if (pinned) {
            vision.window_capacity_bytes = memory.vision_owned_bytes;
            vision.pinned_weight_bytes   = stats.pinned_bytes - impl_->instance.model->expert_pinned_bytes();
        }
        out.vision_workspace = vision;
    }
    return out;
}

RuntimeStats DeepSeekV41Core::runtime_stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    auto stats = impl_->stats;
    const auto experts = impl_->instance.executor->expert_stats();
    stats.experts.routes = experts.pairs;
    stats.experts.hits = experts.pair_hits;
    stats.experts.cpu_routes = experts.cpu_pairs;
    stats.experts.admitted = experts.admissions + experts.lent_admissions;
    const auto memory = impl_->instance.executor->memory().experts;
    stats.experts.slots = memory.cache_slots + memory.lent_slots;
    stats.experts.transferred_bytes = experts.copied_bytes;
    return stats;
}

bool DeepSeekV41Core::is_available() const {
    std::lock_guard lock(impl_->queue_mutex);
    return !impl_->stopping && !impl_->failed;
}

bool DeepSeekV41Core::has_failed() const {
    std::lock_guard lock(impl_->queue_mutex);
    return impl_->failed;
}

} // namespace ninfer::runtime
