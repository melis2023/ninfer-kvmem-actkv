#include "runtime/engine/qwen4_exp_core.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/host_memory.h"
#include "core/host_pages.h"
#include "core/file_read_error.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/paged_kv_page.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/proposal_rows.h"
#include "models/direction.h"
#include "models/qwen3_5/frontend/steering.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "models/qwen3_5/program/vision_wave_plan.h"
#include "models/qwen4_exp/ngram_component.h"
#include "models/qwen4_exp/streamed_kv_policy.h"
#include "models/qwen4_exp/ngram_profile.h"
#include "models/qwen4_exp/verification.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/draft_sampling.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/mtp_adaptive.h"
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
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/prompt_scores.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <bit>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <variant>

namespace ninfer::runtime {
namespace {

// Prompt chunks in one prefill step while other requests decode (see prompt_step).
constexpr std::uint32_t kPeerSpanChunks = 2;
// The most prompt tokens one step of a scored prompt (ExecutionOptions::prompt_logprobs) runs,
// each leaving its logits, as in the other families.
constexpr std::uint32_t kMaxPromptScoreColumns = 256;

using Clock = std::chrono::steady_clock;

// Device memory the expert cache aims to leave free when it takes the rest after startup, for
// what requests still allocate: kernels the warm-up did not reach and library workspaces.
constexpr std::uint64_t kGrowthMargin = 384ULL << 20;

// The same for a streamed-KV prompt span beside device experts (Executor::add_history_span). On an
// RTX 3090, Qwen4-35B-A3B with MTP ran a 1,048,098-token prompt and its decode with 79 MiB free.
constexpr std::uint64_t kHistorySpanMargin = 128ULL << 20;

// Tensor parallelism without --prefill-chunk: prompt chunks of this many tokens where every device
// has the room. The executor runs them in pieces of 1024 whose exchanges cross while the next
// piece computes, so a chunk computes what chunks of 1024 do.
constexpr std::uint32_t kTensorPrefillChunk = 2048;

// One sequence without --prefill-chunk: the widest of these steps that leaves kWideChunkMargin,
// for the kernels and graphs the warm-up loads and what requests still allocate. Qwen4-35B-A3B
// UD-IQ4_XS prompts of 30,831 tokens ran at 5,175, 6,042 and 6,517 tok/s in steps of 1,024, 2,048
// and 4,096 on an RTX 3090. Several sequences keep 1,024: a wider step would hold the decoding
// ones back for longer. So does streamed KV, whose pools the wider step shrinks: on an RTX 4090 at
// 262,144 positions it ran prompts of 2,109 to 65,301 tokens at 0.91-0.98 of their speed.
constexpr std::array<std::uint32_t, 2> kWidePrefillChunks{4096, 2048};
constexpr std::uint64_t kWideChunkMargin = 384ULL << 20;

// --vision-residency auto where one device holds every expert: the tower stays on it where the
// weights leave room for the requests' whole context and for this much beside it at hidden 2048,
// which the widest prompt step, the recurrent states with their snapshots, the graphs and the
// margins take (Qwen4-35B-A3B with MTP and Vision: 2,223 MiB on an RTX 4090, and 384 of margin).
// The shared-slot choice for partly pinned A3B experts keeps the same room beside the weights.
constexpr std::uint64_t kVisionRoom = 2608ULL << 20;

// Every position's sparse-attention KV and index keys of all the requests, the MTP block's with
// them: what a context whose KV does not stream takes on the device.
std::uint64_t context_bytes(const models::qwen4_exp::TextConfig& text, const EngineOptions& options,
                            bool mtp) {
    std::uint64_t states = mtp ? 1 : 0;
    for (std::uint32_t visit = 0; visit < text.visits(); ++visit) {
        states += text.layer_types[text.visit_layer(visit)] !=
                  models::qwen4_exp::MixerKind::GatedDeltaNet;
    }
    const auto layout = paged_kv_storage_layout(options.kv_cache, static_cast<int>(text.head_dim));
    const std::uint32_t resident = models::qwen4_exp::resident_positions(
        options.kv_resident_positions, options.tensor_parallel, options.expert_residency,
        options.kv_cache);
    const std::uint64_t positions =
        resident != 0 ? std::min(resident, options.max_context) : options.max_context;
    const std::uint64_t keys =
        std::uint64_t(qsa_indexer_row_bytes(options.qsa_indexer_dtype, text.indexer_head_dim)) *
        options.max_context / text.indexer_compress_ratio;
    return states * options.max_concurrency *
           (positions * text.num_key_value_heads * layout.physical_bytes_per_token_head() + keys);
}

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// Requests fail alone on their own errors; anything else may have left the device in an unknown
// state, so it fails the Engine.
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

// A prompt's media unit (an image, or a video's frames between two timestamps): its tokens
// [begin, begin + count) and a key of what they encode, the item's digest, modality, grid and
// timestamps and the unit's index. Media tokens are placeholders, so a prefix is the same only
// with the same units; the context cache stores them beside the tokens (16 bytes each on disk).
using MediaMark = ContextMediaMark;

// An image's n-gram context, whether the drafter followed its state and whether it ran without the
// loop adapter's LoopCD-Hidden cross a record beside its position.
struct FlashNextImageHeader : LoraImageHeader<models::qwen4_exp::SequenceImage> {
    static void write(const models::qwen4_exp::SequenceImage& header,
                      std::vector<std::byte>& extra) {
        const std::uint32_t follows = (header.drafter_follows ? 1U : 0U) |
                                      (header.loop_cd_off ? 2U : 0U) |
                                      (header.lora != ContextImageIdentity{} ? 4U : 0U);
        const auto& previous        = header.context.previous;
        extra.resize(4 + 4 * previous.size());
        std::memcpy(extra.data(), &follows, 4);
        std::memcpy(extra.data() + 4, previous.data(), 4 * previous.size());
        if (follows & 4U) {
            extra.resize(extra.size() + sizeof(header.lora));
            std::memcpy(extra.data() + extra.size() - sizeof(header.lora), header.lora.data(),
                        sizeof(header.lora));
        }
    }

    static bool read(std::span<const std::byte> extra, models::qwen4_exp::SequenceImage& header) {
        if (extra.size() < 4 || extra.size() % 4 != 0) { return false; }
        std::uint32_t follows = 0;
        std::memcpy(&follows, extra.data(), 4);
        if (follows > 7) { return false; }
        header.lora = {};
        if (follows & 4U) {
            if (extra.size() < 4 + sizeof(header.lora)) { return false; }
            std::memcpy(header.lora.data(), extra.data() + extra.size() - sizeof(header.lora),
                        sizeof(header.lora));
            extra = extra.first(extra.size() - sizeof(header.lora));
        }
        header.drafter_follows = (follows & 1U) != 0;
        header.loop_cd_off     = (follows & 2U) != 0;
        header.context.previous.resize((extra.size() - 4) / 4);
        std::memcpy(header.context.previous.data(), extra.data() + 4, extra.size() - 4);
        return true;
    }
};

std::uint64_t unit_key(const models::qwen3_5::VisionItem& item, std::size_t unit) {
    std::uint64_t key = 1469598103934665603ULL; // FNV-1a
    const auto mix    = [&](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            key ^= (value >> (8 * i)) & 0xFFU;
            key *= 1099511628211ULL;
        }
    };
    for (const std::uint8_t byte : item.content_digest) { mix(byte); }
    mix(static_cast<std::uint64_t>(item.modality));
    mix(std::uint64_t(item.grid.temporal));
    mix(std::uint64_t(item.grid.height));
    mix(std::uint64_t(item.grid.width));
    for (const double stamp : item.timestamps) { mix(std::bit_cast<std::uint64_t>(stamp)); }
    mix(unit);
    return key;
}

} // namespace

bool is_qwen4_exp_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) { return false; }
    std::optional<artifact::Reader> reader;
    try {
        reader.emplace(path);
    } catch (const std::exception&) { return false; }
    if (models::qwen4_exp::is_ngram_table_artifact(*reader)) {
        throw std::invalid_argument(path.string() +
                                    " is a Qwen3.8-Flash-Next n-gram table, not a model; pass it "
                                    "with --ngram-table next to the model");
    }
    return models::qwen4_exp::is_qwen4_exp(*reader);
}

ConstructedQwen4Exp construct_qwen4_exp(EngineOptions& options, DeviceContext& device) {
    const auto start = Clock::now();
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    // A loop adapter overlay joins the artifact's directory: its `loop` component replaces the
    // artifact's (artifact::Reader).
    std::vector<std::filesystem::path> overlays;
    if (!options.loop_depth.adapter.empty()) { overlays.push_back(options.loop_depth.adapter); }
    const artifact::Reader reader(options.artifact_path, overlays, weight_values(options));
    const auto text = models::qwen4_exp::parse_text_config(reader.directory(), options.loop_depth);
    // Qwen3.8-Flash-Next, Qwen4-35B-A3B or dense Qwen4, in messages.
    const std::string family = models::qwen4_exp::family_name(text);
    if (options.prefill_stall_budget_ms != 0) {
        throw std::invalid_argument(family + " sizes its own prefill steps; "
                                    "--prefill-stall-budget-ms applies to Qwen3.5-family models");
    }
    if (options.peer_prefill_span_chunks > 8) {
        throw std::invalid_argument(family + " peer-prefill span chunks must be in [0,8]");
    }
    if (options.enable_vision && options.vision_residency == VisionResidency::Cpu) {
        throw std::invalid_argument(family + " runs its Vision tower on the GPU "
                                    "(--vision-residency resident|overlay)");
    }
    if (text.dense() && options.expert_residency != ExpertResidency::Device) {
        throw std::invalid_argument("dense Qwen4 has no routed experts: --expert-residency "
                                    "host and disk apply to MoE models");
    }
    if (text.dense() && (options.expert_cache_bytes ||
                         options.hybrid_experts.dma_share ||
                         options.hybrid_experts.host_bytes ||
                         options.hybrid_experts.locked_bytes ||
                         options.hybrid_experts.cpu_threads != 0 ||
                         options.hybrid_experts.mapped_misses ||
                         options.hybrid_experts.tail_skip_rank != 0 ||
                         options.hybrid_experts.prefill_buffers != 0 ||
                         options.hybrid_experts.adaptive_cache ||
                         options.hybrid_experts.route_bias != 0 ||
                         !options.hybrid_experts.routing_profile.empty() ||
                         !options.hybrid_experts.record_profile.empty() ||
                         !options.hybrid_experts.map.empty())) {
        throw std::invalid_argument("dense Qwen4 has no routed experts: the expert cache, CPU "
                                    "share, miss, route bias, profile and map options apply to "
                                    "MoE models");
    }
    const SpeculativeOptions& speculative = options.speculative;
    if (speculative.backend == SpeculativeBackend::DFlash ||
        speculative.backend == SpeculativeBackend::DSpark) {
        throw std::invalid_argument(family + " drafts with its MTP block (--spec mtp), its DFlash2 "
                                    "drafter (--spec dflash2) or a DSpine drafter (--spec dspine)");
    }
    const bool dmtp = speculative.backend == SpeculativeBackend::DMtp;
    if (dmtp && (speculative.draft_model.empty() || speculative.draft_tokens < 2 ||
                 speculative.draft_tokens > 7 || speculative.draft_min_p.value_or(0) != 0 ||
                 speculative.proposal_head == ProposalHead::Optimized ||
                 speculative.mtp_policy != MtpDraftPolicy::Fixed ||
                 speculative.ngram_draft_tokens != 0 || speculative.lookup_ngram != 0)) {
        throw std::invalid_argument("--spec dmtp requires --draft-model, 2 to 7 fixed drafts "
                                    "and the full head without copy drafting");
    }
    if (dmtp && options.max_context > models::qwen4_exp::DmtpModel::max_positions) {
        throw std::invalid_argument("DMTP supports --max-context up to 262144");
    }
    const bool mtp     = dmtp || speculative.backend == SpeculativeBackend::Mtp;
    const bool dflash2 = speculative.backend == SpeculativeBackend::DFlash2;
    const bool dspine  = speculative.backend == SpeculativeBackend::DSpine;
    const bool drafts  = mtp || dflash2 || dspine;
    const float floor  = speculative.draft_min_p.value_or(0.0F);
    if (!std::isfinite(floor) || floor < 0 || floor > 1 || (!drafts && floor != 0)) {
        throw std::invalid_argument(
            "--draft-min-p requires --spec mtp, dflash2 or dspine and a finite value in [0,1]");
    }
    if (drafts && (speculative.draft_tokens == 0 || speculative.draft_tokens > 15)) {
        throw std::invalid_argument("--spec mtp, dflash2 and dspine require --draft-tokens in "
                                    "[1,15]");
    }
    // MTP verifies at most Executor::speculative_rows sequences at once and steps the rest
    // plainly; a block drafter keeps a slot of its own for every sequence.
    if ((dflash2 || dspine || dmtp) && options.max_concurrency > kMaximumSpeculativeRows) {
        throw std::invalid_argument(family + "'s DMTP, DFlash2 and DSpine drafters run at most " +
                                    std::to_string(kMaximumSpeculativeRows) +
                                    " requests at once; --spec mtp drafts past that");
    }
    // The drafter predicts a block of eight positions, the last token and seven masks: incoai's
    // drafter was trained on such blocks (its config's block_size), and a wider round verifies
    // more than eight columns on a slower route.
    if (dflash2 && speculative.draft_tokens > 7) {
        throw std::invalid_argument("--spec dflash2 drafts 1 to 7 tokens a round: the drafter "
                                    "predicts blocks of 8 positions");
    }
    if (!drafts && speculative.ngram_draft_tokens != 0) {
        throw std::invalid_argument("n-gram copy proposals are not available for " + family);
    }
    if (speculative.mtp_attention_window.value_or(0) != 0 || speculative.ngram_archive_bytes != 0) {
        throw std::invalid_argument(family + "'s MTP drafting has no --mtp-attention-window or "
                                    "n-gram archive");
    }
    // The drafts project through the artifact's proposal head, with the rows of the texts' own
    // rare tokens beside it (draft_mentions.h), when it stores one, unless --full-draft-head asks
    // for the whole head. The DFlash2 drafter's do where its attachment gave it a Use of that head
    // (scripts/pods/attach_dflash2.py) and, under tensor parallelism, which has no such rows, only
    // with --lm-head-draft: without them the head costs more acceptance than it saves time.
    const auto& directory      = reader.directory();
    const bool head_drafts     = mtp || dflash2;
    const bool stored_proposal = directory.component("text").proposal.has_value() &&
                                 (!dflash2 || directory.uses.contains(
                                                  {"proposal/head", "dflash2/final_hidden"}));
    if (speculative.proposal_head == ProposalHead::Optimized &&
        (!head_drafts || !stored_proposal)) {
        throw std::invalid_argument(
            !head_drafts ? family + " drafts through a proposal head with its MTP block or DFlash2 "
                                    "drafter only (--spec mtp|dflash2)"
            : dflash2 && directory.component("text").proposal
                ? "--lm-head-draft: the artifact's DFlash2 drafter has no Use of its proposal head "
                  "(attach the drafter again with scripts/pods/attach_dflash2.py)"
                : "--lm-head-draft: the artifact stores no proposal head (convert it with "
                  "--proposal)");
    }
    const bool proposal = !dmtp && stored_proposal &&
                          (speculative.proposal_head == ProposalHead::Optimized ||
                           (speculative.proposal_head == ProposalHead::Auto &&
                            (mtp || (dflash2 && !options.tensor_parallel))));
    if (speculative.lookup_ngram != 0 && !drafts) {
        throw std::invalid_argument("--lookup-ngram requires --spec mtp, dflash2 or dspine");
    }
    // A lookup's rounds verify as many drafts as it proposes, up to a width of its own; the
    // drafter's rounds keep --draft-tokens.
    const std::uint32_t lookup_drafts = runtime::lookup_round_width(
        speculative, models::qwen4_exp::kMaxLookupDrafts,
        SpeculativeOptions::kAutomaticLookupDraftTokens, family);
    if (speculative.mtp_policy == MtpDraftPolicy::Adaptive && !drafts) {
        throw std::invalid_argument("--adaptive-mtp requires --spec mtp, dflash2 or dspine");
    }
    if (options.context_cache.disk_kv_directstorage) {
        throw std::invalid_argument(family +
                                    "'s context cache reads its disk tier without DirectStorage");
    }
    const NgramTableOptions& table = options.ngram_table;
    const NgramTableOptions defaults;
    if (table.disabled &&
        (!table.path.empty() || table.residency != defaults.residency || table.io != defaults.io ||
         table.ram_budget_bytes || !table.hot_profile.empty() || table.lock ||
         table.io_depth != defaults.io_depth || table.dedupe != defaults.dedupe)) {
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
    const bool has_ple = !text.ple_layers.empty();
    if (!has_ple &&
        (!table.path.empty() || table.residency != defaults.residency || table.io != defaults.io ||
         table.ram_budget_bytes || !table.hot_profile.empty() || table.lock ||
         table.io_depth != defaults.io_depth)) {
        throw std::invalid_argument(
            "n-gram table options do not apply to a model or slice without PLE layers");
    }
    // The n-gram table, and the hot-row profile of a ram-hot table, are located before anything
    // else starts, so a model without them fails at once.
    std::optional<models::qwen4_exp::NgramTableSource> ngram;
    models::qwen4_exp::NgramReadOptions ngram_read{
        .residency    = table.residency,
        .io           = table.io,
        .budget_bytes = table.ram_budget_bytes.value_or(
            table.residency == NgramResidency::RamHot ? std::uint64_t{4} << 30U : 0),
        .lock      = table.lock,
        .depth     = table.io_depth,
        .dedupe    = table.dedupe,
        .zero_rows = options.memory_plan};
    if (!table.disabled && has_ple) {
        ngram = models::qwen4_exp::ngram_table_source(
            reader, options.artifact_path, text, table.path,
            table.residency == NgramResidency::RamHot && table.hot_profile.empty());
        if (ngram->table_digest != ngram->model_digest ||
            ngram->table_format != ngram->model_format) {
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Warning,
                "%s: n-gram table %s, sha256 %.16s..., in place of the %s table the model "
                "names, sha256 %.16s...; its hash constants and geometry match the model's, its "
                "values are not checked",
                family.c_str(), ngram->table_format.c_str(), ngram->table_digest.c_str(),
                ngram->model_format.c_str(), ngram->model_digest.c_str());
        }
        if (table.residency == NgramResidency::RamHot) {
            if (!table.hot_profile.empty()) {
                auto profile = models::qwen4_exp::read_ngram_profile(table.hot_profile);
                models::qwen4_exp::check_ngram_profile(
                    profile, models::qwen4_exp::derive_ngram_hash_constants(text.ngram),
                    table.hot_profile);
                ngram_read.hot_rows = std::move(profile.rows);
            } else if (ngram->hot_profile) {
                ngram_read.hot_rows = std::move(ngram->hot_profile->rows);
                ngram->hot_profile.reset();
            } else {
                throw std::invalid_argument("--ngram-residency ram-hot needs a profile in the "
                    "table artifact or --ngram-hot-profile PATH (ninfer-ngram-profile makes one)");
            }
        }
    }
    inspect.complete();
    install_device_route_profile_for(options, device);
    models::qwen4_exp::LoadOptions load;
    load.artifact     = options.artifact_path;
    load.experts_per_token = options.hybrid_experts.experts_per_token;
    load.ranks        = device.size();
    load.stage_layers = options.stage_layers;
    load.experts      = options.expert_residency;
    // A3B with part of its banks in files and an explicit all-GPU split may take the shared slots
    // (below). Keep per-layer staging for CPU products, explicit profiles and buffer policies. A
    // small explicit cap may not hold a stream call.
    const auto& experts = options.hybrid_experts;
    const bool stream_candidate =
        load.experts == ExpertResidency::Host && text.hidden_size == 2048 &&
        text.num_experts == 256 && device.size() == 1 && options.max_concurrency == 1 &&
        experts.dma_share == 1.0F && !options.expert_cache_bytes && !experts.mapped_misses &&
        !experts.prefill_buffers && !experts.tail_skip_rank && !experts.route_bias &&
        experts.routing_profile.empty() && experts.record_profile.empty() &&
        options.cuda_graph_mode != CudaGraphMode::On;
    load.expert_host_bytes = options.hybrid_experts.host_bytes;
    load.expert_locked_bytes = options.hybrid_experts.locked_bytes;
    load.expert_pinning    = {options.hybrid_experts.routing_profile, options.expert_cache_bytes};
    load.host_embedding    = options.embedding_residency == EmbeddingResidency::Host;
    load.vision            = options.enable_vision;
    load.vision_overlay    = options.enable_vision &&
                             options.vision_residency == VisionResidency::Overlay;
    load.mtp          = mtp;
    load.proposal     = proposal;
    // A proposal head that is the head's own rows is read from the head: its copy stays in the file.
    load.proposal_head_rows =
        proposal && models::proposal_reads_head(reader,
                                                dflash2 ? "dflash2/final_hidden" : "mtp/final_hidden",
                                                models::ProposalRowCheck::Every);
    load.dflash2      = dflash2;
    load.loop_depth   = options.loop_depth;
    load.ada_fp8      = options.ada_fp8;
    if (dmtp) { load.dmtp = speculative.draft_model; }
    if (dspine) { load.dspine = speculative.draft_model; }
    // Tensor parallelism: every layer's mixer heads, routed experts and shared expert (dense Qwen4:
    // MLP rows) divided over the devices, and the head's rows; the MTP block, the DFlash2 drafter
    // and Vision on the first.
    // Without --tensor-split each device takes a share of its speed that fits beside what it holds.
    if (options.tensor_parallel) {
        load.tensor_split = options.tensor_split;
        if (load.tensor_split.empty()) {
            load.tensor_split = models::qwen4_exp::default_tensor_split(
                reader, load, rank_free_bytes(device), rank_copy_bandwidth(device));
        }
    }
    // A tower that crowds the context off the device costs every prompt and round more than an
    // item's blocks take to arrive from host memory (docs/serving.md#vision-residency).
    if (options.enable_vision && options.vision_residency == VisionResidency::Auto) {
        std::uint64_t free = 0;
        {
            RankBinding bind(device, 0);
            free = device.free_bytes();
        }
        const std::uint64_t needed = models::qwen4_exp::weight_bytes(reader, load) +
                                     context_bytes(text, options, mtp) +
                                     kVisionRoom * text.hidden_size / 2048;
        load.vision_overlay = needed > free;
        options.vision_residency =
            load.vision_overlay ? VisionResidency::Overlay : VisionResidency::Resident;
    }
    // The shared slots copy each call's misses through the stream pool and replay the decode
    // graphs as disk experts do. They read prompts more slowly than per-layer staging at every
    // cache size; after answers of a few hundred tokens staging finishes first where the automatic
    // cache holds half of the routed experts or more (docs/flash-experts.md). The cache's room is
    // what the device has left beside the other weights, the requests' context and the step's
    // buffers.
    if (stream_candidate) {
        std::uint64_t free = 0;
        {
            RankBinding bind(device, 0);
            free = device.free_bytes();
        }
        const std::uint64_t routed = models::qwen4_exp::routed_expert_bytes(reader, load);
        const std::uint64_t fixed  = models::qwen4_exp::weight_bytes(reader, load) - routed +
                                    context_bytes(text, options, mtp) + kVisionRoom;
        load.stream_partial = 2 * (free > fixed ? free - fixed : 0) < routed;
    }
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    auto model = models::qwen4_exp::load_model(reader, load, device, &options.startup_observer,
                                               &options.diagnostic_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [&] {
        RankBinding bind(device, 0);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const std::size_t free_after_weights = free_bytes();

    auto steering        = std::make_shared<models::qwen3_5::Steering>();
    const auto& geometry = model->config();
    if (!options.lora_adapters.empty() && (geometry.dense() || geometry.num_experts != 256)) {
        throw std::invalid_argument("Qwen4 direction adapters require Qwen4-35B-A3B");
    }
    auto directions =
        models::load_directions(models::DirectionModel::Qwen4_35B, geometry.hidden_size,
                                geometry.num_hidden_layers, options.lora_adapters, *steering);
    StartupPhaseScope frontend_phase(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Qwen4ExpInstance>(Qwen4ExpInstance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(),
            {.chat_template_path = options.chat_template_path,
             .architecture =
                 text.dense() ? models::Architecture::Qwen4 : models::Architecture::Qwen4Exp,
             .vision_enabled           = options.enable_vision,
             .max_context              = options.max_context,
             .media_cache_bytes        = options.media_cache_bytes,
             .media_live_bytes         = options.media_live_bytes,
             .media_preprocess_threads = options.media_preprocess_threads,
             .vision_max_merged_tokens = options.vision_max_merged_tokens,
             .vision_adaptive_video    = options.vision_adaptive_video,
             .thinking_budget_message  = options.thinking_budget_message,
             .steering                 = directions ? steering : nullptr,
             .loop_cd = text.loop && text.loop->looping() && text.loop->cd_omega != 0}),
        .executor = nullptr,
        .capacity = options.max_context});
    frontend_phase.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    models::qwen4_exp::ExecutorOptions executor;
    if (directions) {
        executor.directions    = std::move(directions);
        instance->default_lora = models::qwen3_5::resolve_lora_scales(*steering, std::nullopt);
        instance->default_lora_key =
            models::qwen3_5::lora_identity(*steering, instance->default_lora);
    }
    executor.max_context     = options.max_context;
    executor.sequences       = options.max_concurrency;
    executor.draft_tokens    = drafts ? speculative.draft_tokens : 0;
    executor.lookup_tokens   = lookup_drafts;
    executor.widen_lookup    = lookup_drafts != 0 && speculative.lookup_draft_tokens == 0;
    executor.dflash2         = dflash2;
    executor.dspine          = dspine;
    executor.draft_min_p     = speculative.draft_min_p.value_or(0.0F);
    // The rotation past the native window, as every family resolves it (rope_scaling.h): YaRN
    // reaches every rotation this model makes (sparse attention, its indexer, the MTP block);
    // linear position interpolation is refused.
    const runtime::RopeScalingPlan rope = runtime::resolve_rope_scaling(
        options, text.max_position_embeddings, runtime::kQwen4ExpRopeScaling, text.yarn_factor);
    executor.rope_yarn       = rope.yarn;
    executor.gdn_state_fp16  = options.gdn_state_fp16;
    // A chunk also holds a verification of every speculative row at once.
    const auto chunk_of = [&](std::uint32_t requested) {
        return std::max(std::clamp<std::uint32_t>(requested, 64, 4096),
                        (std::max(executor.draft_tokens, executor.lookup_tokens) + 1) *
                            std::min(executor.sequences, kMaximumSpeculativeRows));
    };
    executor.prefill_chunk = chunk_of(options.prefill_chunk ? options.prefill_chunk : 1024);
    instance->ngram_table_digest = ngram ? ngram->table_digest : std::string();
    executor.ngram           = std::move(ngram);
    executor.ngram_read      = std::move(ngram_read);
    executor.iq1m_matrix     = options.iq1m_expert_matrix;
    executor.nvfp4_a4            = !options.nvfp4_w4a16 && !options.nvfp4_w4a8_int;
    executor.nvfp4_tc            = !options.nvfp4_w4a8_int;
    executor.expert_cache_bytes =
        options.expert_cache_bytes.value_or(models::qwen4_exp::ExecutorOptions::kAutoExpertCache);
    // Flash-Next and Edge0 keep their graphs with host or disk experts on every driver: Edge0's
    // host experts served with them on Windows (#357).
    executor.cuda_graphs = options.cuda_graph_mode != CudaGraphMode::Off;
    executor.sampled_drafts = !dmtp && options.gumbel_sampling;
    // The controller of --adaptive-mtp picks each round's steps once the host has the run.
    executor.follow_drafts            = speculative.mtp_policy != MtpDraftPolicy::Adaptive;
    executor.hybrid_experts = options.hybrid_experts;
    if (options.hybrid_experts.token_alpha) {
        executor.normalization_top = static_cast<std::int32_t>(text.num_experts_per_tok);
    }
    executor.vision_max_merged_tokens = options.vision_max_merged_tokens;
    executor.kv_cache                 = options.kv_cache;
    executor.image_blocks             = options.context_cache.enabled &&
                                         options.context_cache.host_cache_sharing.value();
    // Host and disk experts trade device KV for expert slots by default; device experts stream it
    // only where every position's KV would crowd the device (on an RTX 3090, A3B's 262,144
    // positions with the MTP block, which keeping them resident does not fit).
    executor.kv_resident = models::qwen4_exp::resident_positions(
        options.kv_resident_positions, options.tensor_parallel, options.expert_residency,
        options.kv_cache);
    executor.qsa_indexer_dtype = options.qsa_indexer_dtype;
    executor.kv_resident_when_short =
        !options.tensor_parallel && !kv_storage_sealed(options.kv_cache) &&
        !options.kv_resident_positions && !options.kv_page_budget_mib &&
        options.expert_residency == ExpertResidency::Device;
    executor.fit_prefill_chunk = options.prefill_chunk == 0;
    executor.tensor_parallel_transport       = options.tensor_parallel_transport;
    executor.tensor_parallel_prompt_partials = options.tensor_parallel_prompt_partials;
    // Where the sequences' state does not fit the device or the pinned host memory beside the
    // rest, the Engine gives up what costs a request least first:
    // - Their snapshots go to pinned host memory (below).
    // - On one device, one streamed-KV pool a layer that the sequences share replaces one each
    //   (ExecutorOptions::kv_resident_shared): a pool of the same slots serves several busy
    //   sequences with fewer blocks each.
    // - The sequences share one store of the context of fewer of them (ExecutorOptions::
    //   context_capacity), one sequence's max_context fewer at a time, down to one: a request
    //   then holds the pages of its prompt, output and drafts while it runs, and waits in the
    //   queue while they are not free.
    // The last two build the executor again. Over several devices each one keeps its KV heads' or
    // its layers' share of every page. Where it all fits, nothing changes.
    // The context is not shared with an automatic concurrency, which already picks the sequences
    // that fit. Where a device is short, drafts the Engine chose itself (no --spec) give way first:
    // Engine::Impl::construct loads again without them. It does not where pinned memory is short.
    const bool may_share = executor.sequences > 1 && device.size() == 1 &&
                           (executor.kv_resident != 0 || executor.kv_resident_when_short);
    const auto share_pool = [&](const char* why) {
        if (!may_share || executor.kv_resident_shared) { return false; }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "%s: the sequences' own streamed-KV pools do not fit the device (%s); "
                           "loading again with one pool a layer that they share",
                           family.c_str(), why);
        instance->executor.reset();
        device.synchronize();
        executor.kv_resident_shared = true;
        return true;
    };
    const bool chosen_drafts =
        options.speculative.automatic && options.speculative.backend != SpeculativeBackend::None;
    const bool may_pool = executor.sequences > 1 && !options.max_concurrency_auto &&
                          !options.kv_page_budget_mib;
    const std::uint32_t context_positions =
        (executor.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize * kPagedKVPageSize;
    std::uint32_t pooled = executor.sequences;
    std::string pooled_why;
    const auto pool_fewer = [&](const char* why) {
        if (!may_pool || pooled <= 1) { return false; }
        if (pooled_why.empty()) { pooled_why = why; }
        instance->executor.reset();
        device.synchronize();
        --pooled;
        executor.context_capacity = pooled * context_positions;
        return true;
    };
    const auto build_executor = [&] {
        for (;;) {
            try {
                instance->executor =
                    std::make_unique<models::qwen4_exp::Executor>(*model, device, executor);
                return;
            } catch (const DeviceMemoryExhausted& error) {
                if (!share_pool(error.what()) && (chosen_drafts || !pool_fewer(error.what()))) {
                    throw;
                }
            } catch (const HostMemoryExhausted& error) {
                if (!pool_fewer(error.what())) { throw; }
            }
        }
    };
    // --kv-page-budget: the shared context store holds the pages that many bytes keep (on the
    // devices together, or a streamed layer's pinned host copies). A store of one sequence's
    // max_context measures a page; where the budget keeps every sequence's own context, there is no
    // store.
    const std::uint64_t page_budget = std::uint64_t(options.kv_page_budget_mib) << 20;
    if (page_budget != 0) {
        if (executor.sequences < 2) {
            throw std::invalid_argument("--kv-page-budget: " + family +
                                        " shares its context store among two or more sequences");
        }
        executor.context_capacity = context_positions;
    }
    build_executor();
    if (page_budget != 0) {
        const auto memory = instance->executor->memory();
        const std::uint64_t stored = memory.streamed_kv ? memory.host_kv_bytes : memory.kv_bytes;
        const std::uint64_t page   = stored / std::max<std::uint32_t>(memory.context_pages, 1);
        const std::uint64_t one    = context_positions / kPagedKVPageSize;
        const std::uint64_t held   = page != 0 ? page_budget / page : 0;
        if (held < one) {
            throw std::invalid_argument(
                "--kv-page-budget: one " + family + " sequence of --max-context positions needs " +
                std::to_string(((one * page) + (1ULL << 20) - 1) >> 20) +
                " MiB of the context store; the budget holds " +
                std::to_string(held * kPagedKVPageSize) + " positions");
        }
        const std::uint32_t capacity =
            held >= one * executor.sequences ? 0 : std::uint32_t(held * kPagedKVPageSize);
        if (capacity != executor.context_capacity) {
            instance->executor.reset();
            device.synchronize();
            executor.context_capacity = capacity;
            build_executor();
        }
    }
    // Tensor parallelism takes chunks of kTensorPrefillChunk when every device keeps room for them:
    // a chunk's buffers grow at most in proportion to it, so by at most the narrower chunk's
    // workspace, beside the margin requests still allocate.
    if (options.tensor_parallel && options.prefill_chunk == 0 &&
        executor.prefill_chunk < chunk_of(kTensorPrefillChunk)) {
        const models::qwen4_exp::ExecutorMemory memory = instance->executor->memory();
        const std::vector<std::uint64_t> free          = rank_free_bytes(device);
        bool room                                      = true;
        for (std::size_t r = 0; r < free.size(); ++r) {
            room = room && free[r] >= memory.ranks.at(r).workspace_bytes + kGrowthMargin;
        }
        if (room) {
            instance->executor.reset();
            executor.prefill_chunk = chunk_of(kTensorPrefillChunk);
            instance->executor =
                std::make_unique<models::qwen4_exp::Executor>(*model, device, executor);
        }
    }
    if (executor.sequences == 1 && options.prefill_chunk == 0 && !options.tensor_parallel &&
        !options.context_cache.stable_prefill &&
        options.expert_residency == ExpertResidency::Device &&
        instance->executor->options().prefill_chunk == executor.prefill_chunk &&
        !instance->executor->memory().streamed_kv) {
        const std::uint32_t narrow = executor.prefill_chunk;
        const std::uint64_t kept =
            options.context_cache.enabled || options.structured_output ? 2 : 1;
        const std::vector<std::uint64_t> free     = rank_free_bytes(device);
        const std::vector<std::uint64_t> snapshot = instance->executor->snapshot_bytes();
        for (const std::uint32_t wide : kWidePrefillChunks) {
            if (wide <= narrow) { break; }
            const std::vector<std::uint64_t> growth = instance->executor->chunk_growth_bytes(wide);
            bool room                               = true;
            for (std::size_t r = 0; r < free.size(); ++r) {
                room = room && free[r] >= growth.at(r) + kept * snapshot.at(r) + kWideChunkMargin;
            }
            if (!room) { continue; }
            instance->executor.reset();
            device.synchronize();
            executor.prefill_chunk = wide;
            build_executor();
            if (!instance->executor->memory().streamed_kv) { break; }
            instance->executor.reset();
            device.synchronize();
            executor.prefill_chunk = narrow;
            build_executor();
            break;
        }
    }
    device.synchronize();
    program.complete();
    if (const std::string routes = instance->executor->tensor_parallel_routes(); !routes.empty()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "%s",
                           routes.c_str());
    }
    // Every sequence's snapshot, which the context cache takes at a prompt's anchor and a branched
    // read at its shared prefix, and its hold, which a stop string (context cache) or a banned word
    // (structured output) keeps.
    const bool holds = options.context_cache.enabled || options.structured_output;
    const std::uint64_t kept = holds ? 2 : 1;
    std::uint64_t snapshot_bytes      = 0;
    std::uint64_t host_snapshot_bytes = 0;
    {
        // The first request would otherwise load every kernel it reaches, and requests would take
        // device memory for them and for the CUDA Graphs the warm-up captures.
        StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
        instance->executor->warm_up();
        // The snapshots are sized now, beside the sequences' other state. Where a device lacks
        // the room for them, they take pinned host memory instead: a snapshot or restore then
        // crosses the bus (a few milliseconds) and decode is unchanged. On an RTX 3090, A3B's
        // UD-IQ4_XS at four sequences of 262,144 positions with Vision in overlay needed 493 MiB
        // for them beside 56 MiB free. Where the host lacks the memory too, the sequences share
        // streamed pools or context (share_pool, pool_fewer), and a concurrency whose snapshots
        // still do not fit stops here by name. On an RTX 5090, A3B's UD-IQ4_XS at 64 sequences of
        // 2,048 positions had run out of memory in them (124 MiB a sequence) without saying why.
        std::uint64_t all_ranks = 0;
        for (;;) {
            const std::vector<std::uint64_t> snapshot = instance->executor->snapshot_bytes();
            const std::vector<std::uint64_t> room     = rank_free_bytes(device);
            std::optional<std::size_t> short_rank;
            all_ranks = 0;
            for (std::size_t r = 0; r < snapshot.size(); ++r) {
                const std::uint64_t need = kept * executor.sequences * snapshot[r];
                all_ranks += need;
                if (!short_rank && need > room.at(r)) { short_rank = r; }
            }
            if (!short_rank) { break; }
            const std::size_t r      = *short_rank;
            const std::uint64_t need = kept * executor.sequences * snapshot[r];
            char what[512];
            std::snprintf(what, sizeof(what),
                          "%s: %u sequences' snapshots take %llu MiB of device %zu, which has "
                          "%llu MiB free beside their state",
                          family.c_str(), executor.sequences,
                          static_cast<unsigned long long>(need >> 20U), r,
                          static_cast<unsigned long long>(room.at(r) >> 20U));
            std::optional<std::uint64_t> host = available_host_memory_bytes();
            if (const auto pinnable = pinnable_host_memory_bytes(device)) {
                host = host ? std::min(*host, *pinnable) : *pinnable;
            }
            if (!host || *host >= all_ranks + kGrowthMargin) {
                instance->executor->keep_snapshots_in_host();
                publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                   "%s; they stay in pinned host memory (%llu MiB)", what,
                                   static_cast<unsigned long long>(all_ranks >> 20U));
                break;
            }
            if ((instance->executor->memory().streamed_kv && share_pool(what)) ||
                (!chosen_drafts && pool_fewer(what))) {
                build_executor();
                instance->executor->warm_up();
                continue;
            }
            // Fewer sequences also give back their own state.
            const std::uint64_t own  = instance->executor->sequence_bytes().at(r);
            const std::uint64_t each = own + kept * snapshot[r];
            const std::uint64_t fit  = (room.at(r) + executor.sequences * own) / each;
            const std::size_t length = std::strlen(what);
            std::snprintf(what + length, sizeof(what) - length,
                          ", and the host lacks %llu MiB of pinned memory for them; about %llu "
                          "sequences fit: lower --max-concurrency or --max-context",
                          static_cast<unsigned long long>(all_ranks >> 20U),
                          static_cast<unsigned long long>(fit));
            throw std::runtime_error(what);
        }
        (instance->executor->options().host_snapshots ? host_snapshot_bytes : snapshot_bytes) =
            all_ranks;
        if (pooled < executor.sequences) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "%s: %u sequences of %u positions do not fit (%s); they share the "
                               "sparse-attention KV of %u positions, and a request waits for the "
                               "pages of its prompt and output",
                               family.c_str(), executor.sequences, executor.max_context,
                               pooled_why.c_str(), executor.context_capacity);
        }
        instance->snapshots.resize(executor.sequences);
        for (auto& snapshot : instance->snapshots) { instance->executor->size_snapshot(snapshot); }
        if (holds) {
            instance->holds.resize(executor.sequences);
            for (auto& hold : instance->holds) { instance->executor->size_snapshot(hold); }
        }
        instance->executor->grow_expert_cache(kGrowthMargin);
        instance->executor->add_history_span(kHistorySpanMargin);
        warm.complete();
    }
    instance->free_after_weights = free_after_weights;
    instance->free_after_startup = free_bytes();
    std::string table_place      = has_ple ? "off" : "not used (no PLE layers)";
    if (!table.disabled && has_ple) {
        const std::string file = table.path.empty() ? "the artifact" : "its table artifact";
        const std::string io   = table.io == NgramIo::Direct   ? " (direct I/O)"
                                 : table.io == NgramIo::Mapped ? " (mapped)"
                                                               : "";
        const std::string resident =
            std::to_string(instance->executor->ngram_resident_bytes() >> 20U) + " MiB" +
            (table.lock ? ", locked" : "");
        table_place = table.residency == NgramResidency::Ram ? "in RAM (" + resident + ")"
                      : table.residency == NgramResidency::RamHot
                          ? "hot rows in RAM (" + resident + "), the rest read from " + file + io
                          : "read from " + file + io + ", row cache capacity " + resident;
    }
    // Host experts the pinned block could not all hold: the others are read from the files.
    std::string expert_place = options.expert_residency == ExpertResidency::Host ? "host memory"
                             : options.expert_residency == ExpertResidency::Disk
                                 ? "the artifact's files"
                                 : "device memory";
    if (const auto& stored = model->storage_stats(); stored.files_bytes > 0) {
        expert_place = "pinned host memory (" + std::to_string(stored.pinned_or_files_bytes >> 20) +
                       " MiB) and the artifact's files (" +
                       std::to_string(stored.files_bytes >> 20) + " MiB)" +
                       pinned_block_end_note(stored);
        expert_place += model->options().experts == ExpertResidency::Disk ? ", shared stream slots"
                                                                          : ", per-layer cache";
    }
    const std::string mlp_place = text.dense() ? "dense MLP" : "experts in " + expert_place;
    // A prompt span (layer-major chunks): its tokens and planes, in the workspace.
    std::string spans;
    if (const models::qwen4_exp::ExecutorMemory& m = instance->executor->memory();
        m.span_tokens > 0) {
        char groups[48] = "";
        if (m.span_group_tokens >= m.span_tokens) {
            std::snprintf(groups, sizeof(groups), ", expert groups");
        } else if (m.span_group_tokens > 0) {
            std::snprintf(groups, sizeof(groups), ", expert groups of %u", m.span_group_tokens);
        }
        char line[128];
        std::snprintf(line, sizeof(line), " in spans of %u (%.0f MiB%s)", m.span_tokens,
                      double(m.span_bytes) / 1048576.0, groups);
        spans = line;
    }
    char snapshot_place[96];
    if (host_snapshot_bytes != 0) {
        std::snprintf(snapshot_place, sizeof(snapshot_place), "%.0f MiB in pinned host memory",
                      double(host_snapshot_bytes) / 1048576.0);
    } else {
        std::snprintf(snapshot_place, sizeof(snapshot_place), "%.0f MiB",
                      double(snapshot_bytes) / 1048576.0);
    }
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "%s: %zu stage(s), prompt chunks of %u tokens, peer-prefill span cap %u "
        "chunk(s)%s, %s, n-gram table %s, state %.0f MiB, snapshots %s, "
        "workspace %.0f MiB, expert cache %.0f MiB, CUDA Graphs %.0f MiB",
        family.c_str(), model->stages().stages(), instance->executor->options().prefill_chunk,
        options.peer_prefill_span_chunks, spans.c_str(), mlp_place.c_str(), table_place.c_str(),
        double(instance->executor->memory().state_bytes) / 1048576.0, snapshot_place,
        double(instance->executor->memory().workspace_bytes) / 1048576.0,
        double(instance->executor->memory().expert_cache_bytes) / 1048576.0,
        double(instance->executor->graph_bytes()) / 1048576.0);
    if (const std::uint64_t growing = instance->executor->memory().growing_bytes; growing != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: released %.0f MiB of unused context memory until requests grow",
                           family.c_str(), double(growing) / 1048576.0);
    }
    const auto& ranks = instance->executor->memory().ranks;
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        const auto& rank = ranks[r];
        if (!rank.cache_planned) { continue; }
        const auto limit = options.expert_cache_bytes
                               ? std::to_string(*options.expert_cache_bytes >> 20) + " MiB total"
                               : "auto";
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: rank %zu expert cache %.1f MiB (limit %s, elastic %.1f MiB, "
                           "workspace loans %.1f MiB), %.1f MiB free (%s), target %.0f MiB",
                           family.c_str(), r, double(rank.expert_cache_bytes) / 1048576.0,
                           limit.c_str(), double(rank.elastic_bytes) / 1048576.0,
                           double(rank.lent_bytes) / 1048576.0, double(rank.free_bytes) / 1048576.0,
                           rank.local_budget ? "CUDA and WDDM" : "CUDA",
                           double(kGrowthMargin) / 1048576.0);
    }
    if (model->vision_overlay()) {
        publish_diagnostic(
            options.diagnostic_observer, DiagnosticLevel::Info,
            "%s: Vision tower in pinned host memory, streamed through a %.0f MiB window of the "
            "first device's workspace (items up to %u merged tokens)",
            family.c_str(), double(instance->executor->memory().vision_window_bytes) / 1048576.0,
            static_cast<unsigned>(options.vision_max_merged_tokens));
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
                           "%s: loop adapter, core layers %u-%u in %u pass(es), "
                           "%zu layer visits a token%s",
                           family.c_str(), loop->core_begin, loop->core_end - 1, loop->passes,
                           loop->visits.size(), contrast.c_str());
    }
    if (model->tensor_parallel()) {
        std::string keys, kv, experts, shared, rows, head;
        const auto range = [](std::string& out, std::size_t rank, std::uint64_t begin,
                              std::uint64_t end) {
            out += (rank == 0 ? "" : ", ") +
                   (begin == end ? std::string("none")
                                 : std::to_string(begin) + "-" + std::to_string(end - 1));
        };
        const auto& head_rows = model->weights().head_rows;
        for (std::size_t rank = 0; rank < device.size(); ++rank) {
            const auto share = model->share(rank);
            range(keys, rank, share.key_head_begin, share.key_head_end);
            range(kv, rank, share.kv_head_begin, share.kv_head_end);
            range(experts, rank, share.expert_begin, share.expert_end);
            range(shared, rank, share.shared_begin, share.shared_end);
            range(rows, rank, share.ffn_begin, share.ffn_end);
            range(head, rank, head_rows.at(rank), head_rows.at(rank + 1));
        }
        if (text.dense()) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "dense Qwen4: tensor parallelism, by device Gated DeltaNet key "
                               "heads %s, sparse-attention KV heads %s, MLP rows %s, head rows %s",
                               keys.c_str(), kv.c_str(), rows.c_str(), head.c_str());
        } else {
            publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Info,
                "%s: tensor parallelism, by device Gated DeltaNet key "
                "heads %s, sparse-attention KV heads %s, %s %s, shared-expert "
                "middle %s, head rows %s",
                family.c_str(), keys.c_str(), kv.c_str(),
                model->config().latent_moe
                    ? "latent groups cut in each layer nearest the routed experts' shares"
                    : "routed experts",
                experts.c_str(), shared.c_str(), head.c_str());
        }
    }
    if (const auto memory = instance->executor->memory(); memory.streamed_kv) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: sparse-attention KV in pinned host memory (%.0f MiB), %.0f MiB "
                           "of its blocks on the device (%u positions a layer%s)",
                           family.c_str(), double(memory.host_kv_bytes) / 1048576.0,
                           double(memory.kv_bytes) / 1048576.0, memory.kv_pool_positions,
                           memory.kv_pool_shared ? ", shared by the sequences" : "");
    }
    if (const std::string cpu = instance->executor->expert_cpu_description(); !cpu.empty()) {
        const std::string share =
            !options.hybrid_experts.dma_share
                ? std::string("split by measured speeds")
                : std::to_string(1.0F - *options.hybrid_experts.dma_share) + " of them";
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: the CPU computes missing experts (%s; %s)", family.c_str(),
                           cpu.c_str(), share.c_str());
    }
    if (drafts) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: %s speculative decoding, %u drafts a round%s", family.c_str(),
                           dmtp ? "DMTP" : dflash2 ? "DFlash2" : (dspine ? "DSpine" : "MTP"),
                           speculative.draft_tokens,
                           proposal ? ", through the proposal head" : "");
        if (lookup_drafts != 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "%s: context lookup, %u-token match, up to %u drafts a round",
                               family.c_str(), speculative.lookup_ngram,
                               instance->executor->options().lookup_tokens);
        }
        if (speculative.ngram_draft_tokens != 0) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "%s drafts with its %s only; n-gram copy proposals "
                               "(--ngram-draft-tokens) are not available for it",
                               family.c_str(), dflash2 ? "DFlash2 drafter"
                                       : (dspine ? "DSpine drafter" : "MTP block"));
        }
    }
    if (executor.rope_yarn.active()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "%s: YaRN at factor %.4g past the native %u positions",
                           family.c_str(), double(executor.rope_yarn.factor),
                           executor.rope_yarn.native_context);
    }
    if (table.disabled && has_ple) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "%s runs WITHOUT its n-gram table (--no-ngram-table): a non-standard "
                           "experimental mode. The model was trained with the table and "
                           "degrades badly without it (Qwen3.8-Flash-Next's WikiText-2 "
                           "perplexity 2.66 -> 5.01 on GSQ-RCO Q2_0); use it only for "
                           "experiments",
                           family.c_str());
    }

    ConstructedQwen4Exp out;
    const auto& stats     = model->storage_stats();
    out.load.architecture = std::string(models::architecture_name(
        text.dense() ? models::Architecture::Qwen4 : models::Architecture::Qwen4Exp));
    out.load.model_name   = model->info().name;
    out.load.prefill_signature = "qwen4_exp";
    std::set<std::string> formats;
    for (const auto& weight : model->weight_data()) {
        for (const auto& part : weight.view.parts) {
            formats.emplace(artifact::format_name(part.parent->geometry.format));
        }
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    out.load.load_seconds             = seconds(start, Clock::now());
    out.load.upload_seconds           = stats.upload_seconds;
    out.load.artifact_bytes_read      = stats.read_bytes;
    out.load.host_to_device_bytes     = stats.h2d_bytes;
    out.load.peak_staging_bytes       = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes      = stats.pinned_bytes;
    out.load.device_object_count      = stats.device_object_count;
    out.load.host_object_count        = stats.host_object_count;
    out.load.rope                     = rope.summary;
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

struct Qwen4ExpCore::Request {
    std::array<float, kMaximumLoraAdapters> lora_scales{};
    ContextImageIdentity lora_key{};
    std::uint64_t id = 0;
    models::qwen3_5::PreparedPrompt prompt;
    std::vector<TokenId> prompt_tokens;
    models::qwen3_5::OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    double vision_seconds  = 0.0; // media preparation on the executor, including cache transfers
    double streamed_seconds = 0.0;
    // A streamed tower (--vision-residency overlay): the items it encoded and the bytes of its
    // blocks they uploaded.
    std::uint32_t streamed_items  = 0;
    std::uint64_t streamed_bytes  = 0;
    // Where the media the executor holds let the prompt prefill to; at it, the next round of
    // media is encoded (Executor::set_media).
    std::uint32_t media_ready = 0;
    // Geometry validation is cheap once; position arrays are needed only for a live round.
    std::optional<models::qwen3_5::VisionControlPlan> vision_control_plan;
    // Request-owned lookahead, never retained across requests.
    std::uint32_t vision_wave_begin = 0;
    std::size_t vision_wave_count = 0, vision_wave_stride = 0;
    std::shared_ptr<models::qwen3_5::PreparedMediaPayload> vision_wave;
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

    // Where the context cache snapshots the sequence: the prompt's turn closure (the end of the
    // last user turn, which the next turn's prompt repeats although it renders this turn's answer
    // differently), else the prompt's end; and whether the prompt may be reused at all.
    std::uint32_t anchor_at = 0;
    bool reusable           = true;
    // Its images and video units, by position: those past the prefix it resumes from are encoded
    // at its first prompt step.
    std::vector<MediaMark> media;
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
    // Prefixes other prompts are expected to share (a declared cache boundary, the end of the
    // leading system messages or tool declarations), ascending and below anchor_at: with the context
    // cache on, the state at each goes to the store for them, where a prompt step ends or, with
    // layer-major spans, as a step passes (prompt_step).
    std::vector<std::uint32_t> shared_at;
    // Last image publication considered before the first prompt step.
    std::uint64_t seen_publication = 0;
    // The checkpoint of the prompt's last messages among them (MessageCheckpoint), 0 for none.
    std::uint32_t checkpoint_at = 0;
    // Where the prompt departs from what a sequence or the store held when it was admitted (0:
    // nowhere past what it reuses), and the state kept there among shared_at (place_departure; 0:
    // none).
    std::uint32_t departs = 0, departure_at = 0;

    // The worker's progress with an admitted request.
    std::uint32_t slot      = 0;
    std::uint32_t reused    = 0; // prompt tokens its sequence already held
    PrefixReusePath reuse_path = PrefixReusePath::Root; // where they came from
    std::uint32_t prefilled = 0; // prompt tokens its sequence holds, the reused ones included
    std::uint32_t prefill_skips = 0; // prefill steps other prompts ran since its last one
    // With a grammar (structured output): the mask of the token it samples next, computed off the
    // worker. A decode step runs without waiting for it: when the mask is late, the row's logits
    // are kept (saved_logits) and the token is sampled once the mask is ready.
    bool constrained = false;
    std::shared_ptr<runtime::GrammarMaskJob> mask;
    runtime::GrammarMaskCost mask_cost; // whether its masks are cheap enough to speculate
    bool awaiting_sample          = false;
    // A stop string's match began at the first token the next step feeds: the step first keeps
    // the sequence's state (Slot::hold). In a speculative round the sequence keeps the verified
    // tokens before that one only (commit_tokens), whether the match ends the turn there or is
    // still open; the next step feeds the rest. And the turn ended at a stop string whose match
    // began in an earlier round: the sequence goes back to the kept state after the round commits.
    bool hold_wanted = false;
    bool stop_rewind = false;
    std::optional<std::uint32_t> commit_tokens;
    // A speculative round ended the request (its output policy, or a cancellation): it finishes
    // once the round has committed what its sequence keeps, so the session it reports is its
    // slot's.
    std::optional<FinishReason> finish_after_commit;
    // Banned words (bad_words) with rewinds: the tokens its sequence had read before the generated
    // token where a banned word's hold begins, and the purpose of the draw that took that token,
    // whose logits the slot's hold_logits keep. The hold takes the slot's hold snapshot before a
    // stop string's (words_wanted: the next step keeps it first, as hold_wanted does).
    // words_rewind: a rewind to that generated token which a speculative round completes once it
    // commits; redrawing: the deferred draw is the rewind's.
    std::optional<std::size_t> words_fed;
    std::int32_t words_purpose = 0;
    bool words_wanted          = false;
    std::optional<std::uint32_t> words_rewind;
    bool redrawing = false;
    std::int32_t awaiting_purpose = 0;
    // Its last accepted token, which the progress watchdog measures a decoding request from.
    Clock::time_point progress;
    runtime::LookupIndex lookup_index;
    models::qwen4_exp::CopyWindow copy_window;
    bool decoding           = false;
    bool penalties          = false;
    bool post_thinking      = false;
    std::uint32_t position  = 0; // tokens fed: the logical position of the next sampled token
    std::vector<TokenId> feed;   // what the next decode step feeds
    std::vector<TokenId> generated;
    std::optional<GenerationBudget> budget;
    Clock::time_point admitted, prefill_start, prefill_end, first_token, last_token;
    // The prompt tokens and the prompt time the stats hold so far (count_prefill).
    std::uint32_t prefill_counted = 0;
    Clock::time_point prefill_counted_at;
    // With observed progress, the prompt chunks under way: each one's mark on the head stream
    // (Executor::mark_prompt) and the prompt tokens in once it is done.
    std::deque<std::pair<std::uint64_t, std::uint32_t>> chunks_under_way;
    SpeculativeStats speculative; // MTP rounds, an Engine with drafts only
    runtime::MtpAdaptiveSignal mtp_signal; // how far its drafts survive, with --adaptive-mtp
    runtime::DraftYield draft_yield;       // in rounds of several block-drafted requests
};

struct Qwen4ExpCore::Impl {
    // One executor sequence, the request it serves and what the context cache keeps of it: the
    // tokens its live state holds, and a snapshot of its state at the end of the last prompt it
    // prefilled, which a later prompt that starts with that one resumes from; each with the media
    // units among those tokens.
    struct Slot {
        std::shared_ptr<Request> request;
        std::vector<TokenId> fed;
        std::vector<TokenId> anchor;
        // runtime::lookup_draft's copy source, as its distance from the end of `fed`.
        runtime::LookupCursor lookup_cursor;
        std::vector<MediaMark> media, anchor_media;
        models::qwen4_exp::SequenceSnapshot snapshot;
        // What `anchor` is: the prompt's turn closure, or its end where a next turn keeps it
        // (the rewrite checkpoint's response replay).
        PrefixReusePath anchor_path = PrefixReusePath::PrivateTurnClosure;
        // The sequence's state after its first hold_tokens tokens, where a stop string's match
        // began in the request it serves (0: none): the visible text of a turn the stop string
        // ends continues that state, not the live one, which has read the tokens the cut removed.
        models::qwen4_exp::SequenceSnapshot hold;
        std::uint32_t hold_tokens = 0;
        std::uint64_t last_used = 0;
        bool disposable         = false; // its last request's
        // When rest_idle first saw it without a request.
        std::optional<Clock::time_point> idle_since;
    };

    // One row of a sampling call: the request's parameters at its position.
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

    Qwen4ExpInstance& instance;
    DeviceContext& device;
    const std::uint32_t max_context;
    const std::size_t max_outstanding;
    const std::chrono::milliseconds pending_timeout;
    const std::uint32_t domain;
    const bool structured_output;
    const models::qwen3_5::VisionEmbeddings encoded_media;
    const bool reuse_prefixes;
    // Nonzero fixes the text prefill grid for this Engine, including requests that bypass reuse.
    const std::uint32_t stable_chunk;
    bool holds_ready = false; // every slot's hold snapshot has its buffers
    const std::uint32_t drafts; // MTP drafts a speculative round proposes; 0 without speculation
    const std::uint32_t lookup_ngram; // --lookup-ngram: tokens a context lookup matches; 0 is off
    const std::uint32_t lookup_drafts; // the most drafts a context lookup proposes a round
    const std::uint32_t verify_drafts; // the most drafts a round verifies: the wider of the two
    // Under the automatic drafting with a CPU share of host experts' misses, the widest
    // verification a round runs: the widest call whose misses the CPU shares. 0: no such limit.
    const std::uint32_t round_tokens;
    const std::uint32_t plain_width;
    // The most requests of a round (Executor::speculative_rows).
    const std::uint32_t draft_rows;
    // The columns of a pass that keep a decode step's bits in each (Executor::exact_columns).
    const std::uint32_t exact_columns;
    const bool limit_verification_columns;
    // The verification columns a round of two to four DFlash2 requests with device experts keeps
    // within otherwise (round_drafts): eight, the widest call of the GGUF decode kernels; 0 (MTP,
    // host or disk experts) for no limit.
    const std::uint32_t round_columns;
    const DiagnosticObserver diagnostics;
    // With --adaptive-mtp, the steps a round drafts and verifies: from one draft, since each draft
    // is a step of the MTP block of its own here, up to `drafts`.
    std::optional<runtime::MtpAdaptiveBatchController> mtp_controller;
    runtime::MtpPackedPlanner packed_planner;
    runtime::BatchWidthPlanner width_planner; // rounds of several block-drafted requests
    // Whether a step of that many requests, all able to draft, runs a round or a plain step.
    runtime::BatchSpeculationGate batch_gate;

    mutable std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::size_t outstanding = 0;
    bool stopping           = false;
    bool failed             = false;
    std::uint64_t next_id   = 1;

    mutable std::mutex stats_mutex;
    RuntimeStats stats;

    // Worker-owned.
    std::vector<Slot> slots; // by executor sequence
    std::uint64_t use_clock = 0;
    // The tokens each decoding request has fed on average since the last prefill step (a plain
    // round one, a speculative round its committed run), and the rounds of one token due before a
    // chunk's worth of prompt while others decode.
    double decode_run = 0;
    std::uint32_t decode_rounds_per_prefill = 1;
    const std::uint32_t peer_prefill_span_chunks; // options.peer_prefill_span_chunks; 0: off
    // The short request whose peer-prefill cap span_budget_tokens last logged, by id
    // (mutable: step sizing is const, and runs on this worker alone).
    mutable std::uint64_t peer_cap_last_logged = 0;

    // Head-device sampling planes, a row per slot; with structured output the grammars' token
    // bitmasks too. The host side is staged in pinned memory: configs, positions, sampled tokens.
    DeviceBuffer sample_config, sample_position, sample_out, token_counts, score_targets, score_out;
    DeviceBuffer token_mask;
    // A row's logits kept while its grammar mask is late (one per sequence), and those of the rows
    // sampled together afterwards, side by side.
    DeviceBuffer saved_logits, deferred_logits;
    // The logits that drew the token where a banned word's hold begins, one row per sequence.
    DeviceBuffer hold_logits;
    std::size_t vocab_rows = 0; // logits per row
    // The logprob gather of a sampling call whose rows ask for it: [kLogprobTopK, rows] ids and
    // values, [rows] log-sum-exps and the gather's enabling flag, with the host copy.
    DeviceBuffer logprob_ids, logprob_values, logprob_lse, logprob_flag;
    DeviceBuffer readout_ids, readout_values;
    std::unique_ptr<PinnedHostBuffer> host_readout;
    std::unique_ptr<PinnedHostBuffer> host_mask, host_sample, host_logprobs;
    // EngineOptions::prompt_logprobs: a scored prompt's steps, a column per token.
    std::optional<runtime::PromptScores> prompt_scores;
    std::unique_ptr<WorkspaceArena> sample_workspace;
    // A speculative round's acceptance on the head device, a row per verified sequence: its
    // drafts, the verification's greedy targets, the live draft count and the tokens fed before
    // the round, and the licensed run (tokens, count, accepted drafts, last token); and every
    // slot's token counts before the round, which a round that keeps fewer tokens than it
    // licensed restores.
    // A verification round's inputs, which one copy brings (the rows' sampling, their drafts, live
    // draft counts, lengths and first columns), and what one copy returns (the licensed runs, their
    // lengths and the accepted drafts); host_spec holds both in the same order.
    DeviceBuffer spec_inputs, spec_run, spec_targets, spec_anchors, counts_backup;
    std::unique_ptr<PinnedHostBuffer> host_spec;
    // The licensed run's host copy, which the host reads while the next drafts run behind it.
    std::optional<CudaCompletionEvent> spec_taken;

    // The context cache past the sequences (context_image_store.h): images of the prefixes they
    // give up (the state a turn closed at, and where a sequence ended), of shared prefixes and of
    // the checkpoint of a prompt's last messages, in host pages within a budget; the least
    // recently used go to the disk tier when there is one. A prompt resumes from the longest
    // stored prefix when no free sequence serves more of it.
    //
    // The pages stay pinned once the store has needed them: pinning is slow where the experts and
    // the page cache fill the host's memory (1.1 s for the image of a 32K-token prompt on an RTX
    // 4090 host, while the next prompt waited; pageable memory faulted in as slowly, and huge
    // pages took minutes), so later images reuse the pages of those the store let go. On native
    // Linux, startup pins a reserve, and a thread of the store pins what images need past it and,
    // in pauses, the pages they took.
    // On Windows and WSL2, only images pin pages and the store keeps room in shared GPU memory
    // for the process's later pins.
    using Store = ContextImageStore<models::qwen4_exp::SequenceImage, FlashNextImageHeader>;
    Store store;
    // Each sequence's host pages that its state still holds (--host-cache-sharing).
    std::vector<Store::Lineage> lineages;
    // The host images' budget bytes that could not be pinned at startup (pin_reserve).
    std::uint64_t host_refused = 0;
    // Session slots (session_slots.h).
    SessionSlots session;
    // Shorter prefixes prefill faster than their recurrent state (about 114 MB) copies back.
    static constexpr std::size_t kMinStoredTokens = 128;
    // rest_idle: the tokens a request has decoded, and how long a sequence has been idle, before
    // the idle one leaves the device.
    static constexpr std::size_t kRestTokens      = 32;
    static constexpr auto kRestAfter              = std::chrono::seconds(10);
    static constexpr auto kPinAheadGrace          = std::chrono::milliseconds(50);
    // --prefix-cache-file: the store written at a clean stop and read at startup.
    std::filesystem::path cache_file;
    std::string cache_identity;
    PrefixCacheSaveControl cache_save;

    std::thread worker;

    Impl(Qwen4ExpInstance& i, DeviceContext& d, const EngineOptions& options)
        : instance(i), device(d), max_context(options.max_context),
          max_outstanding(std::size_t(options.max_concurrency) + options.max_pending_requests),
          pending_timeout(options.pending_timeout_ms),
          domain(i.model->resources().public_token_count),
          structured_output(options.structured_output),
          encoded_media(i.frontend.vision_embedding_cache(), options),
          reuse_prefixes(options.context_cache.enabled),
          stable_chunk(options.context_cache.stable_prefill ? i.executor->options().prefill_chunk
                                                            : 0),
          drafts(i.executor->draft_tokens()), lookup_ngram(options.speculative.lookup_ngram),
          lookup_drafts(i.executor->options().lookup_tokens),
          verify_drafts(i.executor->verify_tokens()),
          round_tokens(options.speculative.automatic ? i.executor->cpu_share_tokens() : 0),
          plain_width(i.executor->plain_step_width()), draft_rows(i.executor->speculative_rows()),
          exact_columns(i.executor->exact_columns()),
          limit_verification_columns(options.speculative.backend == SpeculativeBackend::DMtp ||
                                     (options.speculative.backend == SpeculativeBackend::Mtp &&
                                      options.expert_residency == ExpertResidency::Device)),
          round_columns(options.speculative.backend == SpeculativeBackend::DFlash2 &&
                                options.expert_residency == ExpertResidency::Device
                            ? 8
                            : 0),
          diagnostics(options.diagnostic_observer), slots(i.executor->options().sequences),
          decode_rounds_per_prefill(
              options.decode_rounds_per_prefill != 0
                  ? options.decode_rounds_per_prefill
                  : std::max<std::uint32_t>(1, i.executor->options().prefill_chunk / 64)),
          peer_prefill_span_chunks(options.peer_prefill_span_chunks) {
        if (drafts > 0 && options.speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
            mtp_controller.emplace();
            mtp_controller->reset(drafts, 1);
        }
        for (std::size_t b = 1; b <= slots.size(); ++b) {
            for (const auto& [width, seconds] : i.executor->batch_widths(b)) {
                width_planner.seed(b, width, seconds);
            }
        }
        for (std::size_t s = 0; s < slots.size() && s < i.snapshots.size(); ++s) {
            slots[s].snapshot = std::move(i.snapshots[s]);
        }
        i.snapshots.clear();
        holds_ready = i.holds.size() == slots.size();
        for (std::size_t s = 0; holds_ready && s < slots.size(); ++s) {
            slots[s].hold = std::move(i.holds[s]);
        }
        i.holds.clear();
        RankBinding bind(device, i.executor->head_rank());
        const std::size_t rows = slots.size();
        // A sampling call's columns per row: one, or a verification's drafts and bonus.
        const std::size_t width = std::size_t(verify_drafts) + 1;
        // A prompt pass holds one logits column per request that ends its prompt there, and
        // finish_prompt() finds a request's column by this, with structured output or without.
        vocab_rows = static_cast<std::size_t>(i.executor->logits(1).ne[0]);
        if (structured_output) {
            token_mask = DeviceBuffer(rows * width * mask_words() * sizeof(std::uint32_t));
            host_mask  = std::make_unique<PinnedHostBuffer>(rows * width * mask_words() *
                                                            sizeof(std::uint32_t));
            saved_logits    = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            deferred_logits = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            hold_logits     = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
        }
        sample_config   = DeviceBuffer(rows * sizeof(ops::SamplingConfig));
        sample_position = DeviceBuffer(rows * sizeof(std::int32_t));
        sample_out      = DeviceBuffer(rows * sizeof(std::int32_t));
        host_sample     = std::make_unique<PinnedHostBuffer>(
            rows * (sizeof(ops::SamplingConfig) + 2 * sizeof(std::int32_t)));
        token_counts     = DeviceBuffer(rows * domain * sizeof(std::int32_t));
        score_targets    = DeviceBuffer(4096 * sizeof(std::int32_t));
        score_out        = DeviceBuffer(4096 * sizeof(float));
        const std::size_t top = rows * width * kMaximumTokenLogprobs;
        logprob_ids           = DeviceBuffer(top * sizeof(std::int32_t));
        logprob_values        = DeviceBuffer(top * sizeof(float));
        logprob_lse           = DeviceBuffer(rows * width * sizeof(float));
        logprob_flag          = DeviceBuffer(sizeof(std::int32_t));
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
            prompt_scores.emplace(std::min({kMaxPromptScoreColumns, i.executor->max_logit_rows(),
                                            i.executor->options().prefill_chunk}),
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
                                        static_cast<std::int32_t>(verify_drafts), 1,
                                        static_cast<std::int32_t>(rows)));
            const auto plane = [&](std::size_t count) {
                return DeviceBuffer(rows * count * sizeof(std::int32_t));
            };
            const std::size_t inputs =
                rows * (sizeof(ops::SamplingConfig) + (verify_drafts + 3) * sizeof(std::int32_t));
            spec_inputs   = DeviceBuffer(inputs);
            spec_run      = plane(width + 2);
            spec_targets  = plane(width);
            spec_anchors  = plane(1);
            counts_backup = DeviceBuffer(rows * domain * sizeof(std::int32_t));
            host_spec     = std::make_unique<PinnedHostBuffer>(inputs + rows * (width + 2) *
                                                                            sizeof(std::int32_t));
            spec_taken.emplace(device.rank(instance.executor->head_rank()));
        }
        sample_workspace                 = std::make_unique<WorkspaceArena>(workspace);
        const ContextCacheOptions& cache = options.context_cache;
        const bool pin_images_ahead = !serialized_copy_queue();
        if (reuse_prefixes) {
            // An automatic budget is sized here, once the experts are pinned.
            const ContextCacheOptions sized = resolve_auto_host_cache_now(
                cache, options.enable_vision ? std::uint64_t(options.media_cache_bytes) +
                                                   options.media_live_bytes
                                             : 0U,
                device);
            const std::uint64_t budget =
                sized.host_cache_budget_bytes.value_or(cache.host_kv_capacity_bytes);
            // The pages of two images of a whole context (where a prompt's turn closed and where
            // its sequence ended, what a new request stores first), within a quarter of the
            // budget, pinned now rather than while the request that displaces them waits. Without
            // the memory, the store pins its pages as it needs them.
            const std::uint64_t reserve = pin_images_ahead
                ? std::min<std::uint64_t>(
                      budget / 4, 2 * Store::page_rounded(i.executor->image_bytes(max_context)))
                : 0;
            const std::string profile = profile_name(options);
            auto* executor            = i.executor.get();
            store.configure(
                context_image_store_options(cache, budget, reserve, profile, device,
                                            [executor](std::uint32_t position) {
                                                return executor->image_stable_bytes(position);
                                            }),
                profile,
                [executor](std::uint32_t position) { return executor->image_bytes(position); },
                {});
            lineages.resize(slots.size());
            host_refused = store.pin_reserve();
            if (pin_images_ahead) {
                store.pin_behind([this] { device.bind_to_current_thread(); });
            }
            cache_file     = cache.hybrid.persistent_file;
            cache_identity = cache.hybrid.persistent_identity;
            cache_save     = cache.hybrid.persistent_save;
            restore_prefix_cache(store, cache_file, cache_identity, diagnostics);
            stats.host_kv_occupied_bytes = store.host_used();
            stats.host_cache_pinned_bytes = store.host_held();
        }
        i.executor->set_span_progress(
            [this](std::uint32_t done, std::uint32_t layers) { count_span(done, layers); });
        worker = std::thread([this, pin_images_ahead] {
            const DeviceWaitWatch watched(device, "Qwen4-family worker");
            device.bind_to_current_thread();
            loop(pin_images_ahead);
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

    [[nodiscard]] std::size_t mask_words() const noexcept {
        return (std::size_t(domain) + 31) / 32;
    }

    // A decoding request that accepts no token for this long fails with an explicit error rather
    // than holding its sequence, so a stall surfaces as errors. A prompt waiting for its chunks is
    // not measured: with the experts off the GPU a prompt step lasts seconds.
    static constexpr auto kProgressTimeout = std::chrono::seconds(120);
    Clock::time_point progress_checked{};

    // Starts the mask of a structured-output request's next token, from its grammar's state now.
    void schedule_mask(Request& r) {
        const auto grammar = r.output.grammar_state();
        if (grammar) { allow_rewinds(r); }
        r.mask = grammar ? runtime::GrammarMaskJob::start(*grammar, mask_words()) : nullptr;
    }

    // Banned words: whether the request may take its output back to where a banned word began
    // (OutputSession::allow_bad_words_rewind): its sequence still stands there, or the slot's hold
    // snapshot keeps that state; a hold that begins takes the snapshot.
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
        request->vision_wave.reset();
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
        request->vision_wave.reset();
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

    // A failed model file read: every request holding a lane fails with it, their sequences drop
    // what the interrupted round left and keep nothing for the context cache, and the Engine
    // serves the queue on. The next round reads what it needs again.
    void recover_from_read_failure(std::exception_ptr error) {
        std::string what = "a model file read failed";
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& failure) { what = failure.what(); }
        const auto unavailable =
            std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable, what));
        std::uint32_t failed_requests = 0;
        for (std::uint32_t s = 0; s < slots.size(); ++s) {
            Slot& slot = slots[s];
            if (!slot.request) { continue; }
            // A second read failure surfaces while draining the first: the drain completes anyway.
            try {
                instance.executor->abort(s);
            } catch (const FileReadError&) { instance.executor->abort(s); }
            forget(slot);
            complete(std::exchange(slot.request, {}), unavailable);
            ++failed_requests;
        }
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "%s; failed %u running request(s), serving on", what.c_str(),
                           failed_requests);
        std::lock_guard lock(stats_mutex);
        ++stats.engine_recoveries;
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
            failed = true;
            stopping = true;
        }
        for (auto& slot : slots) {
            if (slot.request) { complete(std::exchange(slot.request, {}), error); }
        }
        queue_cv.notify_all();
    }

    void loop(bool pin_images_ahead) {
        for (;;) {
            {
                std::unique_lock lock(queue_mutex);
                const auto ready = [&] {
                    return stopping || !pending.empty() || any_active() || session.tasks.pending();
                };
                if (!ready() && pin_images_ahead && store.pins_ahead() &&
                    !queue_cv.wait_for(lock, kPinAheadGrace, ready)) {
                    lock.unlock();
                    store.restock();
                    publish_stats();
                    continue;
                }
                queue_cv.wait(lock, ready);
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
                if (admit()) {
                    if (pin_images_ahead && reuse_prefixes && slots.size() > 1) {
                        // Each reusable sequence can displace a turn boundary and an endpoint.
                        // Grow on demand, within the same quarter of the host budget as at startup.
                        const auto count = std::ranges::count_if(slots, [](const Slot& slot) {
                            return slot.request && slot.request->reusable;
                        });
                        if (count > 1) {
                            const auto image =
                                Store::page_rounded(instance.executor->image_bytes(max_context));
                            store.grow_reserve(std::min<std::uint64_t>(
                                store.host_budget() / 4, 2 * count * image));
                        }
                    }
                    publish_stats();
                }
                rest_idle();
                worked = step();
                check_progress();
            } catch (const ops::CpuExpertCancelled&) {
                // Native hybrid execution is C1 and has drained every CPU task before throwing.
                // A partially advanced layer stack is discarded; it must never enter the prefix cache.
                try {
                    auto request = slots.front().request;
                    forget(slots.front());
                    instance.executor->abort(0);
                    // MTP can finish the response before its catch-up observes cancellation.
                    // The sequence still needs cleanup, but no second terminal.
                    if (request) { finish_now(request, FinishReason::Cancelled); }
                } catch (...) { fail_engine(std::current_exception()); }
            } catch (const FileReadError&) {
                // A model file read failed (expert or n-gram table bytes): the round cannot finish,
                // but the readers kept nothing the failed read would have supplied.
                try {
                    recover_from_read_failure(std::current_exception());
                } catch (...) { fail_engine(std::current_exception()); }
            } catch (...) {
                // Not a request's own error: the device may be in an unknown state, so the Engine
                // fails with every request it holds.
                fail_engine(std::current_exception());
            }
            publish_stats();
            if (!worked) {
                // Every active request waits for its grammar mask.
                std::unique_lock lock(queue_mutex);
                queue_cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return stopping || !pending.empty(); });
            }
        }
    }

    // The queue depth, from a submitting thread.
    void publish_queue() {
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests = static_cast<std::uint32_t>(pending.size());
    }

    // Every request gauge, from the worker, which owns the slots and the executor.
    void publish_stats() {
        publish_slot_states(*this);
        const NgramTableStats ngram = instance.executor->ngram_stats();
        const auto cache            = instance.executor->expert_cache_stats();
        const ExpertResidencyStats experts{.routes               = cache.routes,
                                           .hits                 = cache.hits,
                                           .cpu_routes           = cache.cpu_routes,
                                           .admitted             = cache.admitted,
                                           .transferred_bytes    = cache.copied_bytes,
                                           .slots                = cache.slots,
                                           .miss_requests        = cache.miss_requests,
                                           .miss_service_ns      = cache.miss_service_ns,
                                           .miss_read_bytes      = cache.miss_read_bytes,
                                           .miss_read_ns         = cache.miss_read_ns,
                                           .cache_read_bytes     = cache.cache_read_bytes,
                                           .cache_grown_bytes    = cache.cache_grown_bytes,
                                           .cache_released_bytes = cache.cache_released_bytes};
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
        stats.shared_kv_tokens = instance.executor->shared_kv_tokens();
        stats.ngram_table           = ngram;
        stats.experts               = experts;
    }

    // The slot's sequence holds nothing the context cache can resume from.
    static void forget(Slot& slot) {
        slot.hold_tokens = 0;
        slot.fed.clear();
        slot.anchor.clear();
        slot.media.clear();
        slot.anchor_media.clear();
    }

    // Drops every stored image of a prefix of the request's prompt.
    void drop_stored_prefixes(const Request& r) {
        store.drop_if([&](const Store::Image& image) {
            return image.tokens.size() <= r.prompt_tokens.size() &&
                   std::equal(image.tokens.begin(), image.tokens.end(), r.prompt_tokens.begin());
        });
        std::lock_guard lock(stats_mutex);
        stats.host_kv_occupied_bytes = store.host_used();
        stats.host_cache_pinned_bytes = store.host_held();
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

    // A request failed on its own: it completes with the error, and its sequence keeps nothing
    // for the context cache, since the sequence may have stopped anywhere.
    void fail(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        if (!request_error(error)) { std::rethrow_exception(error); }
        Slot& slot = slots.at(request->slot);
        if (slot.request == request) {
            slot.request = nullptr;
            clear_session(request->slot);
        }
        complete(request, std::move(error));
    }

    // Tokens of `held` a prompt can start from: all of them when they are a strict prefix of the
    // prompt (its last token is always fed, since the first sample needs its logits), or the
    // whole prompt for a branched read (`whole`), whose branches bring their own, and the media
    // units among them (`held_media`) are the prompt's there; else none.
    static std::uint32_t prefix_reuse(const std::vector<TokenId>& held,
                                      const std::vector<MediaMark>& held_media,
                                      const Request& prompt, bool whole = false) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty() || held.size() > tokens.size() - (whole ? 0 : 1) ||
            !std::equal(held.begin(), held.end(), tokens.begin())) {
            return 0;
        }
        std::size_t units = 0;
        while (units < prompt.media.size() && prompt.media[units].begin < held.size()) { ++units; }
        if (units != held_media.size() ||
            !std::equal(held_media.begin(), held_media.end(), prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(held.size());
    }

    // Where the prompt departs from what a sequence read (`held`, with `held_media`): their
    // common prefix below the prompt's last token, cut back to the start of a media unit it would
    // split; 0 when the media units before it differ.
    static std::uint32_t departure(const std::vector<TokenId>& held,
                                   const std::vector<MediaMark>& held_media,
                                   const Request& prompt) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty()) { return 0; }
        const std::size_t most = std::min(held.size(), tokens.size() - 1);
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
    // checkpoint would serve it: placed where the prompt resumes before that departure.
    void place_departure(Request& r, std::uint32_t from) const {
        if (r.departure_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.departure_at));
            r.departure_at = 0;
        }
        const auto grain = stable_chunk ? stable_chunk : MessageCheckpoint::kGrain;
        std::uint32_t at = r.departs / grain * grain;
        for (const MediaMark& mark : r.media) {
            if (at > mark.begin && at < mark.begin + mark.count) { at = mark.begin; }
        }
        if (at <= from || at < kMinStoredTokens || at >= r.anchor_at) { return; }
        for (const std::uint32_t other : r.shared_at) {
            if (other + MessageCheckpoint::kSeparation > at &&
                at + MessageCheckpoint::kSeparation > other) {
                return;
            }
        }
        r.departure_at = at;
        r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
    }

    // Two concurrent prompts can branch inside the same message (for example after
    // an agent's tools and repository instructions). Neither may have fed a token yet.
    // With a fixed grid the last complete chunk before the fork is safe for both readers.
    void share_prompt(Request& r) {
        if (!reuse_prefixes || !r.reusable || r.branches || !store.enabled() ||
            !r.media.empty() || !instance.executor->options().image_blocks) { return; }
        for (auto& slot : slots) {
            if (!slot.request || slot.request.get() == &r) { continue; }
            auto& peer = *slot.request;
            if (peer.decoding || !peer.reusable || peer.branches || !peer.media.empty() ||
                peer.lora_key != r.lora_key || peer.loop_cd_off != r.loop_cd_off ||
                drafts_for(peer) != drafts_for(r)) {
                continue;
            }
            const auto fork = departure(peer.prompt_tokens, peer.media, r);
            const auto at   = stable_chunk ? fork / stable_chunk * stable_chunk : fork;
            if (at < kMinStoredTokens || at >= r.anchor_at || at >= peer.anchor_at ||
                at <= std::max(r.prefilled, peer.prefilled)) { continue; }
            const auto nearby = [at](const Request& q) {
                return std::ranges::any_of(q.shared_at, [at](std::uint32_t cut) {
                    return cut != at && std::max(cut, at) - std::min(cut, at) <
                                            MessageCheckpoint::kSeparation;
                });
            };
            if (nearby(r) || nearby(peer)) { continue; }
            for (auto* q : {&r, &peer}) {
                auto& cuts = q->shared_at;
                const auto where = std::lower_bound(cuts.begin(), cuts.end(), at);
                if (where == cuts.end() || *where != at) { cuts.insert(where, at); }
            }
        }
    }

    bool waiting_for(const Request& r, const Request& peer) const {
        if (!reuse_prefixes || !r.reusable || !peer.reusable || r.lora_key != peer.lora_key ||
            r.loop_cd_off != peer.loop_cd_off || (drafts_for(r) && !drafts_for(peer))) {
            return false;
        }
        const auto cut = store.next_frontier(r.shared_at, r.prefilled, r.reused);
        return cut != 0 && peer.prefilled < cut &&
               std::binary_search(peer.shared_at.begin(), peer.shared_at.end(), cut) &&
               std::equal(r.prompt_tokens.begin(), r.prompt_tokens.begin() + cut,
                          peer.prompt_tokens.begin());
    }

    // The reuse path of an anchor at the request's anchor_at: its turn closure before the prompt's
    // end, else the end, which the template keeps for a next turn.
    static PrefixReusePath anchor_path(const Request& r) {
        return r.anchor_at < r.prompt_tokens.size() ? PrefixReusePath::PrivateTurnClosure
                                                   : PrefixReusePath::PrivateResponseReplay;
    }

    [[nodiscard]] std::uint32_t reuse(const Slot& slot, const Request& prompt) const {
        const auto s = static_cast<std::uint32_t>(&slot - slots.data());
        if (!reuse_prefixes || !prompt.reusable ||
            instance.executor->lora_key(s) != prompt.lora_key ||
            instance.executor->loop_cd_off(s) != prompt.loop_cd_off) {
            return 0;
        }
        // A live endpoint can include decode tokens, even when its length is chunk-aligned.
        if (stable_chunk) { return prefix_reuse(slot.anchor, slot.anchor_media, prompt); }
        return std::max(prefix_reuse(slot.fed, slot.media, prompt),
                        prefix_reuse(slot.anchor, slot.anchor_media, prompt));
    }

    // ---- The context cache's store ------------------------------------------------------------

    // The disk tier's directory for this model and execution profile: an image holds the KV in its
    // storage format and the drafter's state (the MTP block's, or the DFlash2 or DSpine ring
    // lane's) only when it runs. Verify width changes reductions; disabling PLE changes every
    // layer's recurrent/KV state; a loop adapter (in the artifact identity, an overlay's included)
    // changes them with its passes and LoopCD-Hidden's weight and reference; YaRN rotates the keys
    // by its factor. Each needs its own store.
    [[nodiscard]] std::string profile_name(const EngineOptions& options) const {
        std::string id;
        for (const std::byte b : instance.model->info().artifact_id) {
            char hex[3];
            std::snprintf(hex, sizeof(hex), "%02x", std::to_integer<unsigned>(b));
            id += hex;
        }
        std::string loop;
        if (const auto& run = instance.model->config().loop; run && run->looping()) {
            loop = "-loop" + std::to_string(run->passes) + "-cd" +
                   std::to_string(std::bit_cast<std::uint32_t>(run->cd_omega)) +
                   (run->cd_reference_first ? "f" : "p");
        }
        return std::string("qwen4_exp-image3-") +
               (stable_chunk ? "fixed" + std::to_string(stable_chunk) + "-" : "") +
               (options.context_cache.host_cache_sharing.value() ? "blocks-" : "") + id + loop +
               "-kv" + std::to_string(static_cast<int>(options.kv_cache)) +
               (options.gdn_state_fp16 ? "-gdn16" : "") +
               (instance.executor->options().rope_yarn.active()
                    ? "-yarn" + std::to_string(std::bit_cast<std::uint32_t>(
                                    instance.executor->options().rope_yarn.factor))
                    : std::string()) +
               (options.qsa_indexer_dtype == QsaIndexerDtype::Fp32
                    ? std::string()
                    : std::string("-indexer-") +
                          qsa_indexer_dtype_name(options.qsa_indexer_dtype)) +
               (options.speculative.backend == SpeculativeBackend::DFlash2 ? "-dflash2" : "") +
               (instance.model->dmtp() ? "-dmtp-" + instance.model->dmtp()->artifact_hex : "") +
               (instance.model->dspine() != nullptr
                    ? "-dspine" + instance.model->dspine()->artifact_hex() + "-ring" +
                          std::to_string(models::dspine::ring_capacity(
                              instance.model->dspine()->config(), options.max_context))
                    : std::string()) +
               "-drafts" + std::to_string(drafts) + "-draft-min-p" +
               std::to_string(
                   std::bit_cast<std::uint32_t>(options.speculative.draft_min_p.value_or(0.0F))) +
               "-ngram" +
               (instance.ngram_table_digest.empty() ? std::string("0")
                                                    : instance.ngram_table_digest.substr(0, 16)) +
               "-experts-" + instance.executor->expert_execution_profile();
    }

    // The stored prefix that serves the most of `prompt`: its index and length. A drafting
    // request takes only a state its MTP block followed.
    [[nodiscard]] std::pair<std::size_t, std::uint32_t>
    find_stored(const Request& prompt, bool drafting, bool whole) const {
        return store.best([&](const Store::Image& image) -> std::uint32_t {
            if (image.header.lora != prompt.lora_key) { return std::uint32_t(0); }
            // An explicit session save also puts the live endpoint in the store. Only
            // prefill checkpoints can serve a new request on the fixed grid.
            if (stable_chunk && image.path == PrefixReusePath::PrivateEndpoint) { return 0; }
            if (drafting && !image.header.drafter_follows) { return 0; }
            if (image.header.loop_cd_off != prompt.loop_cd_off) { return 0; }
            return prefix_reuse(image.tokens, image.media, prompt, whole);
        });
    }

    // Keeps the state of sequence `s` up to `tokens`, with the media units `media` among them
    // (its live state, or the snapshot `at`), in the store, unless the store already holds that
    // prefix or it is too short to be worth it.
    void store_image(std::uint32_t s, const std::vector<TokenId>& tokens,
                     const std::vector<MediaMark>& media,
                     const models::qwen4_exp::SequenceSnapshot* at, PrefixReusePath path) {
        if (tokens.size() < kMinStoredTokens || !store.enabled()) { return; }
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
        stats.host_cache_pinned_bytes = store.host_held();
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
        if (slot.fed != slot.anchor && !slot.disposable) {
            store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
        }
    }

    // The store's identity of sequence `s`'s state: the LoRA scales it was computed with.
    [[nodiscard]] ContextImageIdentity state_identity(std::uint32_t s, std::nullptr_t) const {
        return instance.executor->lora_key(s);
    }

    // Loads the stored image of `tokens` and `media` into sequence `s`, reading it from the disk
    // tier when it is only there; false when the store no longer holds it.
    bool restore_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                        const std::vector<MediaMark>& media, const ContextImageIdentity& identity) {
        auto& executor   = *instance.executor;
        std::uint64_t copied = 0;
        const auto bytes     = store.load(
            tokens, media, lineages[s],
            [&](const models::qwen4_exp::SequenceImage& header, std::span<std::byte* const> pages,
                std::size_t page_bytes) {
                copied = executor.load_image(s, header, pages, page_bytes);
            },
            identity);
        if (!bytes) { return false; }
        std::lock_guard lock(stats_mutex);
        stats.state_h2d_count += 1;
        stats.state_h2d_bytes += copied;
        stats.host_kv_occupied_bytes = store.host_used();
        stats.host_cache_pinned_bytes = store.host_held();
        return true;
    }

    // Sequence `s` resumes from the stored image of `tokens` and `media`, as a request would;
    // false when the store no longer holds it.
    bool resume_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                       const std::vector<MediaMark>& media, const ContextImageIdentity& identity) {
        if (instance.executor->shared_context()) {
            hold_context(s, static_cast<std::uint32_t>(tokens.size()));
        }
        if (!restore_stored(s, tokens, media, identity)) { return false; }
        Slot& slot = slots[s];
        forget(slot);
        slot.fed   = tokens;
        slot.media = media;
        slot.disposable = false;
        return true;
    }

    // Sequence `s` holds nothing, nor context pages of a shared store.
    void clear_session(std::uint32_t s) {
        instance.executor->release_context(s);
        if (store.enabled()) { lineages[s] = {}; }
        forget(slots[s]);
    }

    // The positions of a shared context store the request holds while it
    // runs: its prompt, its output and a speculative round past them (a read's branches, up to
    // max_context).
    [[nodiscard]] std::uint32_t context_grant(const Request& r) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.branches || prompt_n >= max_context) { return max_context; }
        const std::uint64_t output = effective_output_capacity(
            r.options.execution.requested_output_tokens, max_context, prompt_n);
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(
            max_context, std::uint64_t(prompt_n) + output + verify_drafts + 2));
    }

    [[nodiscard]] static std::uint32_t context_pages_of(std::uint32_t tokens) {
        return (tokens + kPagedKVPageSize - 1) / kPagedKVPageSize;
    }

    // Whether sequence `s` can hold the request's pages with the free ones and those the idle
    // sequences would give back (hold_context). Always true without a shared store.
    [[nodiscard]] bool context_fits(const Request& r, std::uint32_t s) const {
        const auto& executor = *instance.executor;
        if (!executor.shared_context()) { return true; }
        std::vector<std::uint32_t> idle;
        for (std::uint32_t t = 0; t < slots.size(); ++t) {
            if (t == s || !slots[t].request) { idle.push_back(t); }
        }
        // With no request running every page comes back, and the store holds one max_context.
        return idle.size() == slots.size() ||
               context_pages_of(context_grant(r)) <= executor.attainable_pages(idle);
    }

    // Gives sequence `s` the pages of its first `tokens` positions in the shared context store,
    // taking them from idle sequences, the least recently used first: what each holds goes to the
    // prefix store before its pages do.
    void hold_context(std::uint32_t s, std::uint32_t tokens) {
        auto& executor = *instance.executor;
        while (!executor.reserve_context(s, tokens)) {
            std::optional<std::uint32_t> victim;
            for (std::uint32_t t = 0; t < slots.size(); ++t) {
                if (t == s || slots[t].request || executor.held_pages(t) == 0) { continue; }
                if (!victim || slots[t].last_used < slots[*victim].last_used) { victim = t; }
            }
            if (!victim) {
                throw RequestError(RequestErrorKind::Overloaded,
                                   "the shared context store has no free pages");
            }
            if (reuse_prefixes) { retire(*victim); }
            clear_session(*victim);
        }
    }

    // Where the sequences' device memory holds experts until they reach it, what an idle sequence
    // keeps there (its recurrent state and snapshots, its pages and pools) is worth more to a
    // request that decodes: once one has run for kRestTokens tokens, a sequence idle for kRestAfter
    // goes to the prefix store, one a step, and the next prompt that continues it loads it back.
    void rest_idle() {
        auto& executor = *instance.executor;
        if (slots.size() < 2 || !reuse_prefixes || !store.enabled() || !executor.context_grows()) {
            return;
        }
        const bool decoding = std::ranges::any_of(slots, [](const Slot& slot) {
            return slot.request && slot.request->generated.size() >= kRestTokens;
        });
        const auto now      = Clock::now();
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t s = 0; s < slots.size(); ++s) {
            Slot& slot = slots[s];
            if (slot.request) {
                slot.idle_since.reset();
                continue;
            }
            if (!slot.idle_since) { slot.idle_since = now; }
            if (!decoding || executor.position(s) == 0 || now - *slot.idle_since < kRestAfter) {
                continue;
            }
            if (!oldest || slot.last_used < slots[*oldest].last_used) { oldest = s; }
        }
        if (!oldest) { return; }
        retire(*oldest);
        clear_session(*oldest);
        executor.release_snapshot(slots[*oldest].snapshot);
        executor.release_snapshot(slots[*oldest].hold);
    }

    // After a restore during request `r`: a rewind into pages it shared on a full store may have
    // given some up, which it holds again before its next pass.
    void refill(const Request& r) {
        if (instance.executor->shared_context()) { hold_context(r.slot, context_grant(r)); }
    }

    // Moves queued requests into free sequences, oldest first: each into the free sequence whose
    // cached state serves the most of its prompt, else the least recently used. Returns whether
    // a request left the queue.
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
                    const auto candidate = reuse(slots[s], prompt), current = reuse(slots[*best], prompt);
                    if (candidate > current ||
                        (candidate == current && slots[s].last_used < slots[*best].last_used)) {
                        best = s;
                    }
                }
                if (!best) { return moved; }
                // With a shared context store the oldest request waits for its pages, which the
                // running requests give back as they finish, until its deadline.
                if (!context_fits(*pending.front(), *best) &&
                    Clock::now() <= pending.front()->deadline) {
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
            } catch (...) {
                const std::exception_ptr error = std::current_exception();
                // An error of the round ends every request that holds a slot and clears its
                // sequence: this one's too, however far it came.
                if (!request_error(error)) { slots[*best].request = request; }
                fail(request, error);
            }
        }
    }

    // Whether the request drafts: ExecutionOptions::speculative_drafting off (a decision read)
    // turns the MTP block off for it.
    [[nodiscard]] bool drafts_for(const Request& r) const {
        return drafts > 0 && r.options.execution.speculative_drafting;
    }

    // A request that does not draft runs its prompt without the MTP block, whose catch-up over
    // each prompt step it would never use; its sequence's snapshots and images carry no MTP state.
    void skip_drafter(const Request& r) {
        if (drafts > 0 && !r.options.execution.speculative_drafting) {
            instance.executor->stop_drafting(r.slot);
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
        r.admitted = Clock::now();
        if (executor.shared_context()) { hold_context(s, context_grant(r)); }
        // Resume from the sequence's live state when the prompt continues it, else from the
        // snapshot at the end of its last prompt when the prompt continues that, else from the
        // longest prefix the store keeps; what the sequence held goes to the store first.
        std::uint32_t reused = 0;
        r.departs = reuse_prefixes && r.reusable && !r.branches ? furthest_departure(r) : 0;
        if (reuse_prefixes && r.reusable) {
            // A drafting request resumes only from a state its MTP block followed: a read's
            // prompt passes skip the block (stop_drafting).
            const bool drafting          = drafts_for(r);
            const bool whole             = r.branches != nullptr;
            // The sequence's states ran with LoopCD-Hidden on or off, as the prompt runs.
            const bool same_cd =
                executor.lora_key(s) == r.lora_key && executor.loop_cd_off(s) == r.loop_cd_off;
            const std::uint32_t live =
                stable_chunk || (drafting && !executor.can_draft(s)) || !same_cd
                    ? 0
                    : prefix_reuse(slot.fed, slot.media, r, whole);
            const std::uint32_t anchored =
                (drafting && !slot.snapshot.drafter_follows) || !same_cd
                    ? 0
                    : prefix_reuse(slot.anchor, slot.anchor_media, r, whole);
            const auto [image, from_store] = find_stored(r, drafting, whole);
            if (from_store > std::max(live, anchored)) {
                const std::vector<TokenId> tokens  = store.images()[image].tokens;
                const std::vector<MediaMark> media = store.images()[image].media;
                const PrefixReusePath path         = store.images()[image].path;
                const auto guard = store.protect(image);
                retire(s);
                if (restore_stored(s, tokens, media, r.lora_key)) {
                    forget(slot);
                    slot.fed     = tokens;
                    slot.media   = media;
                    reused       = from_store;
                    r.reuse_path = path;
                }
            } else if (anchored > live) {
                if (slot.fed != slot.anchor && !slot.disposable &&
                    slot.anchor_path != PrefixReusePath::PrivateResponseReplay) {
                    store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
                }
                executor.restore(s, slot.snapshot);
                if (store.enabled()) { store.trim(lineages[s], executor.position(s)); }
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
            executor.reset(s);
            if (store.enabled()) { lineages[s] = {}; }
            // The snapshot's prefix is about to be overwritten.
            forget(slot);
        }
        refill(r);
        executor.expect_context(s, prompt_n);
        executor.set_loop_cd(s, !r.loop_cd_off);
        executor.mention(r.prompt_tokens);
        executor.set_lora(s, r.lora_scales, r.lora_key);
        consume_armed_worker_failure();
        slot.request     = request;
        slot.hold_tokens = 0;
        slot.last_used   = ++use_clock;
        slot.disposable  = stable_chunk || r.disposable;
        r.reused = r.prefilled = reused;
        r.seen_publication = store.publication();
        place_departure(r, reused);
        skip_drafter(r);
        share_prompt(r);
        if (drafts_for(r)) {
            r.speculative.backend =
                instance.model->dmtp() ? SpeculativeBackend::DMtp : SpeculativeBackend::Mtp;
            r.speculative.enabled      = true;
            r.speculative.draft_window = verify_drafts;
            r.speculative.accepted_per_position.assign(verify_drafts, 0);
            if (mtp_controller) {
                r.speculative.adaptive = true;
                r.speculative.rounds_per_window.assign(verify_drafts, 0);
                r.mtp_signal.reset();
            }
        }
        r.prefill_start        = Clock::now();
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

    // Whether `a` runs the next prefill step before `b`. A media prompt that has begun goes on
    // first, since the executor keeps one prompt's media embeddings; then a prompt passed over
    // kPrefillMaxSkip times (the most passed over first); then the shortest remaining prompt, so
    // a short or cached request is not held behind a long prompt whose chunks take seconds with
    // the experts off the GPU. Ties go to the earlier request.
    static bool prefills_before(const Request& a, const Request& b) {
        const auto priority = [](const Request& r) {
            return PrefillPriority::prompt(r.prompt_tokens.size(), r.prefilled, r.id, r.prefill_skips,
                                           !r.media.empty() && r.prefilled > r.reused);
        };
        return priority(a) < priority(b);
    }

    // One prompt step or one decode round; false when there was nothing to run (every active
    // request waits for its grammar mask).
    bool step() {
        auto& executor = *instance.executor;
        const auto cancellation_owner = executor.hybrid_experts() ? slots.front().request : nullptr;
        struct CancellationBorrow {
            models::qwen4_exp::Executor& executor;
            ~CancellationBorrow() { executor.bind_cancellation(nullptr); }
        } cancellation_borrow{executor};
        executor.bind_cancellation(cancellation_owner ? &cancellation_owner->cancelled : nullptr);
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
        // A fairness turn can fall before the producer reaches a distant checkpoint.
        // Spend it advancing that producer instead of computing the same prefix twice.
        if (prefilling && prefilling->prefilled == prefilling->reused && prefilling->media.empty()) {
            for (const Slot& slot : slots) {
                const auto& peer = slot.request;
                if (peer && !peer->decoding && peer->media.empty() && peer->prefilled > peer->reused &&
                    waiting_for(*prefilling, *peer)) {
                    prefilling = peer;
                    break;
                }
            }
        }
        // A prompt's chunk takes far longer than a decode round, so while others decode a prefill
        // step waits for decode_rounds_per_prefill rounds per chunk it computes: proportionally
        // fewer, at least one, for a shorter step, so a short prompt gets in after one round, and
        // more for a step of several chunks, so the streams keep their share of the GPU. A
        // speculative round counts as the tokens its requests fed on average, so drafting gives
        // the streams the tokens plain rounds would and holds a prompt back no longer.
        if (prefilling &&
            (!decoding ||
             decode_run >=
                 double(decode_rounds_before(prompt_step(*prefilling, true).tokens)))) {
            decode_run = 0;
            for (const Slot& slot : slots) {
                if (slot.request && !slot.request->decoding && slot.request != prefilling &&
                    slot.request->prefill_skips != UINT32_MAX) {
                    ++slot.request->prefill_skips;
                }
            }
            prefilling->prefill_skips = 0;
            const std::uint32_t lead_tokens = prompt_step(*prefilling, true).tokens;
            std::uint32_t tokens            = 0;
            try {
                if (!stable_chunk && executor.packs_prompts() && plain_prompt(*prefilling)) {
                    tokens = packed_prefill_step(prefilling);
                } else {
                    prefill_step(prefilling);
                }
            } catch (...) { fail(prefilling, std::current_exception()); }
            // A packed step computed more than the lead's tokens, which its wait was sized for:
            // the next prefill step waits for the rest of their decode rounds too.
            if (decoding && tokens > lead_tokens) {
                decode_run = -double(decode_rounds_before(tokens) - decode_rounds_before(lead_tokens));
            }
            return true;
        }
        if (!decoding) { return false; }
        decode_run += decode_step();
        return true;
    }

    [[nodiscard]] std::uint32_t decode_rounds_before(std::uint32_t tokens) const {
        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,
                             tokens);
    }

    // A prompt step: the tokens it computes, and the shared frontier inside it whose state it
    // keeps in the slot's snapshot as it passes (Executor::forward's cut; 0: none).
    struct PromptStep {
        std::uint32_t tokens = 0;
        std::uint32_t cut    = 0;
    };

    // Prompt tokens still to compute (prefills_before's `left`).
    [[nodiscard]] static std::uint32_t remaining_prompt_tokens(const Request& r) {
        const std::size_t n = r.prompt_tokens.size();
        return static_cast<std::uint32_t>(n - std::min<std::size_t>(r.prefilled, n));
    }

    // At least two admitted requests are prefilling and one of them has at most the cap
    // itself (peer_prefill_span_chunks chunks) of prompt left: its first token would
    // otherwise wait out a whole span packed behind the other's chunks, and at that
    // remaining the capped span is the span it finishes in. The threshold is the cap,
    // not a full span: a peer with more than the cap left would only crawl at the
    // capped rate to a worse first token, and a lone long prompt never qualifies at
    // any remaining (its tail has nobody waiting). A branched read past its prompt
    // (remaining 0, not decoding) is no short peer either: its branch steps are not
    // sized here. On request, the first such request's id (the one the cap is logged
    // for). False at once when the flag is off, so every sizing then is exactly as
    // without it.
    [[nodiscard]] bool short_peer_prefilling(std::uint64_t* short_id = nullptr) const {
        if (peer_prefill_span_chunks == 0) { return false; }
        const std::uint32_t threshold =
            peer_prefill_span_chunks * instance.executor->options().prefill_chunk;
        std::uint32_t prefilling = 0;
        std::uint64_t short_one  = 0;
        for (const Slot& slot : slots) {
            const auto& request = slot.request;
            if (!request || request->decoding) { continue; }
            if (request->branches &&
                request->prefilled == request->prompt_tokens.size()) {
                continue; // a branched read past its prompt, not a prefilling peer
            }
            ++prefilling;
            if (short_one == 0 && remaining_prompt_tokens(*request) <= threshold) {
                short_one = request->id;
            }
        }
        if (prefilling < 2 || short_one == 0) { return false; }
        if (short_id) { *short_id = short_one; }
        return true;
    }

    // The token budget of one prompt step or packed span: a full span, two chunks at most
    // while others decode, and peer_prefill_span_chunks chunks while a short peer
    // prefills. The first sizing a short request's cap actually shrinks is logged once,
    // by its id, so the cap's engagements are greppable beside the startup diagnostic.
    [[nodiscard]] std::uint32_t span_budget_tokens(bool decoding) const {
        const auto& executor = *instance.executor;
        std::uint32_t step   = executor.prompt_step();
        if (decoding) {
            step = std::min(step, kPeerSpanChunks * executor.options().prefill_chunk);
        }
        std::uint64_t short_id = 0;
        if (short_peer_prefilling(&short_id)) {
            const std::uint32_t cap = peer_prefill_span_chunks * executor.options().prefill_chunk;
            if (step > cap) {
                if (short_id != peer_cap_last_logged) {
                    peer_cap_last_logged = short_id;
                    publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                                       "peer-prefill span cap engaged: request %llu, budget %u "
                                       "tokens (was %u)",
                                       static_cast<unsigned long long>(short_id), cap, step);
                }
                step = cap;
            }
        }
        return step;
    }

    // The request's next prefill step: a span where the executor has them, else a chunk. A span
    // is one step, which with the experts off the GPU lasts seconds, and the requests that are
    // decoding wait for all of it: while any decodes, a step is two chunks at most. With `cuts`
    // a span may pass a shared frontier (a step that runs alone).
    [[nodiscard]] PromptStep prompt_step(const Request& r, bool cuts) const {
        const auto& executor             = *instance.executor;
        const auto prompt_n              = static_cast<std::uint32_t>(r.prompt_tokens.size());
        // Branched reads keep the full span here (v1 scope cut): they are neither the
        // short peer the cap protects nor sized by span_budget_tokens below.
        if (r.branches && r.prefilled == prompt_n) {
            const std::size_t left =
                (*r.branches)[r.branch_results.size()].tokens.size() - r.branch_fed;
            return {static_cast<std::uint32_t>(
                std::min<std::size_t>(left, executor.prompt_step()))};
        }
        // A scored prompt keeps no state on the way, and each of its steps' columns is a record.
        if (r.scores_prompt) { return {std::min(prompt_scores->columns(), prompt_n - r.prefilled)}; }
        // Keep the arithmetic width independent of peers, cache hits and marker placement.
        if (stable_chunk && plain_prompt(r)) {
            return {std::min(stable_chunk, prompt_n - r.prefilled)};
        }
        // A step ends where the context cache keeps the state: with host or disk experts every
        // step's wide pass copies the experts, so a prompt the cache does not keep runs whole.
        // `after` is where the cache keeps the state next past the first frontier ahead.
        std::uint32_t until = prompt_n, frontier = 0, after = prompt_n;
        if (reuse_prefixes && r.reusable) {
            if (r.prefilled < r.anchor_at) { until = r.anchor_at; }
            after = until;
            for (std::size_t i = 0; i < r.shared_at.size(); ++i) {
                if (r.shared_at[i] > r.prefilled) {
                    frontier = r.shared_at[i];
                    if (i + 1 < r.shared_at.size()) { after = std::min(after, r.shared_at[i + 1]); }
                    break;
                }
            }
        }
        // A media prompt prefills no further than its encoded media reach.
        if (!r.media.empty() && r.media_ready > r.prefilled) {
            until = std::min(until, r.media_ready);
            after = std::min(after, until);
        }
        const std::uint32_t chunk_tokens = executor.options().prefill_chunk;
        std::uint32_t step               = executor.prompt_step();
        const bool peers_decoding =
            std::any_of(slots.begin(), slots.end(), [&](const Slot& other) {
                return other.request && other.request.get() != &r && other.request->decoding;
            });
        step = span_budget_tokens(peers_decoding);
        if (frontier != 0 && frontier < until) {
            // A span goes on past the frontier with the chunks the steps from there would run
            // (to `after`, or whole chunks), so that the experts cross the bus once for both
            // sides, and keeps the state at the frontier as it passes. Only where each side
            // starts with a chunk wider than the narrow ones: a step of narrow chunks copies only
            // the experts it misses, so passing the frontier saves no copy there, and a span
            // that passed one into a narrow chunk measured slower than the two steps.
            const std::uint32_t narrow = executor.narrow_prompt_tokens();
            if (cuts && narrow != 0 && !r.branches && frontier - r.prefilled < step &&
                frontier - r.prefilled > narrow) {
                const std::uint32_t room = r.prefilled + step - frontier;
                const std::uint32_t end  = after - frontier <= room
                                               ? after
                                               : frontier + room / chunk_tokens * chunk_tokens;
                if (end - frontier > narrow) { return {end - r.prefilled, frontier}; }
            }
            until = frontier;
        }
        return {std::min(step, until > r.prefilled ? until - r.prefilled : 0U)};
    }

    // Publishes a committed preview with the logprob records it released, which a streaming
    // request receives on the commit's content delta.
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

    // Samples one token per row from the first rows.size() columns of the head logits (or of
    // `source`); a grammar's mask restricts its row to the tokens its state allows. A row that asks
    // for logprobs gets the sampled token's record in `logprobs`, under the distribution its token
    // was drawn from.
    void sample(std::span<const SampleRow> rows, std::int32_t purpose, std::span<TokenId> out,
                std::span<runtime::RawTokenLogprob> logprobs, const Tensor* source = nullptr) {
        RankBinding bind(device, instance.executor->head_rank());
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
            config.token_counts =
                row.counts ? static_cast<std::int32_t*>(token_counts.p) + std::size_t(row.slot) * domain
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
        auto* host_values = reinterpret_cast<float*>(host_ids + slots.size() * kMaximumTokenLogprobs);
        if (gather) {
            // Before sampling adds the tokens to the penalty counts.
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
        instance.executor->raise_service_failure();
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

    // Frees the request's sequence (keeping its state for the context cache) and completes it.
    void finish(const std::shared_ptr<Request>& request, FinishReason reason) {
        instance.executor->save_expert_profile();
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
        // A streamed tower's items hold the first device while they encode, as an exclusive
        // overlay window does; they borrow no text weights.
        result.timings.overlay_windows           = r.streamed_items;
        result.timings.overlay_exclusive_windows = r.streamed_items;
        result.timings.overlay_window_seconds    = r.streamed_seconds;
        result.timings.overlay_staged_bytes      = r.streamed_bytes;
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

    // Before the first prompt step a peer may have stored a longer match, even if admission
    // already found the system prefix. Once a step has run, keep that computation history.
    // A cancelled request finishes. A branched read past its prompt runs its
    // branch step, and one whose last prompt step opens its branches runs both; a media prompt
    // runs its tower. The step (prompt_step with `cuts`), or nothing when the step has run or
    // ended the request.
    std::optional<PromptStep> begin_prefill(const std::shared_ptr<Request>& request, bool cuts) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.cancelled.load(std::memory_order_acquire)) {
            finish_now(request, FinishReason::Cancelled);
            return std::nullopt;
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.reused &&
            r.seen_publication != store.publication()) {
            r.seen_publication = store.publication();
            const auto [image, from_store] = find_stored(r, drafts_for(r), r.branches != nullptr);
            if (from_store > r.reused) {
                const auto additional = from_store - r.reused;
                const std::vector<TokenId> tokens  = store.images()[image].tokens;
                const std::vector<MediaMark> media = store.images()[image].media;
                const PrefixReusePath path         = store.images()[image].path;
                if (restore_stored(r.slot, tokens, media, r.lora_key)) {
                    refill(r);
                    forget(slot);
                    slot.fed     = tokens;
                    slot.media   = media;
                    r.reuse_path = path;
                    r.reused = r.prefilled = from_store;
                    place_departure(r, from_store);
                    skip_drafter(r);
                    std::lock_guard lock(stats_mutex);
                    stats.reused_prompt_tokens += additional;
                }
            }
        }
        if (r.branches && r.prefilled == prompt_n) {
            branch_step(request);
            return std::nullopt;
        }
        if (!r.media.empty() && r.prefilled < prompt_n &&
            (r.prefilled == r.reused || r.prefilled == r.media_ready)) {
            // The tower encodes the media past the prefix the prompt resumes from, a round at a
            // time as far as the executor's merged-token limit holds them. Their embeddings stay
            // until another round or prompt's media replace them; prompts with media prefill one
            // at a time, so this one is done first.
            const auto& data = models::qwen3_5::PreparedPromptAccess::view(r.prompt);
            const auto& vision = *instance.model->vision_config();
            if (!r.vision_control_plan) {
                r.vision_control_plan = models::qwen3_5::plan_vision_control(data, vision);
            }
            const auto selection = models::qwen3_5::select_vision_round(
                *r.vision_control_plan, executor.position(r.slot),
                executor.options().vision_max_merged_tokens, prompt_n);
            const auto vision_start = Clock::now();
            const auto wave_workers = encoded_media.cache ? 0 : executor.media_wave_workers();
            // The handoff remains the original selection, even if a wider wave
            // can encode several full items ahead. Do not mix clips or images.
            if (r.vision_wave && selection.begin >= r.vision_wave_begin + r.vision_wave_count) {
                r.vision_wave.reset();
            }
            if (wave_workers > 1 && r.cancelled.load(std::memory_order_acquire)) {
                r.vision_wave.reset();
                finish_now(request, FinishReason::Cancelled);
                return std::nullopt;
            }
            if (!r.vision_wave && selection.end == selection.begin + 1 && wave_workers > 1) {
                const auto end = models::qwen3_5::select_vision_wave_end(
                    data, *r.vision_control_plan, selection, wave_workers,
                    instance.model->config().hidden_size);
                if (end > selection.end) {
                    const auto controls = models::qwen3_5::build_vision_control(
                        data, *r.vision_control_plan, selection.begin, end);
                    std::vector<models::qwen4_exp::MediaItem> wave;
                    for (std::size_t i = 0; i < controls.items.size(); ++i) {
                        wave.push_back(
                            {.patches = data.media_payloads.at(selection.begin + i)->span(),
                             .control = &controls.items[i]});
                    }
                    const auto stride = controls.items.front().merged_count *
                                        std::size_t(instance.model->config().hidden_size);
                    // The wave selector checked this multiplication against
                    // the hard per-wave ceiling. Reserve the actual bytes
                    // before launching any GPU work. Retry a smaller wave
                    // only if it can still use at least two workers.
                    auto payload =
                        instance.frontend.try_allocate_vision_output(stride * wave.size());
                    while (!payload && wave.size() > 2) {
                        wave.pop_back();
                        payload =
                            instance.frontend.try_allocate_vision_output(stride * wave.size());
                    }
                    const auto wave_start = Clock::now();
                    const auto bytes =
                        payload ? executor.encode_media_wave(wave, payload->mutable_span()) : 0;
                    if (bytes) {
                        r.vision_wave        = std::move(payload);
                        r.vision_wave_count  = wave.size();
                        r.vision_wave_stride = stride;
                        r.vision_wave_begin  = selection.begin;
                        r.streamed_items += static_cast<std::uint32_t>(wave.size());
                        r.streamed_bytes += bytes;
                        r.streamed_seconds += seconds(wave_start, Clock::now());
                    }
                }
            }
            if ((wave_workers > 1 || r.vision_wave) &&
                r.cancelled.load(std::memory_order_acquire)) {
                r.vision_wave.reset();
                finish_now(request, FinishReason::Cancelled);
                return std::nullopt;
            }
            const auto control = models::qwen3_5::build_vision_control(
                data, *r.vision_control_plan, selection.begin, selection.end);
            std::vector<models::qwen4_exp::MediaItem> items;
            items.reserve(control.items.size());
            for (std::size_t i = 0; i < control.items.size(); ++i) {
                const auto index = selection.begin + i;
                std::span<const std::uint16_t> encoded;
                if (r.vision_wave && index >= r.vision_wave_begin &&
                    index - r.vision_wave_begin < r.vision_wave_count) {
                    encoded = r.vision_wave->span().subspan(
                        (index - r.vision_wave_begin) * r.vision_wave_stride, r.vision_wave_stride);
                }
                items.push_back({.patches = data.media_payloads.at(index)->span(),
                                 .control = &control.items[i],
                                 .key = encoded_media.key(data.vision_items.at(index),
                                                          *data.media_payloads.at(index), 0,
                                                          control.items[i].merged_count,
                                                          instance.model->config().hidden_size),
                                 .encoded = encoded});
            }
            const auto handoff_start = Clock::now();
            const auto round =
                executor.set_media(r.slot, items, data.positions, data.rope_delta, encoded_media.cache);
            const auto handoff_end = Clock::now();
            const double elapsed   = seconds(handoff_start, handoff_end);
            if (round.encoded || round.cached || round.wave) {
                r.vision_seconds += wave_workers > 1 ? seconds(vision_start, handoff_end) : elapsed;
            }
            if (round.streamed_bytes > 0) {
                r.streamed_items += static_cast<std::uint32_t>(round.encoded);
                r.streamed_bytes += round.streamed_bytes;
                // With reuse enabled, a round may also hash, capture or restore embeddings.
                r.streamed_seconds += encoded_media.cache ? round.streamed_seconds : elapsed;
            }
            if (r.vision_wave && selection.end >= r.vision_wave_begin + r.vision_wave_count) {
                r.vision_wave.reset();
            }
            r.media_ready = std::min(round.ready, selection.ready);
            // The caller can cancel while an overlay window owns the rank arenas.
            // End at this boundary, before a long text step consumes the window.
            if (r.cancelled.load(std::memory_order_acquire)) {
                finish_now(request, FinishReason::Cancelled);
                return std::nullopt;
            }
        }
        const PromptStep step = prompt_step(r, cuts);
        if (opens_branches(r, step.tokens)) {
            prompt_branch_pass(request, step.tokens);
            return std::nullopt;
        }
        return step;
    }

    // Books a prompt step of `n` tokens that ran for the request, its last token's logits column
    // `column` of logits(rows): the context cache's images at its frontiers (at `cut`, a frontier
    // it passed, from the slot's snapshot), its progress, and at the prompt's end its first token.
    void end_prefill(const std::shared_ptr<Request>& request, std::uint32_t n,
                     std::uint32_t column, std::uint32_t rows, std::uint32_t cut = 0) {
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
        count_prefill(r, r.prefilled - r.reused, Clock::now());
        if (cut != 0) {
            const std::vector<TokenId> prefix(slot.fed.begin(), slot.fed.begin() + cut);
            std::vector<MediaMark> media;
            bool whole = true; // no media unit straddles the frontier
            for (const MediaMark& mark : slot.media) {
                if (mark.begin >= cut) { continue; }
                whole = whole && mark.begin + mark.count <= cut;
                media.push_back(mark);
            }
            if (whole) {
                store_image(r.slot, prefix, media, &slot.snapshot,
                            cut == r.checkpoint_at || cut == r.departure_at
                                ? PrefixReusePath::PrivateLongAnchor
                                : PrefixReusePath::SharedStablePrefix);
            }
        }
        if (reuse_prefixes && r.reusable &&
            std::binary_search(r.shared_at.begin(), r.shared_at.end(), r.prefilled)) {
            store_image(r.slot, slot.fed, slot.media, nullptr,
                        r.prefilled == r.checkpoint_at || r.prefilled == r.departure_at
                            ? PrefixReusePath::PrivateLongAnchor
                            : PrefixReusePath::SharedStablePrefix);
        }
        // The last full chunk before the logits token also serves a repeat in the same slot.
        const bool anchor = stable_chunk
                                ? r.prefilled < prompt_n && prompt_n - r.prefilled <= stable_chunk
                                : r.prefilled == r.anchor_at;
        if (reuse_prefixes && r.reusable && anchor) {
            executor.snapshot(r.slot, slot.snapshot);
            slot.anchor_path = stable_chunk ? PrefixReusePath::PrivateLongAnchor : anchor_path(r);
            slot.anchor       = slot.fed;
            slot.anchor_media = slot.media;
        }
        if (r.observation.prompt_progress) {
            r.chunks_under_way.push_back({executor.mark_prompt(), r.prefilled});
            // Waiting for every chunk as it is queued would keep pipeline stages from overlapping.
            const std::size_t ahead = r.prefilled < prompt_n ? executor.pipeline_stages() - 1 : 0;
            while (r.chunks_under_way.size() > ahead) {
                const auto [mark, tokens] = r.chunks_under_way.front();
                r.chunks_under_way.pop_front();
                executor.wait_prompt_mark(mark);
                observe_prompt(r, tokens);
            }
        }
        if (r.prefilled < prompt_n) { return; }
        if (r.branches) { return; } // the next steps run the branches
        finish_prompt(request, column, rows);
    }

    // Feeds the next chunk of a prompt, which ends at the anchor when one lies ahead, where the
    // sequence's state is kept for the context cache; at the prompt's end samples the first token.
    void prefill_step(const std::shared_ptr<Request>& request) {
        const std::optional<PromptStep> step = begin_prefill(request, true);
        if (step) { feed_prompt(request, *step); }
    }

    // The next position after `from` whose state is kept (anchor, shared prefix checkpoint, or
    // prompt end).
    [[nodiscard]] static std::uint32_t prefill_state_at(const Request& r, std::uint32_t from) {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        std::uint32_t until = from < r.anchor_at ? r.anchor_at : prompt_n;
        for (const std::uint32_t frontier : r.shared_at) {
            if (frontier > from) {
                until = std::min(until, frontier);
                break;
            }
        }
        return until;
    }

    // Runs the request's prompt step alone.
    void feed_prompt(const std::shared_ptr<Request>& request, PromptStep step) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto prompt   = std::span<const TokenId>(r.prompt_tokens);
        const std::uint32_t n = step.tokens;
        // The next step's table rows are read while this one runs.
        const auto next = prompt.subspan(
            r.prefilled + n, std::min(executor.prompt_step(), prompt_n - r.prefilled - n));
        if (r.scores_prompt) {
            // Every token of a scored prompt's step leaves its logits; the last one's at the
            // prompt's end draw the first token as an ordinary prompt's single column does.
            {
                const SpanSharesScope shares(span_shares, {{&r, r.prefilled, n}});
                executor.forward(r.slot, prompt.subspan(r.prefilled, n), n, next, {},
                                 r.prefilled + n);
                NINFER_CUDA_STAGE("prefill");
            }
            score_prompt(r, n);
            end_prefill(request, n, n - 1, n, 0);
            return;
        }
        models::qwen4_exp::PromptCut cut;
        if (step.cut != 0) {
            // The slot's snapshot takes the state at the frontier: the anchor it held goes.
            slot.anchor.clear();
            slot.anchor_media.clear();
            cut = {.tokens = step.cut - r.prefilled, .state = &slot.snapshot};
        }
        // Each full chunk may become a checkpoint after this pass has started. Keep its
        // drafter window complete even if no peer has requested that boundary yet.
        const std::uint32_t state_at = stable_chunk && plain_prompt(r)
            ? r.prefilled + n
            : prefill_state_at(r, step.cut != 0 ? step.cut : r.prefilled);
        // Only the prompt's last step leaves logits (end_prefill samples them).
        {
            const SpanSharesScope shares(span_shares, {{&r, r.prefilled, n}});
            executor.forward(r.slot, prompt.subspan(r.prefilled, n),
                             r.prefilled + n < prompt_n ? 0 : 1, next, cut, state_at);
            NINFER_CUDA_STAGE("prefill");
        }
        end_prefill(request, n, 0, 1, step.cut);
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
        }
        for (const runtime::RawTokenLogprob& record : raw) {
            r.prompt_logprobs.push_back(instance.frontend.token_logprob(record));
        }
    }

    // A prompt without branches or media, whose steps may share a span with other prompts'. A
    // scored prompt runs alone: its steps keep a column per token.
    [[nodiscard]] static bool plain_prompt(const Request& r) {
        return !r.branches && r.media.empty() && !r.scores_prompt;
    }

    // A prompt step of `lead` (a plain prompt) that also takes the steps of other plain prompts,
    // in prefills_before order, as long as they fit one span (two chunks while others decode):
    // their chunks reach each layer together, so its uncached experts cross the bus once for all
    // of them. A step that does not end its prompt takes whole chunks, so every prompt runs the
    // chunks, and each piece the arithmetic, it would alone. A prompt that could start from the
    // prefix a packed prompt is about to store waits for it. Returns the tokens computed.
    std::uint32_t packed_prefill_step(const std::shared_ptr<Request>& lead) {
        auto& executor = *instance.executor;
        const std::optional<PromptStep> lead_step = begin_prefill(lead, true);
        if (!lead_step) { return 0; }
        // A step that passes a frontier runs alone, its state there kept in the slot's snapshot.
        if (lead_step->cut != 0) {
            feed_prompt(lead, *lead_step);
            return lead_step->tokens;
        }
        const std::uint32_t lead_n = lead_step->tokens;
        const std::uint32_t chunk = executor.options().prefill_chunk;
        const bool decoding       = std::any_of(slots.begin(), slots.end(), [](const Slot& slot) {
            return slot.request && slot.request->decoding;
        });
        std::uint32_t budget = span_budget_tokens(decoding);
        if (peer_prefill_span_chunks != 0 && lead_n == remaining_prompt_tokens(*lead)) {
            // The lead finishes its prompt in this step: however long it is, nothing
            // behind it in this span is worth more than one chunk past its end, so a
            // short lead's first token does not wait out the rest of a full span
            // (a long lead's budget is unchanged: lead_n + chunk is a full span).
            budget = std::min(budget, lead_n + chunk);
        }
        // The lead was sized by prompt_step through the same budget, so budget >=
        // lead_n already; keep the floor so the whole-chunk fill below can never wrap
        // budget - total, and log if it ever fires instead of masking a disagreement.
        const std::uint32_t lead_floor = std::min(lead_n, executor.prompt_step());
        if (budget < lead_floor) {
            publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                               "peer-prefill span budget guard fired: budget %u below lead %u",
                               budget, lead_floor);
            budget = lead_floor;
        }
        struct Packed {
            std::shared_ptr<Request> request;
            std::uint32_t tokens = 0;
        };
        std::vector<Packed> packed{{lead, lead_n}};
        std::uint32_t total = lead_n;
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
            return std::any_of(packed.begin(), packed.end(), [&](const Packed& p) {
                return waiting_for(r, *p.request);
            });
        };
        for (const auto& request : candidates) {
            if (packed.size() >= executor.max_logit_rows() || budget - total < chunk) { break; }
            std::optional<std::uint32_t> n;
            try {
                if (const auto step = begin_prefill(request, false)) { n = step->tokens; }
            } catch (...) {
                fail(request, std::current_exception());
                continue;
            }
            if (!n || *n == 0 || shares_store(*request)) { continue; }
            if (*n > budget - total) { *n = (budget - total) / chunk * chunk; }
            packed.push_back({request, *n});
            request->prefill_skips = 0;
            total += *n;
        }
        if (packed.size() == 1) {
            feed_prompt(lead, *lead_step);
            return total;
        }
        std::vector<models::qwen4_exp::PromptPiece> pieces;
        for (const Packed& p : packed) {
            pieces.push_back(
                {.sequence = p.request->slot,
                 .tokens   = std::span<const TokenId>(p.request->prompt_tokens)
                                 .subspan(p.request->prefilled, p.tokens),
                 .logits   = p.request->prefilled + p.tokens >= p.request->prompt_tokens.size(),
                 .state_at = prefill_state_at(*p.request, p.request->prefilled)});
        }
        // The last piece's next step's table rows are read while this one runs.
        const Request& last  = *packed.back().request;
        const auto last_end  = last.prefilled + packed.back().tokens;
        const auto next      = std::span<const TokenId>(last.prompt_tokens)
                              .subspan(last_end, std::min<std::size_t>(
                                                     executor.prompt_step(),
                                                     last.prompt_tokens.size() - last_end));
        try {
            std::vector<SpanShare> shares;
            for (const Packed& p : packed) {
                shares.push_back({p.request.get(), p.request->prefilled, p.tokens});
            }
            const SpanSharesScope scope(span_shares, std::move(shares));
            executor.forward_pieces(pieces, next);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (std::size_t i = 1; i < packed.size(); ++i) { fail(packed[i].request, error); }
            throw;
        }
        const auto rows = static_cast<std::uint32_t>(packed.size());
        for (std::uint32_t i = 0; i < rows; ++i) {
            try {
                end_prefill(packed[i].request, packed[i].tokens, i, rows);
            } catch (...) { fail(packed[i].request, std::current_exception()); }
        }
        return total;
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
        // Branches that fit a prompt chunk run in shared passes (branch_pass); a longer one runs
        // alone, chunk by chunk.
        const bool shared = r.branch_fed == 0 && executor.runs_branches() &&
                            branch.tokens.size() <= executor.options().prefill_chunk;
        // A branch starts from the state at the prompt's end: the sequence's own at the first
        // branch, kept in its snapshot (the anchor) for the others; a shared pass restores it.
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
                if (!shared) {
                    executor.restore(r.slot, slot.snapshot);
                    refill(r);
                    slot.fed   = slot.anchor;
                    slot.media = slot.anchor_media;
                }
            }
        }
        if (shared) {
            branch_pass(request);
            return;
        }
        const std::uint32_t n = prompt_step(r, false).tokens;
        const auto chunk      = std::span<const TokenId>(branch.tokens).subspan(r.branch_fed, n);
        // Only the branch's last step leaves logits, which its first token reads.
        executor.forward(r.slot, chunk, r.branch_fed + n < branch.tokens.size() ? 0 : 1);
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

    // Publishes that `tokens` of the prompt are in to a request that observes its progress.
    void observe_prompt(Request& r, std::uint32_t tokens) {
        {
            std::lock_guard lock(r.mutex);
            r.stream_progress = PromptProgress{
                .total_prompt_tokens     = static_cast<std::uint32_t>(r.prompt_tokens.size()),
                .reused_prompt_tokens    = r.reused,
                .processed_prompt_tokens = tokens,
                .elapsed_ns              = elapsed_ns(r.admitted, Clock::now())};
        }
        r.cv.notify_all();
    }

    // Whether a branched read's prompt step of `n` tokens is its last and its first branch fits
    // the chunk beside it, so the step and the branches run in one pass (prompt_branch_pass). A
    // media prompt prefills in passes of its own.
    [[nodiscard]] bool opens_branches(const Request& r, std::uint32_t n) const {
        const auto& executor = *instance.executor;
        const auto prompt_n  = static_cast<std::uint32_t>(r.prompt_tokens.size());
        return r.branches && r.media.empty() && executor.runs_branches() && n > 0 &&
               r.prefilled + n == prompt_n &&
               n + (*r.branches)[0].tokens.size() <= executor.options().prefill_chunk;
    }

    // Appends the next branches of a branched read from `first` to `tokens` while they fit one
    // prompt chunk beside what it holds and their rows the logits; their lengths, in order.
    [[nodiscard]] std::vector<std::uint32_t> pack_branches(const Request& r, std::size_t first,
                                                           std::vector<TokenId>& tokens) const {
        const auto& executor                             = *instance.executor;
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        const std::size_t room                           = executor.options().prefill_chunk;
        const std::size_t rows                           = executor.max_logit_rows();
        std::vector<std::uint32_t> lengths;
        for (std::size_t b = first; b < branches.size() && lengths.size() < rows &&
                                    tokens.size() + branches[b].tokens.size() <= room;
             ++b) {
            tokens.insert(tokens.end(), branches[b].tokens.begin(), branches[b].tokens.end());
            lengths.push_back(static_cast<std::uint32_t>(branches[b].tokens.size()));
        }
        return lengths;
    }

    // A branched read's last prompt step and its first branches in one pass
    // (Executor::forward_prompt_branches): the state at the prompt's end goes to the slot's
    // snapshot, the anchor the later branches start from, as the pass reaches it, and each layer's
    // experts cross the bus once for the prompt's tokens and the branches'.
    void prompt_branch_pass(const std::shared_ptr<Request>& request, std::uint32_t n) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        std::vector<TokenId> tokens(chunk.begin(), chunk.end());
        const std::vector<std::uint32_t> lengths = pack_branches(r, 0, tokens);
        executor.forward_prompt_branches(r.slot, n, slot.snapshot, tokens, lengths);
        r.prefilled = prompt_n;
        count_prefill(r, r.prefilled - r.reused, Clock::now());
        slot.fed.assign(r.prompt_tokens.begin(), r.prompt_tokens.end());
        slot.media        = r.media;
        slot.anchor       = slot.fed;
        slot.anchor_media = slot.media;
        slot.anchor_path  = PrefixReusePath::PrivateResponseReplay;
        if (reuse_prefixes && r.reusable &&
            std::binary_search(r.shared_at.begin(), r.shared_at.end(), prompt_n)) {
            store_image(r.slot, slot.anchor, slot.anchor_media, &slot.snapshot,
                        PrefixReusePath::SharedStablePrefix);
        }
        // The pass waited for its copies, so the prompt is in.
        if (r.observation.prompt_progress) {
            r.chunks_under_way.clear();
            observe_prompt(r, r.prefilled);
        }
        const std::vector<TokenId>& last = (*r.branches)[lengths.size() - 1].tokens;
        slot.fed.insert(slot.fed.end(), last.begin(), last.end());
        read_branches(request, lengths);
    }

    // The next branches of a branched read that fit one prompt chunk together, from the snapshot
    // at the prompt's end in one pass (Executor::forward_branches): each layer's experts cross the
    // bus once for all of them.
    void branch_pass(const std::shared_ptr<Request>& request) {
        Request& r              = *request;
        Slot& slot              = slots[r.slot];
        auto& executor          = *instance.executor;
        const std::size_t first = r.branch_results.size();
        std::vector<TokenId> tokens;
        const std::vector<std::uint32_t> lengths = pack_branches(r, first, tokens);
        executor.forward_branches(r.slot, slot.snapshot, tokens, lengths);
        const std::vector<TokenId>& last = (*r.branches)[first + lengths.size() - 1].tokens;
        slot.fed.assign(r.prompt_tokens.begin(), r.prompt_tokens.end());
        slot.fed.insert(slot.fed.end(), last.begin(), last.end());
        slot.media = r.media;
        read_branches(request, lengths);
    }

    // The first tokens of the branches a pass just ran (`lengths`, after those already read), a
    // lane's worth of logit rows at a time; once the last branch is read, the prompt is in.
    void read_branches(const std::shared_ptr<Request>& request,
                       std::span<const std::uint32_t> lengths) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        const std::size_t first                          = r.branch_results.size();
        r.progress              = Clock::now();
        const Tensor logits     = executor.logits(static_cast<std::uint32_t>(lengths.size()));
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

    // The prompt steps of the span the executor runs: each request's prefilled tokens before it
    // and its tokens in it. A span lasts seconds with the experts off the GPU, so count_span()
    // books each queued layer's share of its tokens instead of all of them at its end.
    struct SpanShare {
        Request* request      = nullptr;
        std::uint32_t before  = 0;
        std::uint32_t tokens  = 0;
    };
    std::vector<SpanShare> span_shares;

    // Sets span_shares for one prompt call and clears them when it returns or throws.
    struct SpanSharesScope {
        std::vector<SpanShare>& shares;
        SpanSharesScope(std::vector<SpanShare>& to, std::vector<SpanShare> from) : shares(to) {
            shares = std::move(from);
        }
        ~SpanSharesScope() { shares.clear(); }
        SpanSharesScope(const SpanSharesScope&)            = delete;
        SpanSharesScope& operator=(const SpanSharesScope&) = delete;
    };

    // Executor::set_span_progress: `done` of the span's `layers` are queued.
    void count_span(std::uint32_t done, std::uint32_t layers) {
        if (layers == 0) { return; }
        const Clock::time_point now = Clock::now();
        for (const SpanShare& share : span_shares) {
            Request& r              = *share.request;
            const std::uint32_t at  = share.before + std::uint32_t(std::uint64_t(share.tokens) *
                                                                  done / layers);
            count_prefill(r, at > r.reused ? at - r.reused : 0, now);
        }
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

    // The prompt is in (and a branched read's branches): the request takes its first token, from
    // column `column` of logits(rows), and decodes from there.
    void finish_prompt(const std::shared_ptr<Request>& request, std::uint32_t column = 0,
                       std::uint32_t rows = 1) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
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
            RankBinding bind(device, executor.head_rank());
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts.p) +
                                           std::size_t(r.slot) * domain,
                                       0, std::size_t(domain) * sizeof(std::int32_t),
                                       executor.head_stream()));
        }
        r.position         = prompt_n;
        r.decoding         = true;
        r.progress         = Clock::now();
        // The first token's mask began with the request; when it is not done yet, the prompt's
        // last logits wait for it instead of the worker.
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

    // Where the logits that drew a round's tokens are: token i's in column `column + i` of
    // `logits`, drawn for `purpose`. A banned word's hold keeps its token's.
    struct Draws {
        const Tensor* logits = nullptr;
        std::size_t column   = 0;
        std::int32_t purpose = ops::kSamplePurposeDecode;
        std::size_t lead     = 0; // the tokens a round fed ahead of the row's anchor
    };

    // Applies the output policy to a sampled token: publishes what it accepts, then either
    // finishes the request or queues what its next decode step feeds. `logprob` is the token's
    // record when the request asked for logprobs.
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
    // drew it and how many tokens its sequence had read before it; the step after the round keeps
    // the sequence's state there (keep_words_hold), which a speculative round commits to.
    void begin_words_hold(Request& r, std::uint32_t index, bool committed, const Draws& draws) {
        if (draws.logits == nullptr) {
            throw std::logic_error("a banned word's hold began without the logits of its token");
        }
        RankBinding bind(device, instance.executor->head_rank());
        const std::size_t bytes  = vocab_rows * sizeof(__nv_bfloat16);
        const std::size_t stride = static_cast<std::size_t>(draws.logits->ne[0]) *
                                   sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(draws.logits->data) + (draws.column + index) * stride,
            bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.words_fed     = slots[r.slot].fed.size() + (committed ? 0 : draws.lead + 1) + index;
        r.words_purpose = draws.purpose;
        r.words_wanted  = holds_ready;
    }

    // Keeps the sequence's state where a banned word's hold began, in the slot's hold snapshot.
    void keep_words_hold(Request& r) {
        Slot& slot = slots[r.slot];
        if (!r.decoding || !r.words_fed || slot.fed.size() != *r.words_fed) { return; }
        r.words_wanted = false;
        instance.executor->snapshot(r.slot, slot.hold);
        slot.hold_tokens = static_cast<std::uint32_t>(slot.fed.size());
    }

    // Banned words: takes the request back to the state before generated token `words_rewind`,
    // the hold's, and draws that position again from the hold's logits once the grammar's mask,
    // which bans the dropped token there, is ready (next_mask). A speculative round calls it once
    // it has committed the tokens before the hold.
    void complete_words_rewind(Request& r) {
        const std::uint32_t to = *r.words_rewind;
        r.lookup_index.reset();
        r.copy_window = {};
        r.words_rewind.reset();
        auto& executor = *instance.executor;
        Slot& slot     = slots[r.slot];
        if (!r.words_fed || to > r.generated.size() || slot.fed.size() < *r.words_fed) {
            throw std::logic_error("banned-word rewind without the hold it returns to");
        }
        const std::size_t back_to = *r.words_fed;
        RankBinding bind(device, executor.head_rank());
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
                throw std::logic_error("Qwen4-family core kept no state at a banned word's hold");
            }
            executor.restore(r.slot, slot.hold);
            refill(r);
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
        if (!holds_ready || !r.decoding || r.feed.empty()) { return; }
        instance.executor->snapshot(r.slot, slot.hold);
        slot.hold_tokens = static_cast<std::uint32_t>(slot.fed.size());
    }

    // A turn that ended at a stop string whose match began before its last token: the sequence
    // goes back to the state kept where the match began, which the visible text continues.
    // Without one it keeps its live state, which no later prompt continues.
    void rewind_to_hold(Request& r) {
        r.lookup_index.reset();
        r.copy_window = {};
        r.stop_rewind = false;
        Slot& slot    = slots[r.slot];
        if (slot.hold_tokens == 0 || slot.hold_tokens > slot.fed.size()) { return; }
        instance.executor->restore(r.slot, slot.hold);
        refill(r);
        slot.fed.resize(slot.hold_tokens);
        slot.hold_tokens = 0;
    }

    [[nodiscard]] bool active(const std::shared_ptr<Request>& request) const {
        return slots.at(request->slot).request == request;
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
    // was, as a single sampled token is fed whatever the policy decides), or the accepted ones
    // from the token that begins a stop string's match.
    // `committed`: the sequence already holds the state the tokens leave; a speculative round
    // commits after the policy has decided, the tokens Request::commit_tokens names when set;
    // a request the policy ends there finishes after that commit.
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
            instance.executor->mention(tokens.first(accepted));
        }
        const TokenId token = tokens[accepted > 0 ? accepted - 1 : 0];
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
            stats.committed_decode_tokens += decision.accepted_tokens;
        }
        // The match of a stop string began at accepted token `hold`. A sampled token is not read
        // yet; of a speculative round's verified tokens (the anchor, then the accepted ones but
        // the last) the sequence keeps those before it, so its state is where the visible text
        // may end.
        const std::optional<std::uint32_t> hold =
            accepted > 0 && decision.stop_hold_after && *decision.stop_hold_after < accepted
                ? decision.stop_hold_after
                : std::nullopt;
        // A banned word's hold, which takes the hold snapshot first: the state there is kept as a
        // stop string's is, and the sequence then stands where the turn may go back.
        if (!decision.bad_words_hold_alive) {
            r.words_fed.reset();
            r.words_wanted = false;
        }
        const std::optional<std::uint32_t> words = decision.bad_words_hold_after;
        if (words) { begin_words_hold(r, *words, committed, draws); }
        if (!committed) {
            if (words) {
                r.commit_tokens = *words + 1;
            } else if (hold && !r.words_fed) {
                r.commit_tokens = *hold + 1;
            }
        }
        if (decision.bad_words_rewind) {
            // A banned word was completed: the output stands at its hold again.
            r.words_rewind = *decision.bad_words_rewind;
            if (committed) {
                // The draw counted the round's token, which the output did not take.
                if (r.penalties) {
                    RankBinding bind(device, instance.executor->head_rank());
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
            if (decision.stop_cut && !hold) {
                if (committed) {
                    rewind_to_hold(r);
                } else {
                    r.stop_rewind = true;
                }
            }
            finish_committed(request, decision.finish_reason, committed);
            return accepted;
        }
        r.hold_wanted = hold.has_value() && !r.words_fed;
        if (words || r.hold_wanted) {
            r.feed.assign(tokens.begin() + (words ? *words : *hold), tokens.begin() + accepted);
        } else {
            r.feed.assign(1, token);
        }
        if (decision.continuation == ContinuationAction::ApplyTargetControl) {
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

    // The drafts each request of a round of `b` may verify, of `widest` (the drafter's or a
    // lookup's width): every draft, or with round_tokens as
    // many as keep the round's verification within it (with 64 tokens, seven each for eight
    // requests); 0 past that, where the requests decode without drafts. A wider verification
    // copies every missing expert to the GPU, and its drafts cost more than they keep. Several
    // DFlash2 requests with device experts verify a planned width instead (BatchWidthPlanner);
    // where the executor offers none, and in a round with a context lookup, two to four keep their
    // round within round_columns. More than draft_rows requests decode without drafts.
    [[nodiscard]] std::uint32_t round_drafts(std::size_t b, std::uint32_t widest) const {
        if (b > draft_rows) { return 0; }
        // The same cap applies to copies mixed with MTP. With no room beyond the
        // anchors, decode_step takes an ordinary step and keeps the MTP state current.
        if (limit_verification_columns) {
            return models::qwen4_exp::device_mtp_drafts(b, widest, exact_columns);
        }
        if (b == 0) { return widest; }
        if (round_tokens != 0) {
            const auto width = round_tokens / static_cast<std::uint32_t>(b);
            return width > 1 ? std::min(widest, width - 1) : 0;
        }
        const auto width = b > 1 ? round_columns / static_cast<std::uint32_t>(b) : 0;
        return width > 1 ? std::min(widest, width - 1) : widest;
    }

    // Whether the request's next step can be a speculative round: an Engine with drafts, one token
    // to feed, an MTP state that follows the sequence, room for the round in the context, and no
    // switch of sampling parameters pending (a reasoning block that has not closed yet when the
    // request samples its answer differently).
    [[nodiscard]] bool speculates(const Request& r) const {
        // A structured row speculates while its masks are cheap enough for the round to fill its
        // columns during the verification; otherwise it decodes plainly, a mask ahead.
        return drafts > 0 && (!r.constrained || r.mask_cost.speculates()) && r.feed.size() == 1 &&
               instance.executor->can_draft(r.slot) &&
               r.position + drafts + 1 <= max_context &&
               r.output.model_token_budget_remaining(r.budget->remaining()) > 1 &&
               !(r.options.execution.post_thinking_sampling && !r.post_thinking);
    }

    // One row of a speculative round: what its request feeds (its next token, after the tokens of a
    // control span or of a stop string's match), and what may follow it.
    struct RoundRow {
        std::shared_ptr<Request> request;
        bool drafts = false;         // the drafter proposes for the row
        bool late   = false;         // its mask is not waited for: the round keeps its logits
        std::vector<TokenId> lookup; // what followed the same tokens earlier in its sequence

        [[nodiscard]] std::uint32_t lead() const {
            return static_cast<std::uint32_t>(request->feed.size()) - 1U;
        }
    };

    // A context lookup (--lookup-ngram N) for a request whose last N tokens, its next one last,
    // appeared earlier in its sequence: up to `width` of the tokens that followed then, in place
    // of the drafter's guess, which is weakest where the output repeats its input; verification
    // keeps it exact. With `copies_only` a request that is not copying (CopyWindow) proposes none.
    [[nodiscard]] std::vector<TokenId> look_up(Request& r, std::uint32_t width, bool copies_only) {
        std::vector<TokenId>& ledger = slots[r.slot].fed;
        const std::uint32_t room     = std::min(width, max_context - r.position - 1);
        std::vector<TokenId> out(room);
        if (room == 0) { return out; }
        ledger.push_back(r.feed.front());
        auto& cursor = slots[r.slot].lookup_cursor;
        const auto matched =
            runtime::lookup_draft(ledger, lookup_ngram, room, out.data(), cursor, &r.lookup_index);
        auto found =
            r.copy_window.limit(matched, width, ledger.size() - cursor.lag, r.prompt_tokens.size());
        if (copies_only &&
            !runtime::lookup_copies(ledger, cursor, models::qwen4_exp::CopyWindow::kCopied)) {
            found = 0;
        }
        if (found == 0) { r.copy_window = {}; }
        ledger.pop_back();
        out.resize(found);
        return out;
    }

    // One step of every decoding request, in one pass of the model where the requests fit one: a
    // speculative round when any of them has drafts, in which the others run the tokens they feed,
    // else plain steps of up to plain_width tokens, whose experts read their weights once. Returns
    // the tokens the requests that ran fed on average, at least one.
    double decode_step() {
        auto& executor = *instance.executor;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->words_wanted) { keep_words_hold(*slot.request); }
            if (slot.request && slot.request->hold_wanted) { keep_hold(*slot.request); }
        }
        const auto start = Clock::now();
        // Requests whose logits waited for their masks take their tokens first and run in this
        // step with the others.
        std::vector<std::shared_ptr<Request>> deferred;
        for (const Slot& slot : slots) {
            // A copy: finishing or failing the request clears its slot.
            const std::shared_ptr<Request> request = slot.request;
            if (!request || !request->decoding || !request->awaiting_sample) { continue; }
            // Its logits wait for its grammar mask; a cancellation need not.
            if (mask_ready(*request)) {
                if (mask_usable(request)) { deferred.push_back(request); }
            } else if (request->cancelled.load(std::memory_order_acquire)) {
                finish_now(request, FinishReason::Cancelled);
            }
        }
        if (!deferred.empty()) {
            sample_deferred(deferred);
            for (const Slot& slot : slots) {
                if (slot.request && slot.request->words_wanted) { keep_words_hold(*slot.request); }
                if (slot.request && slot.request->hold_wanted) { keep_hold(*slot.request); }
            }
        }
        std::vector<std::shared_ptr<Request>> plain, speculative;
        for (const Slot& slot : slots) {
            const std::shared_ptr<Request>& request = slot.request;
            if (!request || !request->decoding || request->awaiting_sample) { continue; }
            (speculates(*request) ? speculative : plain).push_back(request);
        }
        if (plain.empty() && speculative.empty()) { return 1; }
        std::vector<std::pair<const Request*, std::uint32_t>> fed_from;
        for (const auto* group : {&plain, &speculative}) {
            for (const auto& request : *group) {
                fed_from.emplace_back(request.get(), request->position);
            }
        }
        const std::size_t ran = fed_from.size();
        // The requests a round would hold: all of them where one verification takes every row, else
        // those with drafts, the others in passes of their own.
        const std::size_t joint = round_takes(plain, speculative.size()) ? ran : speculative.size();
        const bool drafts_fit   = round_drafts(joint, drafts) != 0;
        // The decoding requests alone, every one able to draft: a step the batch gate times, plain
        // while plain steps of that many requests commit tokens faster than rounds.
        const std::size_t gated = drafts_fit && plain.empty() && deferred.empty() ? ran : 0;
        if (gated == 1) { batch_gate.lone(speculative.front()->id); }
        const bool drafting = !speculative.empty() && drafts_fit && batch_gate.speculates(gated);
        std::vector<RoundRow> rows;
        std::size_t lookups = 0;
        if (lookup_ngram != 0 && !speculative.empty() && joint <= draft_rows) {
            const std::size_t others  = joint == ran ? feed_columns(plain) : 0;
            const std::uint32_t width = lookup_width(speculative.size(), others);
            const bool copies_only    = joint > 1 && runs_join();
            for (const auto& request : speculative) {
                rows.push_back({.request = request, .drafts = drafting});
                if (width != 0) { rows.back().lookup = look_up(*request, width, copies_only); }
                lookups += !rows.back().lookup.empty();
            }
        } else if (drafting) {
            for (const auto& request : speculative) {
                rows.push_back({.request = request, .drafts = true});
            }
        }
        if (drafting || lookups != 0) {
            if (joint == ran) {
                for (const auto& request : plain) {
                    const bool late = request->constrained && !request->mask_cost.speculates();
                    rows.push_back({.request = request, .late = late});
                }
                plain.clear();
            }
            // The rows sampled in the round come first (speculative_round).
            std::stable_partition(rows.begin(), rows.end(),
                                  [](const RoundRow& row) { return !row.late; });
        } else {
            plain.insert(plain.end(), speculative.begin(), speculative.end());
            rows.clear();
        }
        plain_steps(plain);
        if (!rows.empty()) { speculative_round(rows); }
        const double step_seconds = seconds(start, Clock::now());
        {
            std::lock_guard lock(stats_mutex);
            stats.decode_rounds += 1;
            stats.decode_row_rounds += ran;
            stats.decode_seconds_total += step_seconds;
        }
        std::uint64_t fed = 0;
        for (const auto& [request, position] : fed_from) {
            fed += request->position > position ? request->position - position : 0;
        }
        if (gated != 0 && lookups == 0) {
            batch_gate.observe(gated, static_cast<std::uint32_t>(std::min<std::uint64_t>(fed, UINT32_MAX)),
                               step_seconds);
        }
        return std::max(1.0, double(fed) / double(ran));
    }

    [[nodiscard]] static std::size_t
    feed_columns(std::span<const std::shared_ptr<Request>> requests) {
        std::size_t columns = 0;
        for (const auto& request : requests) { columns += request->feed.size(); }
        return columns;
    }

    // Whether one verification may hold `plain` requests, which feed their tokens without drafts,
    // beside `speculative` ones: as many rows as it takes, and every row's tokens, with a draft for
    // each of the others, within the columns that keep a decode step's bits.
    [[nodiscard]] bool round_takes(std::span<const std::shared_ptr<Request>> plain,
                                   std::size_t speculative) const {
        if (speculative == 0 || plain.size() + speculative > draft_rows) { return false; }
        if (plain.empty()) { return true; }
        // A planned width runs rows of one width from its own graphs.
        if (!instance.executor->batch_widths(speculative).empty()) { return false; }
        const std::size_t widest = runs_join() ? std::size_t(verify_drafts) + 1U : 1U;
        return std::all_of(plain.begin(), plain.end(),
                           [&](const auto& request) { return request->feed.size() <= widest; }) &&
               feed_columns(plain) + 2 * speculative <= joint_columns();
    }

    // Whether a request that feeds several tokens (a control span, a stop string's match) shares a
    // pass with others, and has a decode step's bits alone too, so that its text does not depend on
    // them. Elsewhere it runs alone, as a prompt does.
    [[nodiscard]] bool runs_join() const {
        return exact_columns > std::uint32_t(models::qwen4_exp::kVectorTokens);
    }

    // The columns of a round that holds requests without drafts.
    [[nodiscard]] std::size_t joint_columns() const {
        return std::max(exact_columns, round_tokens);
    }

    // The most drafts a context lookup proposes for a row of a round of `b`, beside `others`
    // columns of requests without drafts: its own width alone, and for several requests what keeps
    // the round within the columns that have a decode step's bits, or where no more than a decode
    // call's have them, what round_drafts keeps.
    [[nodiscard]] std::uint32_t lookup_width(std::size_t b, std::size_t others) const {
        if (b == 1 && others == 0) { return lookup_drafts; }
        if (runs_join()) {
            return std::min(lookup_drafts,
                            static_cast<std::uint32_t>((exact_columns - others) / b) - 1U);
        }
        const std::uint32_t width = round_drafts(b, lookup_drafts);
        return others == 0
                   ? width
                   : std::min(width,
                              static_cast<std::uint32_t>((joint_columns() - others) / b) - 1U);
    }

    // Keeps logits row `row` of `source` for the request until its grammar mask is ready.
    void defer_sample(Request& r, const Tensor& source, std::size_t row, std::int32_t purpose) {
        RankBinding bind(device, instance.executor->head_rank());
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
                                   static_cast<const std::uint8_t*>(source.data) + row * bytes, bytes,
                                   cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = purpose;
    }

    // Samples requests whose kept logits now have their masks.
    void sample_deferred(const std::vector<std::shared_ptr<Request>>& ready) {
        RankBinding bind(device, instance.executor->head_rank());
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

    // Plain steps of the requests, in passes of up to plain_width tokens: each request feeds its
    // next token, or the tokens of a control span or of a stop string's match before it.
    void plain_steps(std::span<const std::shared_ptr<Request>> requests) {
        while (!requests.empty()) {
            std::size_t count = 0, columns = 0;
            while (count < requests.size() &&
                   (count == 0 ||
                    (columns + requests[count]->feed.size() <= plain_width &&
                     (runs_join() || (columns == count && requests[count]->feed.size() == 1))))) {
                columns += requests[count++]->feed.size();
            }
            plain_step(requests.first(count));
            requests = requests.subspan(count);
        }
    }

    // One batched decode step, whose experts read their weights once. A grammar row whose mask is
    // still being computed keeps its logits for later; the step itself does not wait for the mask.
    void plain_step(std::span<const std::shared_ptr<Request>> batch) {
        auto& executor = *instance.executor;
        std::vector<std::uint32_t> sequences, widths;
        std::vector<TokenId> tokens;
        std::vector<std::size_t> last; // each request's logits column
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            widths.push_back(static_cast<std::uint32_t>(request->feed.size()));
            tokens.insert(tokens.end(), request->feed.begin(), request->feed.end());
            last.push_back(tokens.size() - 1);
            // A structured row without its mask yet starts it now, to fill while the step runs.
            if (request->constrained && !request->mask) { schedule_mask(*request); }
        }
        const bool single = tokens.size() == batch.size();
        if (!single && (!runs_join() || tokens.size() > exact_columns)) {
            // A run alone in its pass leaves its last token's logits only, in column 0.
            executor.forward(sequences.front(), tokens, 1);
            NINFER_CUDA_STAGE("decode");
            last.front() = 0;
        } else {
            executor.decode(sequences, tokens,
                            single ? std::span<const std::uint32_t>{} : std::span(widths));
            NINFER_CUDA_STAGE("decode");
        }
        const Tensor logits = executor.logits(static_cast<std::uint32_t>(last.back() + 1));
        std::vector<std::shared_ptr<Request>> now;
        std::vector<std::size_t> columns;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const auto& request = batch[b];
            auto& ledger        = slots[request->slot].fed;
            ledger.insert(ledger.end(), request->feed.begin(), request->feed.end());
            request->position += widths[b];
            if (mask_ready(*request)) {
                now.push_back(request);
                columns.push_back(last[b]);
            } else {
                defer_sample(*request, logits, last[b], ops::kSamplePurposeDecode);
            }
        }
        std::vector<SampleRow> rows;
        for (const auto& request : now) { rows.push_back(sample_row(*request)); }
        // The sampler reads its rows' logits side by side: a row moves down to its own, past rows
        // already read.
        for (std::size_t j = 0; j < now.size(); ++j) {
            if (columns[j] == j) { continue; }
            RankBinding bind(device, executor.head_rank());
            const std::size_t bytes =
                static_cast<std::size_t>(logits.ne[0]) * sizeof(__nv_bfloat16);
            auto* const data = static_cast<std::uint8_t*>(logits.data);
            CUDA_CHECK(cudaMemcpyAsync(data + j * bytes, data + columns[j] * bytes, bytes,
                                       cudaMemcpyDeviceToDevice, executor.head_stream()));
        }
        std::vector<TokenId> sampled(now.size());
        std::vector<runtime::RawTokenLogprob> logprobs(now.size());
        if (!now.empty()) { sample(rows, ops::kSamplePurposeDecode, sampled, logprobs); }
        for (std::size_t b = 0; b < now.size(); ++b) {
            if (drafts > 0) { ++now[b]->speculative.fallback_steps; }
            try {
                if (!mask_usable(now[b])) { continue; }
                accept(now[b], sampled[b], rows[b].logprobs ? &logprobs[b] : nullptr,
                       Draws{.logits = &logits, .column = b});
                next_mask(now[b]);
            } catch (...) { fail(now[b], std::current_exception()); }
        }
    }

    // One round of the rows: the drafter drafts from the anchors of those it proposes for, a
    // context lookup proposed for others, the target verifies every row's anchor and its drafts at
    // once (with the tokens the row feeds ahead of its anchor), the acceptance licenses a run of
    // tokens a row on the device (the accepted drafts and a correction or bonus, sampled as the
    // request samples, so the output follows the target's distribution), the output policy takes
    // what it accepts of the run, and the executor commits the tokens fed up to the last of them.
    // A row without drafts gets the one token a plain step would give it. The late rows, the last
    // ones, keep their logits until their masks are ready, as a plain step's do.
    void speculative_round(std::span<const RoundRow> round) {
        auto& executor        = *instance.executor;
        const std::size_t all = round.size();
        // The rows the round samples: j of `b`, the late ones after them.
        const std::size_t b = static_cast<std::size_t>(std::count_if(
            round.begin(), round.end(), [](const RoundRow& row) { return !row.late; }));
        std::vector<std::shared_ptr<Request>> batch;
        std::vector<std::uint32_t> sequences, leads;
        std::vector<TokenId> anchors;
        std::size_t lookups = 0, drafting = 0, fed_ahead = 0, fixed = 0;
        for (const RoundRow& row : round) {
            batch.push_back(row.request);
            sequences.push_back(row.request->slot);
            anchors.push_back(row.request->feed.back());
            leads.push_back(row.lead());
            lookups += !row.lookup.empty();
            drafting += row.drafts && row.lookup.empty();
            fed_ahead += row.lead();
            fixed += row.request->feed.size() + row.lookup.size();
            // A late row without its mask yet starts it now, to fill while the round runs.
            if (row.late && !row.request->mask) { schedule_mask(*row.request); }
        }
        const auto round_start = Clock::now();
        // With --adaptive-mtp the controller picks a lone request's steps from its draft survival
        // and the round times it has measured; a new request restarts its probe. A round of
        // several requests drafts kAutomaticDraftTokens steps at most, every request verifying
        // its drafts up to the floor: a batch drafts until each of
        // its requests has reached the floor or the round's width, so a wider round runs nearly
        // every step for all of them, and verifying fewer drafts than ran wastes the rest. Under
        // the automatic drafting with a CPU share, round_drafts() bounds the steps.
        const bool adapts   = mtp_controller && all == 1;
        std::uint32_t steps = std::min(
            round_drafts(all, drafts),
            mtp_controller && all > 1 ? SpeculativeOptions::kAutomaticDraftTokens : drafts);
        if (fed_ahead != 0 && drafting != 0) {
            // round_takes left each of them a draft.
            const std::size_t room = joint_columns() - std::min(joint_columns(), fixed);
            steps = std::min(steps, std::max(1U, static_cast<std::uint32_t>(room / drafting)));
        }
        if (adapts) {
            std::vector<const runtime::MtpAdaptiveSignal*> signals;
            std::vector<std::uint32_t> available, room;
            std::uint64_t cohort = 1469598103934665603ULL;
            for (const auto& request : batch) {
                signals.push_back(&request->mtp_signal);
                const auto budget = request->output.model_token_budget_remaining(
                    request->budget->remaining());
                room.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    {static_cast<std::uint64_t>(budget),
                     static_cast<std::uint64_t>(max_context - request->position), 1U << 20})));
                available.push_back(std::min(drafts, room.back() > 0 ? room.back() - 1U : 0U));
                cohort = (cohort ^ (static_cast<std::uint64_t>(request->slot) << 32U |
                                    static_cast<std::uint32_t>(
                                        request->admitted.time_since_epoch().count()))) *
                         1099511628211ULL;
            }
            steps = std::clamp<std::uint32_t>(
                mtp_controller->select(signals, available, room, cohort), 1, drafts);
        }
        // Each row's drafts, at the stride of the widest round: a lookup's are there, the drafter
        // proposes the others'. A lookup proposes up to its own width, whatever the drafter's
        // rounds draft; the drafter drafts for no row when every one has a proposal.
        std::vector<TokenId> all_drafts(b * verify_drafts);
        std::vector<std::uint32_t> draft_extents(b, 0);
        std::vector<char> looked_up(b, 0);
        std::uint32_t mtp_steps = 0;
        for (std::size_t j = 0; j < b; ++j) {
            const std::vector<TokenId>& found = round[j].lookup;
            looked_up[j]                      = !found.empty();
            draft_extents[j] = looked_up[j]      ? static_cast<std::uint32_t>(found.size())
                               : round[j].drafts ? steps
                                                 : 0U;
            std::copy(found.begin(), found.end(),
                      all_drafts.begin() + std::ptrdiff_t(j * verify_drafts));
        }
        const auto batch_widths = executor.batch_widths(all);
        const bool plans        = drafting == all && !batch_widths.empty();
        if (plans) {
            steps = drafts;
            draft_extents.assign(b, steps);
        }
        if (drafting != 0) {
            std::vector<std::uint32_t> mtp_sequences;
            std::vector<TokenId> mtp_anchors;
            // Each row's MTP block draws its drafts with the keys its verification columns draw
            // the target's tokens with (runtime::draft_sampling).
            std::vector<ops::SamplingConfig> mtp_configs;
            std::vector<std::int32_t> mtp_lengths;
            for (std::size_t j = 0; j < b; ++j) {
                if (looked_up[j] || !round[j].drafts) { continue; }
                mtp_sequences.push_back(sequences[j]);
                mtp_anchors.push_back(anchors[j]);
                mtp_configs.push_back(runtime::draft_sampling(*sample_row(*batch[j]).params));
                mtp_lengths.push_back(static_cast<std::int32_t>(batch[j]->position));
            }
            std::vector<TokenId> mtp_drafts(mtp_sequences.size() * drafts);
            std::vector<std::uint32_t> mtp_extents(mtp_sequences.size(), steps);
            mtp_steps = executor.draft(mtp_sequences, mtp_anchors, mtp_drafts, mtp_extents, steps,
                                       mtp_configs, mtp_lengths);
            NINFER_CUDA_STAGE("draft");
            for (std::size_t j = 0, m = 0; j < b; ++j) {
                if (looked_up[j] || !round[j].drafts) { continue; }
                std::copy_n(mtp_drafts.begin() + std::ptrdiff_t(m * drafts), drafts,
                            all_drafts.begin() + std::ptrdiff_t(j * verify_drafts));
                draft_extents[j] = mtp_extents[m++];
            }
        }
        // Each row verifies the drafts its output/thinking budget leaves room for (the correction
        // takes one more token); with --adaptive-mtp the plan keeps the extents worth their rows.
        for (std::size_t j = 0; j < b; ++j) {
            const auto remaining = batch[j]->output.model_token_budget_remaining(
                batch[j]->budget->remaining());
            draft_extents[j] =
                static_cast<std::uint32_t>(std::min<std::size_t>(draft_extents[j], remaining - 1));
        }
        // Block-drafted requests verify one width, the one their drafts' probabilities,
        // what such drafts kept lately and the measured round times favour.
        std::uint32_t planned = 0;
        std::vector<float> predicted(b, 0.0F);
        if (plans) {
            const auto probabilities = executor.draft_probabilities();
            std::vector<std::uint32_t> limits(b), widths;
            std::vector<float> ratios(b);
            for (std::size_t j = 0; j < b; ++j) {
                limits[j] = static_cast<std::uint32_t>(std::min<std::size_t>(
                    drafts, batch[j]->output.model_token_budget_remaining(
                                batch[j]->budget->remaining()) - 1));
                if (b == 1) { limits[j] = std::min(limits[j], draft_extents[j]); }
                ratios[j] = batch[j]->draft_yield.ratio();
            }
            for (const auto& offered : batch_widths) {
                if (b > 1 || offered.width <= std::max(2U, limits.front() + 1U)) {
                    widths.push_back(offered.width);
                }
            }
            planned = width_planner.select(widths, probabilities, limits, ratios);
            for (std::size_t j = 0; j < b; ++j) {
                draft_extents[j] = std::min(planned - 1U, limits[j]);
                predicted[j]     = runtime::BatchWidthPlanner::expected(
                    probabilities.subspan(j * drafts, drafts), draft_extents[j], 1.0F);
            }
        }
        if (adapts) {
            std::vector<const runtime::MtpAdaptiveSignal*> signals;
            for (std::size_t j = 0; j < b; ++j) {
                signals.push_back(looked_up[j] ? nullptr : &batch[j]->mtp_signal);
            }
            const std::vector<std::uint32_t> limits = draft_extents;
            packed_planner.plan(signals, limits, draft_extents);
        }
        const std::size_t k =
            plans ? planned - 1U
                  : std::max<std::size_t>(
                        1, *std::max_element(draft_extents.begin(), draft_extents.end()));
        const std::size_t w = k + 1;
        const auto columns = static_cast<std::int32_t>(w);
        std::vector<TokenId> proposed;
        proposed.reserve(b * k);
        for (std::size_t j = 0; j < b; ++j) {
            proposed.insert(proposed.end(), all_drafts.begin() + std::ptrdiff_t(j * verify_drafts),
                            all_drafts.begin() + std::ptrdiff_t(j * verify_drafts + k));
        }
        // The rows are packed at their own widths, no row verifying columns it cannot take, unless
        // a planned width's graphs run rows of one width. starts[j] is the column of row j's
        // anchor, after the tokens the row feeds ahead of it.
        std::vector<std::uint32_t> widths(all);
        std::vector<std::int32_t> starts(all);
        std::vector<TokenId> tokens;
        for (std::size_t j = 0; j < all; ++j) {
            const std::size_t own = j >= b ? 0 : plans ? k : draft_extents[j];
            const auto& feed      = batch[j]->feed;
            tokens.insert(tokens.end(), feed.begin(), feed.end());
            starts[j] = static_cast<std::int32_t>(tokens.size()) - 1;
            widths[j] = static_cast<std::uint32_t>(feed.size() + own);
            if (own != 0) {
                tokens.insert(tokens.end(), proposed.begin() + std::ptrdiff_t(j * k),
                              proposed.begin() + std::ptrdiff_t(j * k + own));
            }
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
        // A planned width's graphs were timed on the route several sequences' columns take.
        executor.verify(sequences, tokens, widths, !plans);
        NINFER_CUDA_STAGE("verify.target");

        RankBinding bind(device, executor.head_rank());
        const cudaStream_t stream = executor.head_stream();
        std::vector<SampleRow> rows;
        for (std::size_t j = 0; j < b; ++j) { rows.push_back(sample_row(*batch[j])); }
        // The rows' sampling, each column of a structured row masked as its drafts before it leave
        // the grammar. A row whose grammar cannot serve samples unmasked and fails after the round.
        auto* configs = static_cast<ops::SamplingConfig*>(host_spec->data());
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
        // The rows' drafts, live draft counts, the tokens each request fed before the round and the
        // rows' first columns follow their sampling in one copy.
        auto* staged = reinterpret_cast<std::int32_t*>(configs + b);
        std::copy(proposed.begin(), proposed.end(), staged);
        for (std::size_t j = 0; j < b; ++j) {
            staged[b * k + j]       = static_cast<std::int32_t>(draft_extents[j]);
            staged[b * (k + 1) + j] = static_cast<std::int32_t>(batch[j]->position + leads[j]);
            staged[b * (k + 2) + j] = starts[j];
        }
        CUDA_CHECK(cudaMemcpyAsync(spec_inputs.p, configs,
                                   b * (sizeof(ops::SamplingConfig) + (k + 3) * 4),
                                   cudaMemcpyHostToDevice, stream));
        const auto rows_n         = static_cast<std::int32_t>(b);
        const Tensor logits       = executor.logits(static_cast<std::uint32_t>(verified_columns));
        const auto* device_config = static_cast<const ops::SamplingConfig*>(spec_inputs.p);
        auto* const inputs =
            reinterpret_cast<std::int32_t*>(static_cast<ops::SamplingConfig*>(spec_inputs.p) + b);
        auto* const run_words = static_cast<std::int32_t*>(spec_run.p);
        const Tensor drafted(inputs, DType::I32, {static_cast<std::int32_t>(k), rows_n});
        // The tokens' logprob records, from the distributions their columns are drawn from,
        // before the acceptance adds the round's tokens to the penalty counts.
        const bool gather     = std::any_of(rows.begin(), rows.end(),
                                            [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = b * w * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values =
            reinterpret_cast<float*>(host_ids + slots.size() * w * kMaximumTokenLogprobs);
        if (gather) {
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            // Each row's own columns, into its stride of the round's width.
            for (std::size_t j = 0; j < b; ++j) {
                if (!rows[j].logprobs) { continue; }
                const auto own       = static_cast<std::int32_t>(draft_extents[j] + 1);
                const std::size_t at = j * w * kMaximumTokenLogprobs;
                const Tensor row_logits(static_cast<__nv_bfloat16*>(logits.data) +
                                            std::size_t(starts[j]) * std::size_t(logits.ne[0]),
                                        DType::BF16, {logits.ne[0], own, 1});
                const Tensor row_drafts(inputs + j * k, DType::I32, {std::max(own - 1, 1), 1});
                Tensor ids(static_cast<std::int32_t*>(logprob_ids.p) + at, DType::I32,
                           {ops::kLogprobTopK, own, 1});
                Tensor values(static_cast<float*>(logprob_values.p) + at, DType::FP32,
                              {ops::kLogprobTopK, own, 1});
                Tensor lse(static_cast<float*>(logprob_lse.p) + j * w, DType::FP32, {own, 1});
                ops::logprob_topk(row_logits, device_config + j, own > 1 ? &row_drafts : nullptr,
                                  static_cast<std::int32_t>(domain), ids, values, lse, flag,
                                  *sample_workspace, stream);
            }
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
        Tensor extents(inputs + b * k, DType::I32, {rows_n});
        Tensor lengths(inputs + b * (k + 1), DType::I32, {rows_n});
        Tensor round_anchors(spec_anchors.p, DType::I32, {rows_n});
        Tensor licensed(run_words, DType::I32, {columns, rows_n});
        Tensor counts(run_words + b * w, DType::I32, {rows_n});
        Tensor accepted(run_words + b * (w + 1), DType::I32, {rows_n});
        {
            auto scope = sample_workspace->scope();
            const Tensor column_starts(inputs + b * (k + 2), DType::I32, {rows_n});
            ops::speculative_accept_coupled_drafts(
                targets, logits, drafted, extents, lengths, round_anchors, licensed, counts,
                accepted, static_cast<std::int32_t>(domain), device_config, *sample_workspace,
                stream, &column_starts);
        }
        // The late rows' logits stay until their masks are ready.
        for (std::size_t j = b; j < all; ++j) {
            defer_sample(*batch[j], logits, std::size_t(starts[j]), ops::kSamplePurposeDecode);
        }
        auto* host = staged + b * (k + 3);
        CUDA_CHECK(
            cudaMemcpyAsync(host, run_words, b * (w + 2) * 4, cudaMemcpyDeviceToHost, stream));
        // A lone request's next drafts follow on the device, while the host takes the run. After a
        // lookup's round the next one mostly proposes from the context again.
        NINFER_CUDA_STAGE("verify.sample");
        bool chained = false;
        if (all == 1 && drafting == 1 && !adapts) {
            spec_taken->record(stream);
            const ops::SamplingConfig sampler = runtime::draft_sampling(*rows.front().params);
            chained =
                executor.follow(sequences.front(), Tensor(run_words, DType::I32, {columns}), counts,
                                static_cast<std::int32_t>(batch.front()->position), &sampler);
        }
        if (chained) {
            spec_taken->synchronize();
        } else {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
        }
        instance.executor->raise_service_failure();

        // The output policy takes its part of each licensed run; the executor then keeps the tokens
        // fed up to the last one taken.
        std::vector<std::uint32_t> kept(all, 1);
        std::vector<char> failed(all, 0);
        for (std::size_t j = 0; j < b; ++j) {
            const auto& request           = batch[j];
            Request& r                    = *request;
            const std::int32_t licensed_n = host[b * w + j];
            const std::int32_t drafts_n   = host[b * w + b + j];
            const std::int32_t* run       = host + j * w;
            if (licensed_n < 1 || licensed_n > columns) {
                throw std::runtime_error(
                    "Qwen4-family verification returned an invalid licensed run");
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
            if (!looked_up[j] && !round[j].drafts) {
                // A row without drafts takes the token a plain step would give it.
                if (drafts > 0) { ++r.speculative.fallback_steps; }
            } else {
                r.speculative.rounds += 1;
                // The MTP draft chain's steps run for the round; a lookup proposes what it found.
                r.speculative.drafted_tokens += looked_up[j] ? draft_extents[j] : mtp_steps;
                r.speculative.accepted_tokens += std::uint32_t(drafts_n);
            }
            if (looked_up[j]) {
                // Reported with the n-gram proposals: what the context, not the model, proposed.
                ++r.speculative.ngram_rounds;
                r.speculative.ngram_drafted_tokens += draft_extents[j];
                r.speculative.ngram_accepted_tokens += std::uint32_t(drafts_n);
                r.copy_window.observe(draft_extents[j], std::uint32_t(drafts_n));
            } else if (mtp_controller && round[j].drafts) {
                r.mtp_signal.observe(std::min<std::uint32_t>(draft_extents[j], steps),
                                     std::uint32_t(drafts_n));
                ++r.speculative.rounds_per_window[steps - 1];
                if (adapts && mtp_controller->transitioned()) {
                    ++r.speculative.window_transitions;
                }
            }
            if (plans) { r.draft_yield.observe(predicted[j], std::uint32_t(drafts_n)); }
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
                                   Draws{.logits = &logits,
                                         .column = std::size_t(starts[j]),
                                         .lead   = leads[j]});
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
                // The run's tokens are still in the licensed plane, at the row's offset.
                if (counted > 0) {
                    const Tensor ids(run_words + j * w, DType::I32,
                                     {static_cast<std::int32_t>(counted)});
                    Tensor row_counts(static_cast<std::int32_t*>(token_counts.p) +
                                          std::size_t(r.slot) * domain,
                                      DType::I32, {static_cast<std::int32_t>(domain)});
                    ops::increment_token_counts(ids, row_counts, stream);
                }
            }
        }
        // A row whose stop string's match began inside its run keeps the tokens before the match;
        // every row keeps what it fed ahead of its anchor.
        std::vector<std::uint32_t> committed = kept;
        for (std::size_t j = 0; j < all; ++j) {
            if (const auto fewer = std::exchange(batch[j]->commit_tokens, std::nullopt);
                fewer && !failed[j]) {
                committed[j] = std::min(*fewer, kept[j]);
            }
            committed[j] += leads[j];
        }
        executor.commit(sequences, committed);
        NINFER_CUDA_STAGE("commit");
        // The controller measures the rounds it picked of MTP drafts only: a lookup changes the
        // round's width. The plan prices the rows verified, whatever proposed them.
        if (plans) { width_planner.observe(b, planned, seconds(round_start, Clock::now())); }
        if (adapts) {
            const double round_seconds = seconds(round_start, Clock::now());
            if (lookups == 0) {
                mtp_controller->observe_execution(static_cast<std::uint32_t>(b), steps,
                                                  round_seconds);
            }
            packed_planner.observe(static_cast<std::uint32_t>(verified_columns), round_seconds);
        }
        for (std::size_t j = 0; j < all; ++j) {
            Request& r = *batch[j];
            if (failed[j]) { continue; } // its sequence keeps nothing for the context cache
            Slot& slot = slots[r.slot];
            // The verification fed the row's tokens and the drafts; the sequence keeps the first
            // ones.
            const auto first = tokens.begin() + (starts[j] - std::ptrdiff_t(leads[j]));
            slot.fed.insert(slot.fed.end(), first, first + std::ptrdiff_t(committed[j]));
            r.position += committed[j];
            if (j >= b) { continue; } // sampled once its mask is ready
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

    std::vector<float> score(const std::vector<TokenId>& tokens, std::uint32_t first_target) {
        auto& executor        = *instance.executor;
        const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
        if (n < 2 || first_target == 0 || first_target >= n || n > max_context) {
            throw std::invalid_argument("score: invalid token window");
        }
        if (executor.shared_context()) { hold_context(0, n); }
        executor.reset(0);
        executor.set_lora(0, instance.default_lora, instance.default_lora_key);
        if (store.enabled()) { lineages[0] = {}; }
        // Scoring reads the model as a completion runs it, LoopCD-Hidden on.
        executor.set_loop_cd(0, true);
        forget(slots[0]);
        RankBinding bind(device, executor.head_rank());
        std::vector<float> out = score_window(executor, tokens, first_target,
                                              static_cast<std::int32_t>(domain), score_targets,
                                              score_out);
        executor.save_expert_profile();
        return out;
    }
};

Qwen4ExpCore::Submission::Submission(Qwen4ExpCore& owner, std::shared_ptr<Request> request,
                                     std::optional<std::uint32_t> budget) noexcept
    : owner_(&owner), request_(std::move(request)), effective_thinking_budget_(budget) {}

Qwen4ExpCore::Submission::~Submission() {
    if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
}

Qwen4ExpCore::Submission::Submission(Submission&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)),
      effective_thinking_budget_(other.effective_thinking_budget_) {}

Qwen4ExpCore::Submission& Qwen4ExpCore::Submission::operator=(Submission&& other) noexcept {
    if (this != &other) {
        if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
        owner_                     = std::exchange(other.owner_, nullptr);
        request_                   = std::move(other.request_);
        effective_thinking_budget_ = other.effective_thinking_budget_;
    }
    return *this;
}

GenerationResult Qwen4ExpCore::Submission::wait(OutputSink* sink,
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

Qwen4ExpCore::Qwen4ExpCore(Qwen4ExpInstance& instance, DeviceContext& device,
                           const EngineOptions& options)
    : impl_(std::make_unique<Impl>(instance, device, options)) {
    if (options.max_concurrency == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine core bounds are invalid");
    }
}

Qwen4ExpCore::~Qwen4ExpCore() = default;

void Qwen4ExpCore::stop() noexcept {
    {
        std::lock_guard lock(impl_->queue_mutex);
        impl_->stopping = true;
    }
    impl_->queue_cv.notify_all();
}

SessionSlotRecord Qwen4ExpCore::save_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return save_slot_record(*impl_, slot, expected_digest);
    });
}

std::pair<std::uint32_t, std::string> Qwen4ExpCore::restore_slot(std::uint32_t slot,
                                                         std::span<const std::uint8_t> record) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return restore_slot_record(*impl_, slot, record);
    });
}

std::uint32_t Qwen4ExpCore::erase_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return erase_slot_session(*impl_, slot, expected_digest);
    });
}

void Qwen4ExpCore::clear_context_cache() {
    impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv,
                             [&] { runtime::clear_context_cache(*impl_); });
}

std::vector<SlotState> Qwen4ExpCore::slot_states() const {
    std::lock_guard lock(impl_->stats_mutex);
    std::vector<SlotState> states = impl_->session.published;
    states.resize(impl_->slots.size());
    return states;
}

std::shared_ptr<Qwen4ExpCore::Request>
Qwen4ExpCore::make_request(GroupMember& member, std::optional<std::uint32_t>& budget_out) {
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
        const auto prompt_n  = static_cast<std::uint32_t>(request->prompt_tokens.size());
        if (data.has_media() && !impl_->instance.executor->vision()) {
            throw std::invalid_argument("media need an Engine started with Vision");
        }
        for (const auto& item : data.vision_items) {
            for (std::size_t unit = 0; unit < item.token_spans.size(); ++unit) {
                const auto& span = item.token_spans[unit];
                request->media.push_back(MediaMark{.begin = std::uint32_t(span.begin),
                                                   .count = std::uint32_t(span.count),
                                                   .key   = unit_key(item, unit)});
            }
        }
        std::sort(request->media.begin(), request->media.end(),
                  [](const MediaMark& a, const MediaMark& b) { return a.begin < b.begin; });
        request->scores_prompt = options.execution.prompt_logprobs;
        if (request->scores_prompt && (data.has_media() || options.execution.branches)) {
            throw std::invalid_argument("prompt_logprobs scores text prompts without branches");
        }
        // A scored prompt computes every position and leaves nothing in the context cache.
        request->reusable    = options.execution.allow_prefix_reuse && identity.reusable &&
                               !request->scores_prompt;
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
        // The protocol's default boundary (DefaultAutomatic: OpenAI and Anthropic put it where the
        // prompt's last message ends) is where a repeat of the prompt resumes, and the next turn
        // when the template rewrites what follows it. The sequence's anchor moves there: a device
        // snapshot, copied to the host as an image only when another request takes the sequence.
        if (!options.execution.branches) {
            for (const auto& opportunity : data.context_cache.opportunities) {
                const bool only_default =
                    has_shared_candidate_evidence(opportunity.evidence,
                                                  SharedCandidateEvidence::DefaultAutomatic) &&
                    !has_shared_candidate_evidence(
                        opportunity.evidence, SharedCandidateEvidence::ExplicitBoundary |
                                                  SharedCandidateEvidence::RequestedAutomatic |
                                                  SharedCandidateEvidence::EngineStructural);
                if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && only_default &&
                    opportunity.frontier > 0 && opportunity.frontier < request->anchor_at) {
                    request->anchor_at = opportunity.frontier;
                }
            }
        }
        request->disposable = data.tap_hints.disposable;
        // Shared prefixes worth an image of their own: a structural or declared boundary, not one
        // the engine merely observed (the prompt's end, a grid point). A branched read's prompt
        // ends at its declared boundary, the state its branches and the next reads of that state
        // resume from.
        const std::uint32_t shared_end =
            options.execution.branches ? prompt_n + 1 : request->anchor_at;
        for (const auto& opportunity : data.context_cache.opportunities) {
            const bool structural = has_shared_candidate_evidence(
                opportunity.evidence, SharedCandidateEvidence::ExplicitBoundary |
                                          SharedCandidateEvidence::RequestedAutomatic |
                                          SharedCandidateEvidence::EngineStructural);
            const std::uint32_t frontier = opportunity.frontier;
            if (request->reusable &&
                opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && structural &&
                frontier >= Impl::kMinStoredTokens && frontier < shared_end) {
                request->shared_at.push_back(frontier);
            }
        }
        std::sort(request->shared_at.begin(), request->shared_at.end());
        request->shared_at.erase(std::unique(request->shared_at.begin(), request->shared_at.end()),
                                 request->shared_at.end());
        // The checkpoint lies in the last message as the template closes it: with the anchor
        // moved inside that closure, the message before it would count as the last one (in a
        // long system message, a checkpoint and a prompt step more). The moved anchor is a kept
        // state like the shared ones.
        std::vector<std::uint32_t> kept = request->shared_at;
        if (request->anchor_at < closed_at) {
            kept.insert(std::upper_bound(kept.begin(), kept.end(), request->anchor_at),
                        request->anchor_at);
        }
        if (const std::uint32_t at =
                MessageCheckpoint::at(data.tap_hints.hints, closed_at, kept, request->media);
            request->reusable && !options.execution.branches && at >= Impl::kMinStoredTokens &&
            at < request->anchor_at) {
            request->checkpoint_at = at;
            request->shared_at.insert(
                std::upper_bound(request->shared_at.begin(), request->shared_at.end(), at), at);
        }
        if (const auto chunk = impl_->stable_chunk) {
            // Only independent text chunks can populate this cache. A media boundary or a
            // combined prompt/branch pass can split a chunk or compute it at another width.
            request->reusable = request->reusable && request->media.empty() &&
                                !options.execution.branches;
            request->anchor_at = prompt_n;
            auto& cuts = request->shared_at;
            if (!request->reusable) { cuts.clear(); }
            for (auto& cut : cuts) { cut = cut / chunk * chunk; }
            std::erase_if(cuts, [](auto cut) { return cut < Impl::kMinStoredTokens; });
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            request->checkpoint_at = request->checkpoint_at / chunk * chunk;
        }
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

Qwen4ExpCore::Submission Qwen4ExpCore::submit(models::qwen3_5::PreparedPrompt prompt,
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

std::vector<Qwen4ExpCore::Submission> Qwen4ExpCore::submit_group(std::vector<GroupMember> group) {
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

std::vector<float> Qwen4ExpCore::score(models::qwen3_5::PreparedPrompt prompt,
                                       std::uint32_t first_target) {
    const std::vector<TokenId> tokens(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding != 0) {
            throw std::logic_error("score requires an idle Qwen4-family Engine");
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

    const DeviceWaitWatch watched(impl_->device, "Qwen4-family scoring caller");
    impl_->device.bind_to_current_thread();
    return impl_->score(tokens, first_target);
}

MemorySummary Qwen4ExpCore::memory_summary() const {
    const auto& stats  = impl_->instance.model->storage_stats();
    const auto memory  = impl_->instance.executor->memory();
    const auto arena   = [](std::uint64_t bytes) {
        return ArenaMemorySummary{bytes, bytes, bytes};
    };
    // Standalone drafters load beside the target on its first device.
    const auto* drafter                 = impl_->instance.model->dspine();
    const auto* dmtp                    = impl_->instance.model->dmtp();
    const std::uint64_t drafter_weights = dmtp      ? dmtp->backing.stats().device_capacity_bytes
                                          : drafter ? drafter->device_bytes()
                                                    : 0U;
    std::vector<DeviceMemorySummary> devices;
    for (std::size_t r = 0; r < impl_->device.size(); ++r) {
        const auto& rank = memory.ranks.at(r);
        const std::uint64_t rank_weights =
            (r < stats.device_capacity_by_rank.size() ? stats.device_capacity_by_rank[r] : 0) +
            (r == 0 ? drafter_weights : 0U);
        devices.push_back({.device    = impl_->device.rank(r).device,
                           .weights   = arena(rank_weights),
                           .sequence  = arena(rank.state_bytes),
                           .workspace = arena(rank.workspace_bytes),
                           .expert_cache_bytes = rank.expert_cache_bytes});
    }
    MemorySummary out;
    out.device                    = devices.front().device;
    out.max_context               = impl_->max_context;
    out.kv_capacity =
        impl_->instance.executor->shared_context()
            ? impl_->instance.executor->context_pages() * std::uint32_t(kPagedKVPageSize)
            : device_kv_capacity(*impl_);
    out.kv_cache                      = impl_->instance.executor->options().kv_cache;
    out.host_kv_capacity_bytes        = impl_->store.host_budget();
    out.host_cache_refused_bytes      = impl_->host_refused;
    {
        std::lock_guard lock(impl_->stats_mutex);
        out.host_kv_occupied_bytes = impl_->stats.host_kv_occupied_bytes;
    }
    out.weights                   = devices.front().weights;
    out.sequence                  = devices.front().sequence;
    out.workspace                 = devices.front().workspace;
    out.expert_cache_bytes        = memory.expert_cache_bytes;
    out.kv_payload_bytes          = memory.kv_bytes;
    out.runtime_reservation_bytes = memory.state_bytes + memory.workspace_bytes;
    out.available_after_weights_bytes = impl_->instance.free_after_weights;
    out.available_after_startup_bytes = impl_->instance.free_after_startup;
    if (devices.size() > 1) { out.devices = std::move(devices); }
    return out;
}

RuntimeStats Qwen4ExpCore::runtime_stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    return impl_->stats;
}

bool Qwen4ExpCore::is_available() const {
    std::lock_guard lock(impl_->queue_mutex);
    return !impl_->stopping && !impl_->failed;
}

bool Qwen4ExpCore::has_failed() const {
    std::lock_guard lock(impl_->queue_mutex);
    return impl_->failed;
}

} // namespace ninfer::runtime
