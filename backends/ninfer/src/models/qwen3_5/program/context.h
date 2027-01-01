#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/litetree.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention_envelope.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/execution/memory_statistics.h"
#include "models/qwen3_5/execution/stage_runtime.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/weight_read_ahead.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace ninfer::models { class WeightReadAhead; }

namespace ninfer::models::qwen3_5::execution {

using qwen3_5::PreparedPromptData;
using detail::DFlashPersistentState;
using qwen3_5::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const execution::Parameters& parameters;
    WorkspaceArena& work;
    LinearAttentionStatePool& linear_attention;
    const GdnReplayRecords* replay_records;
    qwen3_5::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    // Null on one device; see StageRuntime.
    StageRuntime* stages = nullptr;
    ops::RopeYarn rope_yarn;
    bool fast_prefill_kernel = false;
    MtpAttentionWindow mtp_attention_window;
    NativeExpertRuntime* experts = nullptr;
    // Null without LoRA adapters or control vectors.
    const SteeringView* steering = nullptr;
    // Null unless an ordinary decode pass reads its experts ahead (ExpertReadAhead).
    ExpertReadAhead* read_ahead = nullptr;
    // Null unless a narrow decode or verification pass reads its weights ahead (WeightReadAhead).
    WeightReadAhead* weight_ahead = nullptr;
    // KVMem score/selection taps; null runs the chunk without them.
    const MemoryStatistics* memory_statistics = nullptr;
};

// The round's logprob gather outputs for a [width, batch] round: I32 and FP32 [kLogprobTopK,
// width, batch] and FP32 [width, batch], with the flag that enables the gather.
struct LogprobGather {
    Tensor ids;
    Tensor values;
    Tensor lse;
    Tensor active;
};

[[nodiscard]] LogprobGather logprob_gather(const qwen3_5::RoundState& io, std::int32_t width,
                                           std::int32_t batch);

// Gathers the sampler's distribution of logits [physical_rows, width, batch] (verification column
// c reads the penalty overlay drafts[0..c), so drafts is [width-1, batch] when width > 1). A
// device no-op unless a request in the round asked for logprobs.
void gather_logprobs(ExecutionCore& execution, const Tensor& logits,
                     const ops::SamplingConfig* sampling, const Tensor* drafts);

struct PrefillContext {
    ExecutionCore execution;
    qwen3_5::PagedKVCacheView text_kv;
    qwen3_5::PagedKVCacheView mtp_kv;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot                          = 0;
    std::int32_t state_destination_slot                     = 0;
    std::uint32_t mtp_proposal_extent                       = 0;
    // The masked draft's KV execution row for this chunk. The DFlash feature sink binds it with
    // state_destination_slot at every chunk, because a checkpoint may fork the destination slot
    // between chunks of one step and decode rounds rewrite the shared frame controls.
    std::int32_t dflash_kv_table_row = 0;
    // Takes the per-model-layer events of a Host restore still landing, which the chunk's first
    // pass over the layer stack waits on; empty once taken or landed. The events are a view into
    // the landing batch, which the cache's next poll() frees, so each chunk function calls this
    // immediately before its pass and nothing outside the chunk call can hold the view.
    std::function<std::span<const cudaEvent_t>()> take_layer_ready;
    std::uint32_t cache_position_shift = 0;
    // The typed readout's token count: the first generated token's logits are read at
    // io.readout_ids[0..readout_count) into io.readout_values; zero reads nothing.
    std::int32_t readout_count = 0;
    // False runs the chunk without the drafter's prompt work (MTP KV, DFlash features), past a
    // request's drafter frontier.
    bool drafter = true;
    // Enqueues the first token's copies to the host as soon as a text chunk samples it; the chunk
    // then returns without waiting for the drafter's work behind them. Empty waits for everything.
    std::function<void()> first_token;
    // Exact prefix-cache taps inside a prefill chunk (TextContext::set_gdn_taps).
    std::span<const GdnTap> gdn_taps;
    // The caller reads no prefill_hidden column of a chunk that ends before the prompt and samples
    // nothing, so such a chunk may run its last layer as K/V only
    // (TextContext::set_last_layer_kv_only).
    bool last_layer_kv_only = false;
    // The lane's MTP proposal sampler (runtime::draft_sampling of `sampling`), or null for argmax
    // proposals.
    const ops::SamplingConfig* draft_sampling = nullptr;
    // Across pipeline stages: lets the call run chunk after chunk, overlapping the stages
    // (TextContext::set_prompt_proceed). Empty runs one chunk.
    PromptProceed proceed;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    qwen3_5::OrdinaryDecodeState& frame;
    const qwen3_5::OrdinaryDecodeIngress& host_ingress;
    qwen3_5::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // Under MTP: its cache, where the MTP layer writes each row's KV at the round's position.
    const qwen3_5::PagedKVCache* mtp_cache = nullptr;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache& mtp_cache;
    qwen3_5::MtpDecodeState& frame;
    const qwen3_5::MtpDecodeIngress& host_ingress;
    qwen3_5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // --gumbel-sampling: each row's proposals are draws under frame.draft_sampling at the keys of
    // the verification columns they fill; otherwise every proposal is the drafter's argmax.
    bool sampled_drafts = false;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_5::DFlashDecodeState& frame;
    const qwen3_5::DFlashDecodeIngress& host_ingress;
    qwen3_5::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    bool ngram                           = false;
    std::uint32_t neural_proposal_drafts = 0;
};

struct SoloSpecBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    qwen3_5::MtpDecodeState& frame;
    qwen3_5::SoloSpecCarryState& carry;
    const qwen3_5::MtpDecodeIngress& host_ingress;
    qwen3_5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::int32_t mask_token_id     = 0;
    // The draft pass's Linear Attention scratch slot for lane 0; lane l uses base + l.
    std::int32_t scratch_slot_base = 0;
    // Bit r: batch row r's carry must be initialized from its pending anchor this round.
    std::uint32_t initialize_carry = 0;
    // The adapter's LiteTree head, or null when the adapter has no runtime tree.
    const ops::LiteTreeWeights* litetree = nullptr;
};

void solospec_decode_batch(SoloSpecBatchContext& state, std::int32_t batch_size,
                           std::uint32_t round_width,
                           ops::CausalAttentionExecutionEnvelope verify_envelope,
                           DecodeGraphExecutable* executable = nullptr);
void capture_solospec_decode_batch(SoloSpecBatchContext& state, std::int32_t batch_size,
                                   std::uint32_t round_width,
                                   ops::CausalAttentionExecutionEnvelope verify_envelope,
                                   DecodeGraphDefinition& definition);

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    DFlashFeatureSink* feature_sink        = nullptr;
};

// `draft_sampling` is the lane's proposal sampler (TextContext::set_proposal_sampling), or null.
void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling,
                         const ops::SamplingConfig* draft_sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::CausalAttentionExecutionEnvelope envelope);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched. The
// round verifies up to verify_window drafts (the frame is shaped for that width) and proposes
// draft_window for the next round.
void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size,
                              std::uint32_t verify_window, std::uint32_t draft_window,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t verify_window,
                      std::uint32_t draft_window, MtpCausalAttentionEnvelopes envelopes,
                      DecodeGraphExecutable* executable);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable);

} // namespace ninfer::models::qwen3_5::execution
