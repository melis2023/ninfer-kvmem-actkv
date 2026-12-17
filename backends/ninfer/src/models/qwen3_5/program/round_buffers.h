#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/base.h"
#include "ninfer/model_enums.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen3_5 {

inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 15;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kMtpVerifyMaximumDrafts    = 63;
inline constexpr std::uint32_t kMtpVerifyMaximumWidth     = kMtpVerifyMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashVerifyMaximumDrafts = 63;
inline constexpr std::uint32_t kDFlashVerifyMaximumWidth  = kDFlashVerifyMaximumDrafts + 1;
// The SoloSpec draft block: 32 slots (the anchor plus 31 positions) whose inputs are a top-8
// weighted embedding blend carried from the previous verifier's uncommitted tail.
inline constexpr std::uint32_t kSoloSpecDrafts = 31;
inline constexpr std::uint32_t kSoloSpecWidth  = kSoloSpecDrafts + 1;
inline constexpr std::int32_t kSoloSpecCarryTopK = 8;

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    std::int32_t output_rows     = 0;
    // Rows of a round. A speculative round holds at most kMaximumSpeculativeRows of them; under
    // MTP the wider rounds are ordinary rounds that keep the MTP KV aligned.
    std::uint32_t batch_capacity = 1;
    // Drafts the neural drafter proposes per round.
    std::uint32_t draft_window = 0;
    // Widest verification a decode round may run: an ngram copy round verifies more drafts than
    // the neural drafter proposes. Zero means draft_window.
    std::uint32_t verify_window  = 0;
    SpeculativeBackend backend   = SpeculativeBackend::None;
    bool causal_scoring          = false;
    // The head's logits: FP32 where its format writes the unrounded sums, else BF16.
    DType logits_dtype = DType::BF16;
    // LoopCD-Hidden (TextConfig::loop): its lanes (KV table rows) and a batched prefill's columns;
    // zero lanes without.
    std::uint32_t loop_lanes   = 0;
    std::uint32_t loop_columns = 0;
};

// The MTP gate probes ordinary rounds even for one lane. A masked drafter always uses
// its own frame, and scoring does not decode.
[[nodiscard]] constexpr bool needs_ordinary_frame(SpeculativeBackend backend, bool scoring) noexcept {
    return !scoring && (backend == SpeculativeBackend::None || backend == SpeculativeBackend::Mtp);
}

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per round; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kMaximumConcurrency> logical_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    // The position each sampled token fills (cache position + 1), its decode sampling key: the key
    // speculative verification draws that position with too (speculative_accept_coupled_drafts).
    std::array<std::int32_t, kMaximumConcurrency> sample_positions{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // Under MTP: each row's MTP KV row and a valid column count of one, for the MTP layer's
    // column at the round's position.
    std::array<std::int32_t, kMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> mtp_valid_columns{};
};

struct OrdinaryDecodeEgress {
    std::array<TokenId, kMaximumConcurrency> sampled_tokens{};
};

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
struct MtpDecodeIngress {
    std::array<TokenId, kMaximumSpeculativeRows> anchors{};
    std::array<std::int32_t, kMaximumSpeculativeRows> base_frontiers{};
    std::array<std::int32_t, kMaximumSpeculativeRows> remaining_budgets{};
    std::array<std::int32_t, kMaximumSpeculativeRows> current_extents{};
    std::array<std::int32_t, kMaximumSpeculativeRows> target_valid_columns{};
    std::array<TokenId, kMaximumSpeculativeRows * kMtpVerifyMaximumDrafts> current_drafts{};
    std::array<std::int32_t, kMaximumSpeculativeRows * kMtpVerifyMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumSpeculativeRows> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumSpeculativeRows> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumSpeculativeRows> state_source_slots{};
    std::array<std::int32_t, kMaximumSpeculativeRows> state_destination_slots{};
    std::array<std::int32_t, kMaximumSpeculativeRows> rope_deltas{};
    std::array<ops::SamplingConfig, kMaximumSpeculativeRows> sampling{};
    // Each row's proposal sampler (runtime::draft_sampling of its request's).
    std::array<ops::SamplingConfig, kMaximumSpeculativeRows> draft_sampling{};
    // SoloSpec: each row's lane index, for its persistent carry state.
    std::array<std::int32_t, kMaximumSpeculativeRows> active_lanes{};
};

struct MtpDecodeEgress {
    std::array<TokenId, kMaximumSpeculativeRows * kMtpVerifyMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumSpeculativeRows> licensed_counts{};
    std::array<std::int32_t, kMaximumSpeculativeRows> accepted_drafts{};
    // Step-major: all B rows for proposal step 0, followed by all B rows for step 1, etc.
    // A SoloSpec round does not use these slots, but its 31-draft frame shares this struct.
    std::array<TokenId, kMaximumSpeculativeRows * kMtpVerifyMaximumDrafts> next_drafts{};
    std::array<std::int32_t, kMaximumSpeculativeRows> next_extents{};
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
struct DFlashDecodeIngress {
    std::array<TokenId, kMaximumSpeculativeRows> anchors{};
    std::array<std::int32_t, kMaximumSpeculativeRows> execution_frontiers{};
    std::array<std::int32_t, kMaximumSpeculativeRows> context_frontiers{};
    // The cyclic draft ring is addressed by absolute logical positions; KVMem reselection moves
    // the target's compact coordinates but not these.
    std::array<std::int32_t, kMaximumSpeculativeRows> draft_frontiers{};
    std::array<std::int32_t, kMaximumSpeculativeRows> draft_contexts{};
    // Lowest logical ring position still live after a KVMem reselection; older slots are
    // masked in the draft attention. DFlash2 and DSpine (all-sliding cyclic rings) consume
    // it; a drafter with a full pool reads by row and keeps 0.
    std::array<std::int32_t, kMaximumSpeculativeRows> draft_floors{};
    std::array<std::int32_t, kMaximumSpeculativeRows> proposal_extents{};
    std::array<std::int32_t, kMaximumSpeculativeRows> target_valid_columns{};
    std::array<std::int32_t, kMaximumSpeculativeRows> proposal_valid_columns{};
    // DFlash uses logical positions for its own attention. Target verification carries a separate
    // continuation RoPE position so multimodal rows retain their per-sequence rope_delta.
    std::array<std::int32_t, kMaximumSpeculativeRows * kDFlashVerifyMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumSpeculativeRows> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumSpeculativeRows> dflash_kv_table_rows{};
    std::array<std::int32_t, kMaximumSpeculativeRows> active_lanes{};
    std::array<std::int32_t, kMaximumSpeculativeRows> state_source_slots{};
    std::array<std::int32_t, kMaximumSpeculativeRows> state_destination_slots{};
    std::array<ops::SamplingConfig, kMaximumSpeculativeRows> sampling{};
    // Rows whose proposal is the ngram copy payload below; other rows keep the neural drafter's
    // proposal. Read on the device, so one captured ngram-family graph serves every mixture.
    std::array<std::int32_t, kMaximumSpeculativeRows> copy_rows{};
    // Neural rounds copy only the prefix before ngram_tokens. Keep all controls above it;
    // proposal-only payloads below it preserve the existing vector-aligned offsets. The arrays
    // are column-major per row (row stride = the round's draft width k, <= verify maximum):
    //   ngram_tokens[row * k + step];
    //   candidates/q[row * k * slots + step * slots + slot].
    std::array<TokenId, kMaximumSpeculativeRows * kDFlashVerifyMaximumDrafts> ngram_tokens{};
    std::array<TokenId, kMaximumSpeculativeRows * ops::kSparseSpeculativeCandidates *
                            kDFlashVerifyMaximumDrafts>
        ngram_candidates{};
    std::array<float, kMaximumSpeculativeRows * ops::kSparseSpeculativeCandidates *
                          kDFlashVerifyMaximumDrafts>
        ngram_q{};
};

struct DFlashDecodeEgress {
    std::array<TokenId, kMaximumSpeculativeRows * kDFlashVerifyMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumSpeculativeRows> licensed_counts{};
    std::array<std::int32_t, kMaximumSpeculativeRows> accepted_drafts{};
};

struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
    // Under MTP: the MTP layer's output of the aligning column, which no proposal reads.
    std::optional<TensorRegion> mtp_hidden;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    TensorRegion produced_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion ar_hidden;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion verify_positions;
    std::optional<TensorRegion> candidate_ids;
    std::optional<TensorRegion> proposal_q;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion verify_ids;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
};

struct SoloSpecCarryStateLayout {
    TensorRegion ids;
    TensorRegion weights;
};

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    TensorRegion loop_lane_omega;
    TensorRegion loop_column_rows;
    TensorRegion logprob_ids;
    TensorRegion logprob_values;
    TensorRegion logprob_lse;
    TensorRegion logprob_active;
    TensorRegion readout_ids;
    TensorRegion readout_values;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    std::optional<SoloSpecCarryStateLayout> solospec_carry;
    bool complete = false;
};

struct OrdinaryDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor logical_frontiers;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor sample_positions;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor sampled_tokens;
    Tensor logits;
    Tensor hidden;
    // Under MTP (mtp_hidden.data set): the MTP layer writes each row's KV at the round's position.
    Tensor mtp_kv_table_rows;
    Tensor mtp_valid_columns;
    Tensor mtp_hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
// The rows of a speculative round's frames: at most kMaximumSpeculativeRows.
[[nodiscard]] std::uint32_t speculative_round_rows(const RoundStateSpec& spec) noexcept;
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    Tensor produced_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor logical_frontiers;
    Tensor remaining_budgets;
    Tensor current_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor rope_deltas;
    const ops::SamplingConfig* sampling       = nullptr;
    const ops::SamplingConfig* draft_sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor ar_hidden;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;

    MtpDecodeState() = default;
    // Per-column tensors hold verify_window drafts; proposal tensors hold draft_window.
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity, std::uint32_t draft_window,
                   std::uint32_t verify_window);

    // The same buffers shaped for a round that verifies verify_window drafts, at most the
    // allocated verification width: every per-column tensor is re-viewed contiguous at width
    // verify_window+1, and the host fills the ingress at that stride. Proposal tensors keep the
    // full draft window.
    [[nodiscard]] MtpDecodeState verification_view(std::uint32_t verify_window) const;
};

struct SoloSpecCarryState {
    Tensor ids;
    Tensor weights;
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor draft_frontiers;
    Tensor draft_contexts;
    Tensor draft_floors;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor proposal_valid_columns;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor dflash_kv_table_rows;
    Tensor active_lanes;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor verify_positions;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor verify_ids;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity, std::uint32_t verify_window);
    // The same storage viewed as a dense round of k drafts per row, for every row capacity; the
    // append-context geometry keeps its native width. k equal to the native width is identity.
    [[nodiscard]] DFlashDecodeState narrowed(std::uint32_t k) const;
};

class StructuredRound;

struct RoundState {
    StructuredRound* structured = nullptr;
    std::optional<OrdinaryDecodeState> ordinary;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    // LoopCD-Hidden's weight of each lane, FP32 [lanes] by KV table row (a request writes its own
    // when it starts: zero with thinking off), and I32 [columns], the row of each column of a
    // batched prefill. Empty without LoopCD.
    Tensor loop_lane_omega;
    Tensor loop_column_rows;
    // The logprob records a round gathers when a request asks for them: I32 and FP32
    // [kLogprobTopK, rows] and FP32 [rows], rows covering the widest round's [width, batch]; the
    // gather runs while the I32 [1] flag is nonzero.
    Tensor logprob_ids;
    Tensor logprob_values;
    Tensor logprob_lse;
    Tensor logprob_active;
    // The typed readout of a prefill's first token: I32 [kMaximumReadoutTokens] ids a request
    // named and the FP32 [kMaximumReadoutTokens] log probabilities read for them.
    Tensor readout_ids;
    Tensor readout_values;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<DFlashDecodeState> dflash_decode;
    std::optional<SoloSpecCarryState> solospec_carry;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

} // namespace ninfer::models::qwen3_5
