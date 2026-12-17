// The SoloSpec two-pass round: a LoRA draft block over prefix plus block, then the target's own
// causal verification of the proposal and the carry of the uncommitted tail into the next block.

#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/program_impl.h"
#include "ninfer/ops/lora.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {
namespace {

auto solospec_decode_batch_body(SoloSpecBatchContext& state, std::int32_t batch_size,
                                std::uint32_t round_width,
                                ops::CausalAttentionExecutionEnvelope verify_envelope) {
    return [&state, batch_size, round_width, verify_envelope] {
    if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumSpeculativeRows) ||
        round_width < 2 || round_width > kSoloSpecWidth) {
        throw std::logic_error("SoloSpec decode batch state is incomplete");
    }
    qwen3_5::MtpDecodeState& frame = state.frame;
    const std::int32_t width       = static_cast<std::int32_t>(round_width);
    cudaStream_t stream            = state.execution.device.stream;
    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress,
                               sizeof(qwen3_5::MtpDecodeIngress), cudaMemcpyHostToDevice,
                               stream));

    const auto& config             = state.execution.parameters.model.config().text;
    const std::int32_t hidden_rows = dimension(config.hidden_size);
    const std::int32_t logits_rows = dimension(config.vocab_size);
    for (std::int32_t row = 0; row < batch_size; ++row) {
        const std::int32_t lane = state.host_ingress.active_lanes[row];
        if (lane < 0 || lane >= static_cast<std::int32_t>(state.carry.ids.ne[2])) {
            throw std::logic_error("SoloSpec batch row has an invalid lane");
        }
        const std::int32_t extent = state.host_ingress.current_extents[row];
        Tensor positions =
            frame.target_positions.slice(1, row, 1).view({width});
        Tensor rope_positions = frame.target_rope_positions.slice(1, row, 1).view({width});
        Tensor kv_table_rows  = frame.text_kv_table_rows.slice(0, row, 1);
        Tensor draft_hidden = frame.target_hidden.slice(2, row, 1).view({hidden_rows, width});
        Tensor draft_logits = frame.target_logits.slice(2, row, 1).view({logits_rows, width});
        Tensor drafts       = frame.current_drafts.slice(1, row, 1).view({width - 1});
        Tensor root         = frame.anchors.slice(0, row, 1);
        Tensor base_frontier = frame.base_frontiers.slice(0, row, 1);

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr);
        card.set_stage_runtime(state.execution.stages);
        card.set_expert_runtime(state.execution.experts);
        card.set_steering(state.execution.steering);
        card.set_rope_yarn(state.execution.rope_yarn);
        card.set_fast_prefill_kernel(state.execution.fast_prefill_kernel);
        card.set_memory_statistics(state.execution.memory_statistics);

        const bool carry_mode = state.litetree == nullptr && width == 32;
        Tensor carry_ids, carry_weights;
        if (extent > 0) {
            if (carry_mode) {
                carry_ids = state.carry.ids.slice(2, lane, 1)
                                .slice(0, 0, width)
                                .view({width, kSoloSpecCarryTopK});
                carry_weights = state.carry.weights.slice(2, lane, 1)
                                    .slice(0, 0, width)
                                    .view({width, kSoloSpecCarryTopK});
                if ((state.initialize_carry >> row) & 1U) {
                    Tensor pending = frame.anchors.slice(0, row, 1);
                    ops::solospec_carry_init(pending, carry_ids, carry_weights,
                                             state.mask_token_id, stream);
                }
                card.solospec_draft_batch(
                    carry_ids, carry_weights, positions, rope_positions, kv_table_rows,
                    state.host_ingress.text_kv_table_rows[row], base_frontier, verify_envelope,
                    state.host_ingress.state_source_slots[row], state.scratch_slot_base + lane,
                    draft_hidden, draft_logits);
                ops::solospec_draft_proposals(draft_logits, drafts, state.mask_token_id, stream);
            } else {
                card.solospec_draft_tokens(
                    root, state.mask_token_id, positions, rope_positions, kv_table_rows,
                    state.host_ingress.text_kv_table_rows[row], base_frontier, verify_envelope,
                    state.host_ingress.state_source_slots[row], state.scratch_slot_base + lane,
                    draft_hidden, draft_logits);
                if (state.litetree != nullptr && width == 32) {
                    auto scope = state.execution.work.scope();
                    Tensor ids    = state.execution.work.alloc(DType::I32, {20, 31});
                    Tensor lp     = state.execution.work.alloc(DType::FP32, {20, 31});
                    Tensor scores = state.execution.work.alloc(DType::FP32, {20, 21, 31});
                    Tensor logits31 = draft_logits.slice(1, 1, 31);
                    Tensor hidden31 = draft_hidden.slice(1, 1, 31);
                    ops::litetree_topk(logits31, ids, lp, 31, state.mask_token_id, stream);
                    ops::litetree_scores(*state.litetree, hidden31, ids, lp, root,
                                         state.execution.work, scores, stream);
                    ops::litetree_chain(scores, ids, drafts, stream);
                } else {
                    ops::solospec_draft_proposals(draft_logits, drafts, state.mask_token_id,
                                                  stream);
                }
            }
        }

        // The target verifies the anchor and the proposals with the adapter disabled.
        Tensor anchors         = frame.anchors.slice(0, row, 1);
        Tensor base_frontiers  = frame.base_frontiers.slice(0, row, 1);
        Tensor current_extents = frame.current_extents.slice(0, row, 1);
        Tensor verify_ids      = frame.verify_ids.slice(1, row, 1);
        Tensor target_pos      = frame.target_positions.slice(1, row, 1);
        Tensor drafts_2d       = frame.current_drafts.slice(1, row, 1);
        ops::speculative_prepare_verify_inputs(anchors, drafts_2d, base_frontiers,
                                               current_extents, verify_ids, target_pos, stream);

        target_verify_accept(
            state.execution, state.continuation_hidden_store, card,
            TargetVerifyFrameView{
                .ids                     = verify_ids,
                .cache_positions         = target_pos,
                .rope_positions          = frame.target_rope_positions.slice(1, row, 1),
                .valid_columns           = frame.target_valid_columns.slice(0, row, 1),
                .kv_table_rows           = frame.text_kv_table_rows.slice(0, row, 1),
                .state_source_slots      = frame.state_source_slots.slice(0, row, 1),
                .state_destination_slots = frame.state_destination_slots.slice(0, row, 1),
                .target_hidden           = frame.target_hidden.slice(2, row, 1),
                .target_logits           = frame.target_logits.slice(2, row, 1),
                .target_tokens           = frame.target_argmax.slice(1, row, 1),
                .drafts                  = drafts_2d,
                .current_extents         = current_extents,
                .candidate_ids           = Tensor{},
                .proposal_q              = Tensor{},
                .frontiers               = base_frontiers,
                .anchors                 = anchors,
                .licensed_tokens         = frame.licensed_tokens.slice(1, row, 1),
                .licensed_counts         = frame.licensed_counts.slice(0, row, 1),
                .accepted_drafts         = frame.accepted_drafts.slice(0, row, 1),
                .selected_hidden = frame.target_continuation_hidden.slice(1, row, 1),
                .replay_records  = state.execution.replay_records,
                .sampling        = frame.sampling + row,
            },
            verify_envelope);

        if (carry_mode) {
            // Shift the verifier's uncommitted tail into the next block's carry.
            Tensor verifier_logits =
                frame.target_logits.slice(2, row, 1).view({logits_rows, width});
            ops::solospec_carry_update(verifier_logits, frame.licensed_counts.slice(0, row, 1),
                                       anchors, carry_ids, carry_weights, state.mask_token_id,
                                       stream);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data,
                               sizeof(qwen3_5::MtpDecodeEgress), cudaMemcpyDeviceToHost, stream));
    };
}

} // namespace

void capture_solospec_decode_batch(SoloSpecBatchContext& state, std::int32_t batch_size,
                                   std::uint32_t round_width,
                                   ops::CausalAttentionExecutionEnvelope verify_envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = solospec_decode_batch_body(state, batch_size, round_width, verify_envelope);
    capture_graph(state, definition, body);
}

void solospec_decode_batch(SoloSpecBatchContext& state, std::int32_t batch_size,
                           std::uint32_t round_width,
                           ops::CausalAttentionExecutionEnvelope verify_envelope,
                           DecodeGraphExecutable* executable) {
    auto body = solospec_decode_batch_body(state, batch_size, round_width, verify_envelope);
    run_prepared(state, executable, body);
}

} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {
namespace {

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

std::int32_t ProgramImpl::solo_scratch_slot(std::uint32_t lane) const noexcept {
    return state_images->slot_count() - static_cast<std::int32_t>(stop_hold_slots_) -
           static_cast<std::int32_t>(solo_scratch_slots_) + static_cast<std::int32_t>(lane);
}

runtime::BatchedGeneratedRound
ProgramImpl::decode_solospec_batch(std::span<const std::uint32_t> lanes,
                                   std::span<const runtime::RoundBudget> budgets,
                                   runtime::ExecutionTiming* failed_timing) {
    using Clock = std::chrono::steady_clock;
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::SoloSpec || !io.mtp_decode ||
        !io.solospec_carry || !mtp_host || !mtp_host_ingress || !mtp_host_egress) {
        throw std::logic_error("SoloSpec batch execution requires the SoloSpec frame");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size() ||
        lanes.size() > kMaximumSpeculativeRows) {
        throw std::invalid_argument("SoloSpec batch membership is invalid");
    }

    std::uint32_t minimum_room = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t minimum_extent = kSoloSpecDrafts;
    std::uint32_t maximum_frontier = 0;
    const std::uint32_t attention_capacity =
        kvmem_window_tokens ? kvmem_window_tokens : capacity;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("SoloSpec batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.prefix_identity.size() != sequence.ledger_frontier ||
            sequence.prefix_digests.size() != sequence.ledger_frontier) {
            throw std::logic_error("SoloSpec batch row is not decode-ready");
        }
        if (request.grammar) {
            throw std::invalid_argument("SoloSpec does not take structured grammars yet");
        }
        const std::uint32_t frontier = sequence.execution_frontier;
        const std::uint32_t compact  = compact_position(sequence, frontier);
        maximum_frontier = std::max(maximum_frontier, compact);
        const std::uint32_t logical_room  = capacity - frontier;
        const std::uint32_t physical_room = attention_capacity - compact;
        minimum_room = std::min(minimum_room, std::min(logical_room, physical_room));
        const std::uint32_t remaining = budgets[row].generated_tokens_remaining;
        minimum_extent =
            std::min(minimum_extent, remaining > 0 ? remaining - 1U : 0U);
    }
    if (minimum_room == 0) {
        throw std::runtime_error("SoloSpec has no context room to verify");
    }
    const std::uint32_t frame_width =
        std::min<std::uint32_t>(kSoloSpecWidth, minimum_room);
    const std::uint32_t width       = std::max<std::uint32_t>(2U, frame_width);
    const std::uint32_t view_window = width - 1U;
    const std::uint32_t extent =
        std::min({minimum_extent, width - 1U,
                  minimum_room > 1U ? minimum_room - 1U : 0U});

    const auto started = Clock::now();
    try {
        *mtp_host_ingress             = {};
        std::uint32_t initialize_carry = 0;
        bool logprobs                  = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane        = lanes[row];
            SequenceState& sequence         = active_sequence(lane);
            RequestControl& request         = requests[lane];
            const std::uint32_t frontier    = sequence.execution_frontier;
            const std::uint32_t compact     = compact_position(sequence, frontier);
            mtp_host_ingress->anchors[row]  = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] =
                checked_i32(compact, "SoloSpec batch cache frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining,
                            "SoloSpec batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            for (std::uint32_t j = 0; j < view_window; ++j) {
                mtp_host_ingress->current_drafts[row * view_window + j] = sequence.ledger.back();
            }
            for (std::uint32_t j = 0; j < width; ++j) {
                const std::uint32_t position = frontier + std::min(j, extent);
                mtp_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "SoloSpec batch RoPE position") + sequence.rope_delta;
            }
            mtp_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors = state_selectors(sequence);
            mtp_host_ingress->state_source_slots[row]      = selectors.source;
            mtp_host_ingress->state_destination_slots[row] = selectors.destination;
            mtp_host_ingress->rope_deltas[row] =
                static_cast<std::int32_t>(sequence.rope_delta) +
                static_cast<std::int32_t>(sequence.window.removed_tokens);
            mtp_host_ingress->sampling[row]     = request.sampling_host;
            mtp_host_ingress->active_lanes[row] = static_cast<std::int32_t>(lane);
            logprobs = logprobs || request.logprobs;
            ensure_sequence_kv_mapped(
                sequence, std::min(capacity, frontier + (extent == 0 ? 1U : width)), 0);
            const bool carry_valid =
                solospec_carry_valid_[lane] &&
                solospec_carry_frontier_[lane] == frontier &&
                solospec_carry_pending_[lane] == sequence.ledger.back();
            if (!carry_valid) { initialize_carry |= 1U << row; }
        }
        if (logprobs && lanes.size() != 1) {
            throw std::invalid_argument("SoloSpec logprobs support one row a round");
        }
        arm_logprobs(logprobs);

        qwen3_5::MtpDecodeState frame = io.mtp_decode->verification_view(view_window);
        const std::uint32_t visible =
            std::min<std::uint32_t>(attention_capacity, maximum_frontier + width);
        ops::CausalAttentionExecutionEnvelope envelope{
            .min_visible_keys = 1, .max_visible_keys = visible, .wide_verification = true};
        DecodeGraphExecutable* executable = nullptr;
        if (use_cuda_graph && parameters.model.litetree() != nullptr &&
            width == kSoloSpecWidth && extent == kSoloSpecDrafts && !logprobs &&
            !solospec_graphs.profiles.empty()) {
            bool eligible = maximum_frontier + width <= attention_capacity;
            for (std::size_t row = 0; eligible && row < lanes.size(); ++row) {
                eligible = mtp_host_ingress->active_lanes[row] == static_cast<std::int32_t>(row) &&
                           mtp_host_ingress->text_kv_table_rows[row] ==
                               static_cast<std::int32_t>(row) &&
                           mtp_host_ingress->state_source_slots[row] ==
                               static_cast<std::int32_t>(row) &&
                           mtp_host_ingress->state_destination_slots[row] ==
                               static_cast<std::int32_t>(row);
            }
            if (eligible) {
                const auto profile = std::find_if(
                    solospec_graphs.profiles.begin(), solospec_graphs.profiles.end(),
                    [&](const DecodeGraphProfile& candidate) {
                        return candidate.batch_size == lanes.size() &&
                               candidate.verify_window == 0 &&
                               candidate.min_execution_frontier <= maximum_frontier &&
                               maximum_frontier <= candidate.max_execution_frontier;
                    });
                if (profile != solospec_graphs.profiles.end()) {
                    const auto topology = std::find_if(
                        solospec_graphs.topologies.begin(), solospec_graphs.topologies.end(),
                        [&](const DecodeGraphTopology& candidate) {
                            return candidate.topology_class == profile->topology_class;
                        });
                    if (topology != solospec_graphs.topologies.end()) {
                        const std::size_t index =
                            static_cast<std::size_t>(profile - solospec_graphs.profiles.begin());
                        if (topology->installed_profile != index) {
                            topology->executable.update(profile->definition);
                            topology->installed_profile = index;
                        }
                        executable = &topology->executable;
                        envelope   = {.min_visible_keys = 1,
                                      .max_visible_keys = std::min<std::uint32_t>(
                                          attention_capacity,
                                          profile->max_execution_frontier + width),
                                      .wide_verification = true};
                    }
                }
            }
        }
        execution::SoloSpecBatchContext schedule_state{
            {device, parameters, work, state_images->linear(0),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, stage_runtime.get(), rope_yarn, fast_prefill_kernel,
             mtp_attention_window, experts.get(), steering.get()},
            decoder->text_kv,
            frame,
            *io.solospec_carry,
            *mtp_host_ingress,
            *mtp_host_egress,
            state_images->continuation_hidden_store(),
            solospec_mask_token_id_,
            solo_scratch_slot(0),
            initialize_carry,
            parameters.model.litetree()};
        schedule_state.execution.memory_statistics =
            memory_candidate_statistics ? &*memory_candidate_statistics : nullptr;

        mark_workspace_usage(workspace_plan.mtp_round);
        execution::solospec_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                         width, envelope, executable);
        if (logprobs) { fetch_logprobs(static_cast<std::int32_t>(width)); }
        timing.begin_wait();
        device.synchronize();
        observe_masks(lanes);
        timing.end_wait();
        read_memory_candidates();

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane  = lanes[row];
            SequenceState& sequence   = active_sequence(lane);
            RequestControl& request   = requests[lane];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            if (count_i <= 0 ||
                count_i > static_cast<std::int32_t>(std::min<std::uint32_t>(width, extent + 1U)) ||
                accepted_i < 0 || accepted_i + 1 != count_i ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("SoloSpec batch returned invalid row metadata");
            }
            const std::span<TokenId> row_tokens(
                mtp_host_egress->licensed_tokens.data() + row * width,
                static_cast<std::size_t>(count_i));
            if (!license_tokens(row_tokens)) { numerical_faults[row] = true; }
            for (std::size_t c = 0; request.logprobs && c < row_tokens.size(); ++c) {
                round_logprobs[row * width + c] =
                    fetched_logprob(static_cast<std::int32_t>(c), row_tokens[c]);
            }
            if (extent == 0) {
                request.speculative_stats.fallback_steps += 1;
            } else {
                request.speculative_stats.rounds += 1;
                request.speculative_stats.drafted_tokens += extent;
                request.speculative_stats.accepted_tokens +=
                    static_cast<std::uint32_t>(accepted_i);
                for (std::int32_t i = 0; i < accepted_i; ++i) {
                    request.speculative_stats
                        .accepted_per_position[static_cast<std::size_t>(i)] += 1;
                }
            }
            request.pending = PendingCandidate{
                .kind          = PendingKind::Speculative,
                .base_E        = base_E,
                .base_S        = base_S,
                .prompt_tokens = 0,
                .produced      = static_cast<std::uint32_t>(count_i),
                .record_width  = width,
            };
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
            if (extent > 0) {
                solospec_carry_valid_[lane]    = true;
                solospec_carry_frontier_[lane] = base_E + static_cast<std::uint32_t>(count_i);
                solospec_carry_pending_[lane] =
                    mtp_host_egress->licensed_tokens[row * width + count_i - 1];
            } else {
                solospec_carry_valid_[lane] = false;
            }
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .logprobs   = logprobs ? std::span<const runtime::RawTokenLogprob>(
                                         round_logprobs.data(), lanes.size() * width)
                                   : std::span<const runtime::RawTokenLogprob>{},
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

} // namespace ninfer::models::qwen3_5::detail
