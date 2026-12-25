#include "runtime/contract/lookup_draft.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/execution/linear.h"
#include "core/device.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

DFlashFeatureSink make_dflash_prefill_sink(PrefillContext& state) {
    if (!state.execution.io.dflash_decode) {
        throw std::logic_error("DFlash prefill controls are unavailable");
    }
    return dflash_feature_sink(
        state, [&state](const Tensor& features, const Tensor& positions, bool rewrite_checkpoint) {
            auto& frame  = *state.execution.io.dflash_decode;
            Tensor count = frame.append_counts.slice(0, 0, 1);
            Tensor lane  = frame.state_destination_slots.slice(0, 0, 1);
            Tensor row   = frame.dflash_kv_table_rows.slice(0, 0, 1);
            // Target execution and draft append use the same chunk bindings: decode rounds and
            // other lanes' prefills rewrite frame row 0 between steps, and a checkpoint may fork
            // the destination slot between chunks of one step.
            ops::set_i32_scalar(count, features.ne[1], state.execution.device.stream);
            ops::set_i32_scalar(lane, state.state_destination_slot, state.execution.device.stream);
            ops::set_i32_scalar(row, state.dflash_kv_table_row, state.execution.device.stream);
            const auto exact = static_cast<std::uint32_t>(features.ne[1]);
            dflash_append_context(state, features, positions, count, lane, row, {exact, exact});
            (void)rewrite_checkpoint;
        });
}

} // namespace

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling,
                         const ops::SamplingConfig* draft_sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent) {
    card.set_sampling(sampling);
    card.set_proposal_sampling(draft_sampling);
    card.set_linear_state_slots(state_source_slot, state_destination_slot);
    card.set_gdn_state_action(GdnStateAction::UpdateInPlace, nullptr);
    card.set_mtp_proposal_extent(mtp_proposal_extent);
    card.set_fast_prefill_kernel(execution.fast_prefill_kernel);
    card.set_memory_statistics(execution.memory_statistics);
    if (execution.proposal_head == ProposalHead::Full) {
        card.set_proposal_head(nullptr, nullptr, 0);
        return;
    }
    if (card.proposal_head() == nullptr || card.proposal_head_n() <= 0) {
        throw std::runtime_error("optimized proposal head is unavailable");
    }
}

LogprobGather logprob_gather(const qwen3_5::RoundState& io, std::int32_t width,
                             std::int32_t batch) {
    const std::int32_t rows = width * batch;
    return LogprobGather{
        .ids    = io.logprob_ids.slice(1, 0, rows).view({ops::kLogprobTopK, width, batch}),
        .values = io.logprob_values.slice(1, 0, rows).view({ops::kLogprobTopK, width, batch}),
        .lse    = io.logprob_lse.slice(0, 0, rows).view({width, batch}),
        .active = io.logprob_active,
    };
}

void gather_logprobs(ExecutionCore& execution, const Tensor& logits,
                     const ops::SamplingConfig* sampling, const Tensor* drafts) {
    LogprobGather gather = logprob_gather(execution.io, logits.ne[1], logits.ne[2]);
    ops::logprob_topk(logits, sampling, drafts,
                      dimension(execution.parameters.model.resources().public_token_count),
                      gather.ids, gather.values, gather.lse, gather.active, execution.work,
                      execution.device.stream);
}

PrefillChunkResult prefill_text_chunk(PrefillContext& state, std::span<const TokenId> ids,
                                      std::uint32_t nominal_length,
                                      std::optional<std::uint32_t> split_frontier,
                                      bool finalize_at_end) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base,
                     state.drafter ? state.mtp_kv : qwen3_5::PagedKVCacheView{},
                     &state.text_cache, state.drafter ? state.mtp_cache : nullptr);
    card.set_stage_runtime(state.execution.stages);
    card.set_expert_runtime(state.execution.experts);
    card.set_steering(state.execution.steering);
    card.set_rope_yarn(state.execution.rope_yarn);
    card.set_mtp_attention_window(state.execution.mtp_attention_window);
    configure_text_card(card, state.execution, state.sampling, state.draft_sampling,
                        state.state_source_slot, state.state_destination_slot,
                        state.mtp_proposal_extent);
    card.set_readout(state.readout_count);
    card.set_cache_position_shift(state.cache_position_shift);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_gdn_taps(state.gdn_taps);
    card.set_last_layer_kv_only(state.last_layer_kv_only);
    if (state.take_layer_ready) { card.set_layer_ready(state.take_layer_ready()); }
    if (state.proceed) { card.set_prompt_proceed(state.proceed); }
    if (state.first_token) { card.set_first_token_hook(state.first_token); }
    const std::span<const int> prompt(ids.data(), ids.size());
    if (state.dflash != nullptr && state.drafter) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                                  sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end);
}

PrefillChunkResult prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                                            VisionPrefillSession& vision,
                                            std::uint32_t nominal_length,
                                            std::optional<std::uint32_t> split_frontier,
                                            bool finalize_at_end) {
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base,
                     state.drafter ? state.mtp_kv : qwen3_5::PagedKVCacheView{},
                     &state.text_cache, state.drafter ? state.mtp_cache : nullptr);
    card.set_stage_runtime(state.execution.stages);
    card.set_expert_runtime(state.execution.experts);
    card.set_steering(state.execution.steering);
    card.set_rope_yarn(state.execution.rope_yarn);
    card.set_mtp_attention_window(state.execution.mtp_attention_window);
    configure_text_card(card, state.execution, state.sampling, state.draft_sampling,
                        state.state_source_slot, state.state_destination_slot,
                        state.mtp_proposal_extent);
    card.set_readout(state.readout_count);
    card.set_cache_position_shift(state.cache_position_shift);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_last_layer_kv_only(state.last_layer_kv_only);
    if (state.take_layer_ready) { card.set_layer_ready(state.take_layer_ready()); }
    if (state.proceed) { card.set_prompt_proceed(state.proceed); }
    if (state.dflash != nullptr && state.drafter) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision,
                                  finalize_at_end, sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision, finalize_at_end);
}

void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge) {
    if (!state.mtp_kv.valid() || bridge.previous_hidden == nullptr || state.text_kv_base == 0 ||
        bridge.position < 0 ||
        static_cast<std::uint32_t>(bridge.position) + 1 != state.text_kv_base) {
        throw std::logic_error("multimodal MTP bridge does not match the reusable frontier");
    }

    Tensor bridge_token = state.execution.io.mtp->target_input_ids.slice(0, 0, 1);
    const TokenId token = prompt.token_ids[state.text_kv_base];
    CUDA_CHECK(cudaMemcpyAsync(bridge_token.data, &token, sizeof(token), cudaMemcpyHostToDevice,
                               state.execution.device.stream));

    Tensor visual_embedding;
    const Tensor* composed_embedding = nullptr;
    if (prompt.token_types[state.text_kv_base] != 0) {
        const VisionChunk chunk = vision.prepare_chunk(state.text_kv_base, 1);
        if (chunk.control == nullptr) {
            throw std::logic_error("visual MTP bridge has no encoded Vision item");
        }
        const auto& scatter = chunk.control->scatter_indices;
        const auto column   = std::lower_bound(scatter.begin(), scatter.end(),
                                               static_cast<std::int32_t>(state.text_kv_base));
        if (column == scatter.end() || *column != static_cast<std::int32_t>(state.text_kv_base) ||
            static_cast<std::uint8_t>(chunk.control->modality) !=
                prompt.token_types[state.text_kv_base]) {
            throw std::logic_error("visual MTP bridge does not match Vision scatter metadata");
        }
        visual_embedding =
            vision.bridge_column(chunk, static_cast<std::int32_t>(column - scatter.begin()));
        composed_embedding = &visual_embedding;
    }

    mtp_bridge_and_propose(state, bridge_token, *bridge.previous_hidden, bridge.position,
                           bridge.rope_position, false, composed_embedding);
}

static_assert(kMaximumReadoutTokens == static_cast<std::size_t>(ops::kReadoutLogprobsMaximum));

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose) {
    if (hidden.dtype != DType::BF16 ||
        hidden.ne[0] != dimension(state.execution.parameters.model.config().text.hidden_size) ||
        hidden.ne[1] != 1 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || hidden.data == nullptr) {
        throw std::invalid_argument("sample_from_hidden requires BF16 [hidden,1]");
    }
    state.execution.work.reset();
    Tensor logits = state.execution.io.logits.slice(1, 0, 1);
    project(hidden, state.execution.parameters.text.output_head, logits, state.execution.work,
            state.execution.device.stream);
    // Before sampling adds the token to the penalty counts.
    gather_logprobs(state.execution, logits.view({logits.ne[0], 1, 1}), state.sampling, nullptr);
    if (state.readout_count > 0) {
        ops::readout_logprobs(logits, state.execution.io.readout_ids, state.readout_count,
                              dimension(state.execution.parameters.model.resources().public_token_count),
                              state.execution.io.readout_values, state.execution.device.stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(state.execution.io.pos.data, &absolute_position,
                               sizeof(absolute_position), cudaMemcpyHostToDevice,
                               state.execution.device.stream));
    ops::sample(logits, state.execution.io.token,
                dimension(state.execution.parameters.model.resources().public_token_count),
                state.sampling, state.execution.io.pos, purpose, state.execution.work,
                state.execution.device.stream);
    state.execution.work.reset();
}

} // namespace ninfer::models::qwen3_5::execution

namespace ninfer::models::qwen3_5::detail {

namespace {

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token);

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

} // namespace

void ProgramImpl::start_sequence(std::uint32_t lane, SequenceState& sequence,
                                 MaterializationTransaction& transaction) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    RequestControl& request = requests[lane];
    if (!transaction.plan || transaction.plan->impl_ == nullptr || !transaction.prepared ||
        !request.prefill) {
        throw std::invalid_argument("materialization staging is incomplete");
    }
    AdmissionCandidateImpl& request_plan = *transaction.plan->impl_;
    if (request.lifecycle == Lifecycle::Prefilling || request.lifecycle == Lifecycle::Active ||
        request.lifecycle == Lifecycle::Pending) {
        throw std::logic_error("staged prefill requires a free request lane");
    }
    auto& staged                           = *request.prefill;
    const auto started                     = Clock::now();
    const std::uint32_t prompt_tokens      = staged.prompt_tokens;
    const std::uint32_t base               = staged.base;
    const std::uint32_t initial_mtp_extent = staged.initial_mtp_extent;
    request.lifecycle                      = Lifecycle::Empty;
    // The sequence's own token ceiling: the last frontier its Device KV lease may cover, so
    // on-demand growth never leases pages the request cannot reach.
    request.lease_ceiling =
        std::min(capacity, request_plan.summary.prompt_tokens +
                               std::max(request_plan.summary.effective_output_tokens == 0
                                            ? 0U
                                            : request_plan.summary.effective_output_tokens - 1U,
                                        branch_extent(request_plan.branches.get())));
    try {
        const std::uint32_t state_slots = request_plan.demand.active_entitlement.device.state_slots;
        const bool preserving_source =
            (transaction.has_source || transaction.has_shared_source) &&
            transaction.source_mode == runtime::PrivateSourceMode::Retain;
        const bool text_prefix_fork    = request_plan.text_prefix_fork_required;
        const bool backend_prefix_fork = request_plan.backend_prefix_fork_required;
        if (request_plan.reuse == ReusePath::Root) {
            if (transaction.reserved_state_count != state_slots || state_slots == 0 ||
                !transaction.root_text_address || !transaction.text_activation ||
                transaction.root_backend_address.has_value() !=
                    (request_plan.backend_kv_page_entitlement != 0) ||
                transaction.backend_activation.has_value() !=
                    (request_plan.backend_kv_page_entitlement != 0)) {
                throw std::logic_error("root materialization reservations are incomplete");
            }
            release_sequence_kv(sequence);
            release_sequence_state(sequence);
            sequence.state = ActiveStateBinding{.read  = transaction.reserved_states[0],
                                                .write = transaction.reserved_states[0]};
            transaction.reserved_states[0] = {};
            if (state_slots == 2) {
                sequence.reserved_state        = transaction.reserved_states[1];
                transaction.reserved_states[1] = {};
            }
            transaction.reserved_state_count = 0;

            SequenceKVBundle bundle{.text = *transaction.root_text_address};
            transaction.root_text_address.reset();
            if (transaction.root_backend_address) {
                bundle.backend = *transaction.root_backend_address;
                transaction.root_backend_address.reset();
            }
            sequence.kv.emplace(bundle);
        } else if (preserving_source) {
            const bool private_source_ready = transaction.has_source &&
                                              transaction.source_index < continuation_capacity &&
                                              continuation_slots[transaction.source_index].role ==
                                                  ContinuationSlotRole::Catalogued;
            const bool shared_source_ready =
                transaction.has_shared_source &&
                transaction.shared_source_index < shared_prefix_capacity &&
                is_live_shared_prefix_role(
                    shared_prefix_slots[transaction.shared_source_index].role);
            if (private_source_ready == shared_source_ready ||
                transaction.reserved_state_count != state_slots || state_slots == 0 ||
                !transaction.root_text_address || !transaction.text_prefix_fork ||
                !transaction.prefix_forks_ready ||
                transaction.root_backend_address.has_value() !=
                    (request_plan.backend_kv_page_entitlement != 0)) {
                throw std::logic_error("retained materialization is incomplete");
            }
            const StateImageHandle selected =
                private_source_ready
                    ? selected_state(continuation_states[transaction.source_index],
                                     request_plan.reuse, request_plan.selected_checkpoint)
                    : shared_prefix_states[transaction.shared_source_index].state;
            const StateImageHandle current = transaction.reserved_states[0];
            if (state_store->residency(selected) == StateReplicaResidency::HostOnly) {
                if (state_store->role(current) != StateImageRole::ActiveMutable) {
                    throw std::logic_error("Host retained Fork destination was not published");
                }
                sequence.state = ActiveStateBinding{.read = current, .write = current};
            } else if (transaction.split_state_identity) {
                if (!private_source_ready ||
                    state_store->residency(selected) != StateReplicaResidency::Both) {
                    throw std::logic_error("StateImage identity split source changed");
                }
                state_store->split_device_replica_identity(selected, current);
                sequence.state = ActiveStateBinding{.read = current, .write = current};
            } else {
                const StateImageSelectors selectors = state_store->begin_fork(selected, current);
                state_images->copy_in_place(selectors.source, selectors.destination,
                                            compute_streams);
                sequence.state = ActiveStateBinding{
                    .read           = selected,
                    .write          = current,
                    .fork_pending   = true,
                    .read_ownership = StateReadOwnership::ExternalOwner,
                };
            }
            transaction.reserved_states[0]   = {};
            transaction.split_state_identity = false;
            if (state_slots == 2) {
                sequence.reserved_state        = transaction.reserved_states[1];
                transaction.reserved_states[1] = {};
            }
            transaction.reserved_state_count = 0;
            sequence.rewrite_state.reset();
            sequence.rewrite_checkpoint = {};

            SequenceKVBundle bundle{.text = *transaction.root_text_address};
            transaction.root_text_address.reset();
            if (transaction.root_backend_address) {
                bundle.backend = *transaction.root_backend_address;
                transaction.root_backend_address.reset();
            }
            sequence.kv.emplace(bundle);
        } else {
            if (request_plan.state_fork_required !=
                transaction.state_fork_destination.has_value()) {
                throw std::logic_error("private materialization StateImage Fork is incomplete");
            }
            if (transaction.reserved_state_count > 1 ||
                (transaction.reserved_state_count != 0 && sequence.reserved_state)) {
                throw std::logic_error("private materialization StateImage reservation is invalid");
            }
            if (transaction.reserved_state_count == 1) {
                sequence.reserved_state          = transaction.reserved_states[0];
                transaction.reserved_states[0]   = {};
                transaction.reserved_state_count = 0;
            }
        }

        if (!preserving_source) {
            std::array<HostKVPageReplicaRelease, 2> stale_tail_replicas{};
            std::size_t stale_tail_count           = 0;
            const auto preflight_inactive_truncate = [&](KVAddressSpaceStore& addresses,
                                                         LogicalKVPageStore& pages,
                                                         KVAddressSpaceHandle address,
                                                         std::optional<std::uint32_t> frontier) {
                if (!frontier ||
                    (addresses.committed_frontier(address) == *frontier &&
                     addresses.mapped_pages(address) == kv_pages_for_frontier(*frontier))) {
                    return;
                }
                bool releases_tail               = false;
                const std::uint32_t target_pages = kv_pages_for_frontier(*frontier);
                if (target_pages != 0) {
                    const LogicalKVPageHandle tail =
                        addresses.logical_page(address, target_pages - 1U);
                    const std::uint32_t columns =
                        *frontier -
                        (target_pages - 1U) * static_cast<std::uint32_t>(kPagedKVPageSize);
                    if (columns != pages.committed_columns(tail) && pages.host_resident(tail)) {
                        if (host_kv_extents == nullptr ||
                            stale_tail_count == stale_tail_replicas.size()) {
                            throw std::logic_error("stale Host KV tail replica is not releasable");
                        }
                        stale_tail_replicas[stale_tail_count++] =
                            HostKVPageReplicaRelease{.pages = &pages, .page = tail};
                        releases_tail = true;
                    }
                }
                if (!addresses.can_destructive_truncate_inactive(address, *frontier,
                                                                 releases_tail)) {
                    throw std::logic_error(
                        "selected private KV frontier is not destructively materializable");
                }
            };
            if (!sequence.kv) {
                throw std::logic_error("materialization destination has no KV address space");
            }
            if (!text_prefix_fork) {
                preflight_inactive_truncate(*text_kv_addresses, *text_kv_pages, sequence.kv->text,
                                            transaction.text_activation_frontier);
            }
            if (sequence.kv->backend && !backend_prefix_fork) {
                preflight_inactive_truncate(*backend_kv_addresses, *backend_kv_pages,
                                            *sequence.kv->backend,
                                            transaction.backend_activation_frontier);
            }
            if (stale_tail_count != 0) {
                const std::span<const HostKVPageReplicaRelease> releases(stale_tail_replicas.data(),
                                                                         stale_tail_count);
                if (!host_kv_extents->release_page_replicas(releases)) {
                    throw std::logic_error(
                        "stale Host KV tail replicas cannot be released atomically");
                }
            }
            if (!text_prefix_fork && transaction.text_activation_frontier &&
                (text_kv_addresses->committed_frontier(sequence.kv->text) !=
                     *transaction.text_activation_frontier ||
                 text_kv_addresses->mapped_pages(sequence.kv->text) !=
                     kv_pages_for_frontier(*transaction.text_activation_frontier))) {
                text_kv_addresses->destructive_truncate_inactive(
                    sequence.kv->text, *transaction.text_activation_frontier);
            }
            if (!backend_prefix_fork && transaction.backend_activation_frontier &&
                sequence.kv->backend &&
                (backend_kv_addresses->committed_frontier(*sequence.kv->backend) !=
                     *transaction.backend_activation_frontier ||
                 backend_kv_addresses->mapped_pages(*sequence.kv->backend) !=
                     kv_pages_for_frontier(*transaction.backend_activation_frontier))) {
                backend_kv_addresses->destructive_truncate_inactive(
                    *sequence.kv->backend, *transaction.backend_activation_frontier);
            }
            if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
        }
        if ((text_prefix_fork || backend_prefix_fork) && !transaction.prefix_forks_ready) {
            throw std::logic_error("materialization prefix forks are incomplete");
        }
        if (text_prefix_fork) {
            text_kv_addresses->commit_prefix_fork(std::move(*transaction.text_prefix_fork),
                                                  compute_streams);
            transaction.text_prefix_fork.reset();
            if (!preserving_source) {
                const KVAddressSpaceHandle source_address = sequence.kv->text;
                sequence.kv->text                         = *transaction.root_text_address;
                transaction.root_text_address.reset();
                if (!text_kv_addresses->release(source_address)) {
                    throw std::logic_error("consumed Text KV source remained pinned after COW");
                }
            }
        } else {
            text_kv_addresses->commit_activation(std::move(*transaction.text_activation),
                                                 compute_streams);
            transaction.text_activation.reset();
        }
        if (backend_prefix_fork) {
            backend_kv_addresses->commit_prefix_fork(std::move(*transaction.backend_prefix_fork),
                                                     compute_streams);
            transaction.backend_prefix_fork.reset();
            if (!preserving_source) {
                const KVAddressSpaceHandle source_address = *sequence.kv->backend;
                sequence.kv->backend                      = *transaction.root_backend_address;
                transaction.root_backend_address.reset();
                if (!backend_kv_addresses->release(source_address)) {
                    throw std::logic_error("consumed Backend KV source remained pinned after COW");
                }
            }
        } else if (transaction.backend_activation) {
            backend_kv_addresses->commit_activation(std::move(*transaction.backend_activation),
                                                    compute_streams);
            transaction.backend_activation.reset();
        }
        transaction.prefix_forks_ready = false;
        transaction.text_activation_frontier.reset();
        transaction.backend_activation_frontier.reset();
        transaction.prepared = false;

        const bool preserve_rewrite =
            request_plan.rewrite_disposition == RewriteCheckpointDisposition::RetainExisting;
        const auto activate_consumed_state = [&](StateImageHandle selected) {
            if (!request_plan.state_fork_required) {
                if (transaction.state_fork_destination ||
                    state_store->checkpoint_references(selected) != 0) {
                    throw std::logic_error("planned StateImage Move is no longer valid");
                }
                state_store->move_checkpoint_to_active(selected);
                sequence.state = ActiveStateBinding{.read = selected, .write = selected};
                return;
            }
            if (!transaction.state_fork_destination ||
                state_store->checkpoint_references(selected) == 0) {
                throw std::logic_error("planned StateImage Fork is no longer valid");
            }
            const StateImageHandle destination = *transaction.state_fork_destination;
            if (transaction.state_restored) {
                if (state_store->role(destination) != StateImageRole::ActiveMutable) {
                    throw std::logic_error("restored StateImage Fork destination is unavailable");
                }
                sequence.state = ActiveStateBinding{.read = destination, .write = destination};
            } else {
                const std::uint32_t references = state_store->checkpoint_references(selected);
                const std::uint32_t lineage_references =
                    owned_checkpoint_references(sequence, selected);
                if (lineage_references > references) {
                    throw std::logic_error("consumed StateImage Fork ownership is inconsistent");
                }
                const StateReadOwnership read_ownership =
                    lineage_references == references ? StateReadOwnership::LineageCheckpoint
                                                     : StateReadOwnership::ExternalOwner;
                const StateImageSelectors selectors =
                    state_store->begin_fork(selected, destination);
                state_images->copy_in_place(selectors.source, selectors.destination,
                                            compute_streams);
                sequence.state = ActiveStateBinding{
                    .read           = selected,
                    .write          = destination,
                    .fork_pending   = true,
                    .read_ownership = read_ownership,
                };
            }
            transaction.state_fork_destination.reset();
        };
        if (request_plan.reuse == ReusePath::Root) {
            sequence.rewrite_checkpoint = {};
            ordered_reset(sequence);
            sequence.ledger.clear();
            sequence.prefix_digests.clear();
            sequence.text_kv_valid = 0;
            sequence.mtp_kv_valid  = 0;
        } else if (preserving_source) {
            const SequenceState* private_source =
                transaction.has_source ? &continuation_states[transaction.source_index] : nullptr;
            SharedPrefixState* shared_source =
                transaction.has_shared_source
                    ? &shared_prefix_states[transaction.shared_source_index]
                    : nullptr;
            const std::uint32_t source_text_frontier =
                private_source != nullptr ? private_source->text_kv_valid : shared_source->frontier;
            if (!sequence.kv || source_text_frontier < base) {
                throw std::logic_error("retained prefix has incomplete Text KV");
            }
            sequence.text_kv_valid = base;
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base       = base == 0 ? 0 : base - 1U;
                const std::uint32_t source_backend = private_source != nullptr
                                                         ? private_source->mtp_kv_valid
                                                         : shared_source->backend_frontier;
                if (!request_plan.prepare_mtp || source_backend < mtp_base) {
                    throw std::logic_error("retained prefix has incomplete MTP KV");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (is_masked_draft_backend(speculative_backend)) {
                const std::uint32_t source_backend = private_source != nullptr
                                                         ? private_source->dflash_context_frontier
                                                         : shared_source->frontier;
                if (source_backend < base) {
                    throw std::logic_error("retained prefix has incomplete DFlash KV");
                }
                sequence.dflash_context_frontier = base;
            }
            sequence.tail_hidden_valid =
                base == prompt_tokens &&
                (private_source != nullptr ? private_source->tail_hidden_valid
                                           : shared_source->tail_hidden_valid);
            if (shared_source != nullptr) {
                if (shared_source->active_references == std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("shared-prefix active reference overflow");
                }
                ++shared_source->active_references;
                sequence.shared_prefix_references.push_back(transaction.shared_source_index);
            }
            refresh_state_views(sequence);
            bind_sequence_kv(sequence);
        } else if (request_plan.reuse == ReusePath::PrivateEndpoint) {
            if (!state_store->valid(sequence.state.read) ||
                sequence.state.read != sequence.state.write || sequence.state.fork_pending ||
                state_store->role(sequence.state.read) != StateImageRole::CheckpointImmutable) {
                throw std::logic_error("resident endpoint StateImage is not movable");
            }
            if (!preserve_rewrite && sequence.rewrite_state) {
                const StateImageHandle dropped = *sequence.rewrite_state;
                state_store->release_checkpoint_reference(dropped);
                sequence.rewrite_state.reset();
                sequence.rewrite_checkpoint = {};
                if (dropped != sequence.state.read &&
                    state_store->checkpoint_references(dropped) == 0 &&
                    !state_store->release(dropped)) {
                    throw std::logic_error("dropped rewrite StateImage could not be released");
                }
            }
            activate_consumed_state(sequence.state.read);
            if (!sequence.kv) {
                throw std::logic_error("resident prefix has no KV allocation bundle");
            }
            if (sequence.text_kv_valid < base) {
                throw std::logic_error("resident Text KV is shorter than the append frontier");
            }
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error("resident MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (is_masked_draft_backend(speculative_backend) &&
                       sequence.dflash_context_frontier != base) {
                throw std::logic_error("resident DFlash context is not at the append frontier");
            }
            bind_sequence_kv(sequence);
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            sequence.text_kv_valid = base;
            sequence.ledger.resize(base);
            sequence.prefix_digests.truncate(base);
            reserve_state_entitlement(sequence, state_slots);
            refresh_state_views(sequence);
        } else if (is_rewrite_checkpoint_restore(request_plan.reuse)) {
            if (!sequence.kv || sequence.text_kv_valid < base) {
                throw std::logic_error("resident rewrite checkpoint has no complete KV allocation");
            }
            if (!sequence.rewrite_state || !state_store->valid(*sequence.rewrite_state) ||
                state_store->role(*sequence.rewrite_state) != StateImageRole::CheckpointImmutable ||
                (sequence.endpoint_valid &&
                 (!state_store->valid(sequence.state.read) ||
                  sequence.state.read != sequence.state.write || sequence.state.fork_pending ||
                  state_store->role(sequence.state.read) != StateImageRole::CheckpointImmutable))) {
                throw std::logic_error("resident rewrite StateImage is not movable");
            }
            const StateImageHandle checkpoint = *sequence.rewrite_state;
            if (sequence.endpoint_valid && sequence.state.read == checkpoint) {
                throw std::logic_error("resident endpoint aliases its rewrite StateImage");
            }
            if (sequence.endpoint_valid && !state_store->release(sequence.state.read)) {
                throw std::logic_error("superseded endpoint StateImage could not be released");
            }
            if (!preserve_rewrite) {
                state_store->release_checkpoint_reference(checkpoint);
                sequence.rewrite_state.reset();
                sequence.rewrite_checkpoint = {};
            }
            activate_consumed_state(checkpoint);
            sequence.text_kv_valid = base;
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error(
                        "rewrite-checkpoint MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (is_masked_draft_backend(speculative_backend)) {
                if (!dflash || (backend_kv_cache() && !sequence.kv->backend) ||
                    sequence.dflash_context_frontier < base) {
                    throw std::logic_error("planned DFlash rewrite checkpoint is unavailable");
                }
                sequence.dflash_context_frontier = base;
            }
            bind_sequence_kv(sequence);
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            sequence.tail_hidden_valid = base == prompt_tokens;
            sequence.ledger.resize(base);
            sequence.prefix_digests.truncate(base);
            reserve_state_entitlement(sequence, state_slots);
            refresh_state_views(sequence);
        } else if (request_plan.reuse == ReusePath::PrivateLongAnchor) {
            // The consumed conversation is rewritten from the anchor: prepare_consumed_source
            // dropped its endpoint, its rewrite checkpoint and the anchors above the base, and the
            // anchor itself stays a checkpoint of the new lineage, so its state is forked.
            if (!sequence.kv || sequence.text_kv_valid < base || sequence.endpoint_valid) {
                throw std::logic_error("consumed long-anchor source is not at its anchor");
            }
            activate_consumed_state(
                selected_state(sequence, request_plan.reuse, request_plan.selected_checkpoint));
            sequence.text_kv_valid = base;
            if (speculative_backend == SpeculativeBackend::Mtp) {
                const std::uint32_t mtp_base = base == 0 ? 0 : base - 1;
                if (!request_plan.prepare_mtp || sequence.mtp_kv_valid < mtp_base) {
                    throw std::logic_error("long-anchor MTP KV is shorter than the bridge frontier");
                }
                sequence.mtp_kv_valid = mtp_base;
            } else if (is_masked_draft_backend(speculative_backend)) {
                if (!dflash || (backend_kv_cache() && !sequence.kv->backend) ||
                    sequence.dflash_context_frontier < base) {
                    throw std::logic_error("planned DFlash long anchor is unavailable");
                }
                sequence.dflash_context_frontier = base;
            }
            bind_sequence_kv(sequence);
            trim_sequence_kv(sequence, base, backend_kv_valid(sequence));
            resize_sequence_kv_entitlement(sequence, request_plan.text_kv_page_entitlement,
                                           request_plan.backend_kv_page_entitlement);
            sequence.tail_hidden_valid = base == prompt_tokens;
            sequence.ledger.resize(base);
            sequence.prefix_digests.truncate(base);
            reserve_state_entitlement(sequence, state_slots);
            refresh_state_views(sequence);
        } else {
            throw std::logic_error("request plan has an invalid prefix reuse path");
        }

        sequence.endpoint_valid = false;
        if (!preserving_source) { trim_sequence_kv(sequence, base, backend_kv_valid(sequence)); }
        bind_sequence_kv(sequence);
        const std::uint32_t backend_materialized =
            sequence.kv->backend
                ? (speculative_backend == SpeculativeBackend::Mtp
                       ? std::min(capacity,
                                  prompt_tokens + (initial_mtp_extent == 0 ? 0U
                                                                          : initial_mtp_extent - 1U))
                       : speculative_backend == SpeculativeBackend::DFlash ? prompt_tokens : 0U)
                : 0U;
        ensure_sequence_kv_mapped(sequence, prompt_tokens, backend_materialized);
        request.grammar  = request_plan.grammar;
        request.logprobs = request_plan.logprobs;
        request.prompt_logprobs = request_plan.prompt_logprobs;
        request.prompt_records.clear();
        request.prompt_scored = 0;
        request.readout_tokens = request_plan.readout_tokens;
        request.branches       = request_plan.branches;
        request.allow_memory_reuse      = request_plan.allow_memory_reuse;
        request.memory_payload_reservation = request_plan.memory_payload_reservation;
        request.memory_session_key      = staged.prompt.context_cache.session_key;
        install_sampling(sequence, request, request_plan.sampling,
                         std::span<const TokenId>(staged.prompt.token_ids)
                             .last(request_plan.penalized_prompt_tokens));
        write_lane_scales(sequence, staged.prompt);
        sequence.rope_delta = staged.prompt.rope_delta;
        set_device_i32(io.rope_delta, sequence.rope_delta);

        request.timings              = {};
        request.pending              = {};
        request.publish_continuation = request_plan.summary.publish_continuation &&
                                       request_plan.drafting && !request_plan.branches;
        sequence.mtp_draft_count     = 0;
        sequence.mtp_drafts_pending  = false;
        sequence.tail_hidden_valid   = base == prompt_tokens && sequence.tail_hidden_valid;
        sequence.ledger.swap(materialization_ledger_);
        sequence.prefix_identity.swap(materialization_identity_);
        sequence.prefix_digests.swap(materialization_prefix_digests_);
        sequence.rebuild_work       = request_plan.root_rebuild_work;
        sequence.rebuild_tail_begin = request_plan.root_rebuild_tail_begin;

        if (kvmem_window_tokens) {
            if (staged.memory_restore_frontier != 0) {
                if (!restore_memory_history(sequence, staged)) {
                    // Admission still reports the quoted prefix; recompute it silently
                    // under the already reserved full-prefill service budget.
                    staged.hidden_replay_tokens = staged.memory_restore_frontier;
                }
            }
            sequence.window.session_key = staged.prompt.context_cache.session_key;
            sequence.window.publication_order = request_plan.publication_order;
            sequence.window.update_session_index =
                staged.prompt.context_cache.update_session_index;
            sequence.window.media_pages = memory_image_pages(staged.prompt);
            reserve_memory_history(sequence, request, staged.prompt);
            if (staged.prompt.starts_in_reasoning || staged.prompt.memory_think_open >= 0 ||
                staged.prompt.memory_think_close >= 0) {
                sequence.window.think_open  = staged.prompt.memory_think_open;
                sequence.window.think_close = staged.prompt.memory_think_close;
                sequence.window.attention_scope = {staged.prompt.starts_in_reasoning, 0};
            }
            // Publish the current prompt's structural retention spans before the first prefill
            // chunk. Doing this at materialization is too early (the continuation slot is still
            // unbound).
            retain_prompt_spans(sequence, staged.prompt);
        }

        if (staged.disk_restore_frontier != 0) {
            bool restored = false;
            try {
                restored =
                    restore_prefix_from_disk(sequence, staged, staged.disk_restore_frontier);
            } catch (const std::exception&) {
                // The tier is best effort: whatever failed, the prompt is recomputed.
            }
            if (!restored) { staged.hidden_replay_tokens = staged.disk_restore_frontier; }
        }

        if (is_masked_draft_backend(speculative_backend)) {
            if (!dflash || !io.dflash_decode || (backend_kv_cache() && !sequence.kv->backend)) {
                throw std::logic_error("DFlash prefill state is incomplete");
            }
        }

        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        request.lifecycle = Lifecycle::Prefilling;
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        clear_lane_best_effort(sequence, request);
        throw;
    }
}

runtime::PrefillStepResult ProgramImpl::advance_prefill_raw(std::uint32_t lane,
                                                            runtime::ExecutionTiming* failed_timing,
                                                            std::uint32_t max_tokens,
                                                            const PrefillProceed& proceed) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    return advance_prefill(active_sequence(lane), requests[lane], failed_timing, max_tokens,
                           proceed);
}

runtime::ExecutionTiming ProgramImpl::resolve_prefill_raw(std::uint32_t lane, bool terminal,
                                                          runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("prefill resolution requires a pending prefill token");
    }
    return resolve_non_speculative_pending(active_sequence(lane), requests[lane], 1, terminal,
                                           std::nullopt, std::nullopt, failed_timing);
}

runtime::ExecutionTiming ProgramImpl::resolve_pending_raw(
    std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
    std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
    std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    std::span<const std::optional<std::uint32_t>> stop_holds,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (lanes.empty() || lanes.size() > max_concurrency || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || cancelled.size() != lanes.size() ||
        prefix_execution_splits.size() != lanes.size() || stop_holds.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }

    if (lanes.size() == 1 && lanes.front() < max_concurrency &&
        requests[lanes.front()].pending.kind == PendingKind::Begin) {
        const std::uint32_t lane = lanes.front();
        if (requests[lane].lifecycle != Lifecycle::Pending) {
            throw std::logic_error("prefill pending token no longer matches Program state");
        }
        if (cancelled.front()) {
            if (accepted_tokens.front() != 0 || !terminal.front()) {
                throw std::logic_error("cancelled prefill pending decision is invalid");
            }
            if (!clear_lane_strict(active_sequence(lane), requests[lane])) {
                throw std::logic_error("cancelled prefill lane is not strictly releasable");
            }
        } else {
            timing.pause();
            timing.include(resolve_non_speculative_pending(
                active_sequence(lane), requests[lane], accepted_tokens.front(),
                terminal.front() != 0, prefix_execution_splits.front(), stop_holds.front(),
                failed_timing));
            timing.resume_post();
        }
        return timing.finish();
    }

    // An ordinary round, also under MTP past kMaximumSpeculativeRows rows.
    if (speculative_backend == SpeculativeBackend::None ||
        (!lanes.empty() && lanes.front() < max_concurrency &&
         requests[lanes.front()].pending.kind == PendingKind::Ordinary)) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (cancelled[row]) {
                if (!clear_lane_strict(active_sequence(lane), requests[lane])) {
                    throw std::logic_error("cancelled decode lane is not strictly releasable");
                }
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], stop_holds[row], failed_timing));
                timing.resume_post();
            }
        }
        return timing.finish();
    }

    if (!replay_fold) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
    std::array<std::int32_t, kMaximumConcurrency> hidden_selectors{};
    bool needs_hidden_correction = false;
    std::uint32_t record_width   = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        const SequenceState& sequence   = active_sequence(lane);
        if (row == 0) { record_width = pending.record_width; }
        if (pending.record_width == 0 || pending.record_width != record_width) {
            throw std::logic_error("speculative pending rows disagree on their record width");
        }
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.prefix_identity.size() != pending.base_S ||
            sequence.prefix_digests.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (is_masked_draft_backend(speculative_backend) &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = cancelled[row] ? 0U : accepted_tokens[row];
        if ((cancelled[row] && accepted_tokens[row] != 0) ||
            (!cancelled[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        const StateImageSelectors selectors = state_selectors(sequence);
        fold_rows[row] =
            ops::GdnReplayFoldRow{.source_state_slot      = selectors.source,
                                  .destination_state_slot = selectors.destination,
                                  .commit_columns         = static_cast<std::int32_t>(committed)};
        const bool partial_terminal =
            !cancelled[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    // One speculative round produced every pending row, and its frame, egress and records are
    // laid out at the width it verified.
    const std::uint32_t verify_drafts = record_width - 1U;
    const auto tail_started           = Clock::now();
    // A row whose stop string's hold begins inside the round keeps the state after the tokens
    // before it: the same fold to a checkpoint image, ahead of the fold that moves the row on.
    // The other rows fold nothing. A masked-draft backend's image also carries the drafter's
    // context, which this fold does not write: the image takes a copy of the row's context, and
    // the round's features of the tokens before the hold are appended to it below, while the
    // round still has them. The image is the hybrid cache's checkpoint or, with the catalog, the
    // lane's own (stop_hold_slot).
    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> hold_rows{};
    std::array<std::optional<HybridPendingTap>, kMaximumConcurrency> holds{};
    std::array<std::optional<std::int32_t>, kMaximumConcurrency> hold_slots{};
    std::array<std::uint32_t, kMaximumConcurrency> hold_columns{};
    std::size_t hold_span = 0;
    const bool mtp_holds  = (speculative_backend == SpeculativeBackend::Mtp ||
                             speculative_backend == SpeculativeBackend::SoloSpec) &&
                            io.mtp_decode;
    const bool draft_holds =
        is_masked_draft_backend(speculative_backend) && io.dflash_decode && dflash;
    if (mtp_holds || draft_holds) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence             = active_sequence(lanes[row]);
            const StateImageSelectors selectors = state_selectors(sequence);
            hold_rows[row] = ops::GdnReplayFoldRow{.source_state_slot      = selectors.source,
                                                   .destination_state_slot = selectors.destination,
                                                   .commit_columns         = 0};
            if (cancelled[row] || !stop_holds[row] || *stop_holds[row] >= accepted_tokens[row]) {
                continue;
            }
            // The context copy reads the row's one image.
            if (draft_holds &&
                (sequence.state.fork_pending || sequence.state.read != sequence.state.write)) {
                continue;
            }
            const std::uint32_t columns  = *stop_holds[row] + 1U;
            const std::uint32_t frontier = requests[lanes[row]].pending.base_E + columns;
            if (hybrid_) {
                holds[row] = hybrid_hold_reserve(sequence, frontier);
                if (holds[row]) {
                    hold_slots[row] = state_store->physical_slot(holds[row]->image);
                }
            } else {
                hold_slots[row] = stop_hold_slot(sequence, frontier);
            }
            if (!hold_slots[row]) { continue; }
            hold_rows[row].destination_state_slot = *hold_slots[row];
            hold_rows[row].commit_columns         = static_cast<std::int32_t>(columns);
            hold_columns[row]                     = columns;
            hold_span                             = row + 1U;
        }
    }

    try {
        timing.resume_submit();
        if (hold_span != 0) {
            const std::span<const ops::GdnReplayFoldRow> span(hold_rows.data(), hold_span);
            {
                RankBinding bind(device, state_images->shard(0).rank);
                replay_fold->execute(span, static_cast<std::int32_t>(record_width),
                                     compute_streams[state_images->shard(0).rank]);
            }
            for (std::size_t shard = 1; shard < state_images->shard_count(); ++shard) {
                RankBinding bind(device, state_images->shard(shard).rank);
                extra_replay_fold[shard - 1]->execute(
                    span, static_cast<std::int32_t>(record_width),
                    compute_streams[state_images->shard(shard).rank]);
            }
            // The hidden the checkpoint continues from: the target's at its last token.
            const Tensor target_hidden =
                mtp_holds ? io.mtp_decode->verification_view(record_width - 1U).target_hidden
                          : io.dflash_decode->narrowed(verify_drafts).target_hidden;
            for (std::size_t row = 0; row < hold_span; ++row) {
                if (!hold_slots[row]) { continue; }
                const Tensor source = target_hidden
                                          .slice(2, static_cast<std::int32_t>(row), 1)
                                          .slice(1, static_cast<std::int32_t>(hold_columns[row] - 1U), 1);
                const Tensor destination =
                    state_images->continuation_hidden_slot(*hold_slots[row]);
                CUDA_CHECK(cudaMemcpyAsync(destination.data, source.data, destination.bytes(),
                                           cudaMemcpyDeviceToDevice, device.stream));
                // A masked-draft image is whole once its context is (below).
                if (draft_holds) { continue; }
                SequenceState& sequence = active_sequence(lanes[row]);
                // The round wrote its rows at the destination slot, whichever it accepts.
                state_images->copy_in_place(state_selectors(sequence).destination, *hold_slots[row],
                                            compute_streams);
                if (holds[row]) {
                    hybrid_hold_keep(sequence, *holds[row]);
                    holds[row].reset();
                } else {
                    stop_hold_keep(sequence, requests[lanes[row]].pending.base_E + hold_columns[row],
                                   true);
                }
            }
        }
        const std::span<const ops::GdnReplayFoldRow> fold_span(fold_rows.data(), lanes.size());
        {
            // Each state shard folds its own layers on its own device's stream.
            RankBinding bind(device, state_images->shard(0).rank);
            replay_fold->execute(fold_span, static_cast<std::int32_t>(record_width),
                                 compute_streams[state_images->shard(0).rank]);
        }
        for (std::size_t shard = 1; shard < state_images->shard_count(); ++shard) {
            RankBinding bind(device, state_images->shard(shard).rank);
            extra_replay_fold[shard - 1]->execute(fold_span,
                                                  static_cast<std::int32_t>(record_width),
                                                  compute_streams[state_images->shard(shard).rank]);
        }

        // Sparse acceptance reads counts. Publish only the prefix licensed by the Frontend.
        if (is_sparse_draft_backend(speculative_backend)) {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (cancelled[row] || !requests[lanes[row]].sampling_host.token_counts) {
                    continue;
                }
                const auto count = static_cast<std::int32_t>(accepted_tokens[row]);
                Tensor ids       = io.dflash_decode->narrowed(verify_drafts)
                                       .licensed_tokens.slice(1, static_cast<std::int32_t>(row), 1)
                                       .slice(0, 0, count)
                                       .view({count});
                Tensor counts =
                    token_counts.slice(1, static_cast<std::int32_t>(lanes[row]), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
                ops::increment_token_counts(ids, counts, device.stream);
            }
        }

        if (needs_hidden_correction) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if ((speculative_backend == SpeculativeBackend::Mtp ||
                 speculative_backend == SpeculativeBackend::SoloSpec) &&
                io.mtp_decode) {
                // The round's target hidden is laid out at the width it verified.
                const qwen3_5::MtpDecodeState frame =
                    io.mtp_decode->verification_view(verify_drafts);
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else if (is_masked_draft_backend(speculative_backend) && io.dflash_decode) {
                const qwen3_5::DFlashDecodeState frame = io.dflash_decode->narrowed(verify_drafts);
                selector_tensor                   = frame.proposal_extents.slice(0, 0, batch);
                hidden                            = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            CUDA_CHECK(cudaMemcpyAsync(selector_tensor.data, hidden_selectors.data(),
                                       lanes.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       device.stream));
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, state_images->continuation_hidden_store(),
                         device.stream);
        }

        // A terminal DFlash row appends its context through the pinned DFlash ingress, which the
        // next round's submission rewrites; only that path needs the host to wait here.
        bool host_ingress_in_flight = false;
        if (is_masked_draft_backend(speculative_backend)) {
            std::array<std::uint32_t, kMaximumConcurrency> append_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> append_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!cancelled[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
                host_ingress_in_flight = true;
            }
        }

        if (host_ingress_in_flight) {
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
        } else {
            // Every later consumer of the folded state is ordered behind the fold on this stream,
            // and the host reads nothing the fold writes. Submit it now so it overlaps the next
            // round's host preparation instead of waiting for that submission.
            device.flush();
        }

        if (draft_holds && hold_span != 0) {
            // The hold images' draft context: the row's context, which ends at the round's base,
            // and the features of the tokens the image has read past it. The append goes through
            // the pinned ingress like a terminal row's, so the host waits for it as well.
            std::array<std::uint32_t, kMaximumConcurrency> hold_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> hold_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> hold_counts{};
            std::array<std::int32_t, kMaximumConcurrency> hold_destinations{};
            std::size_t hold_size = 0;
            for (std::size_t row = 0; row < hold_span; ++row) {
                if (!hold_slots[row]) { continue; }
                const SequenceState& sequence = active_sequence(lanes[row]);
                state_images->copy_in_place(state_selectors(sequence).source, *hold_slots[row],
                                            compute_streams);
                hold_lanes[hold_size]        = lanes[row];
                hold_starts[hold_size]       = requests[lanes[row]].pending.base_E;
                hold_counts[hold_size]       = hold_columns[row];
                hold_destinations[hold_size] = *hold_slots[row];
                ++hold_size;
            }
            if (hold_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(hold_lanes.data(), hold_size),
                    std::span<const std::uint32_t>(hold_starts.data(), hold_size),
                    std::span<const std::uint32_t>(hold_counts.data(), hold_size),
                    std::span<const std::int32_t>(hold_destinations.data(), hold_size));
                timing.begin_wait();
                device.synchronize();
                timing.end_wait();
                for (std::size_t row = 0; row < hold_span; ++row) {
                    if (!hold_slots[row]) { continue; }
                    SequenceState& sequence = active_sequence(lanes[row]);
                    const std::uint32_t frontier =
                        requests[lanes[row]].pending.base_E + hold_columns[row];
                    if (holds[row]) {
                        hybrid_hold_keep(sequence, *holds[row]);
                        holds[row].reset();
                    } else {
                        stop_hold_keep(sequence, frontier, true, frontier);
                    }
                }
            }
        }
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        for (const std::optional<HybridPendingTap>& hold : holds) {
            if (!hold) { continue; }
            (void)state_store->release(hold->image);
            hybrid_->index().release_device_slot(hold->slot);
        }
        clear_execution_failure_lanes(lanes);
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    const std::uint32_t width = verify_drafts + 1U;
    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = active_sequence(lanes[row]);
            RequestControl& request = requests[lanes[row]];
            if (cancelled[row]) {
                if (!clear_lane_strict(sequence, request)) {
                    throw std::logic_error("cancelled speculative lane is not strictly releasable");
                }
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            if (committed != 0) {
                commit_memory_candidates(sequence, pending.base_E, pending.base_E + committed,
                                         static_cast<std::uint32_t>(row) * width, width);
            }
            settle_state_fork(sequence);
            const TokenId* token_base =
                speculative_backend == SpeculativeBackend::Mtp ||
                        speculative_backend == SpeculativeBackend::SoloSpec
                    ? mtp_host_egress->licensed_tokens.data() + row * width
                    : dflash_host_egress->licensed_tokens.data() + row * width;
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            commit_generated_prefix_identity(sequence, pending.base_S,
                                             std::span<const TokenId>(token_base, committed),
                                             prefix_execution_splits[row]);
            advance_rebuild_work(sequence, pending.base_E + committed, prefill_chunk);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count    = 0;
                    sequence.mtp_drafts_pending = false;
                } else {
                    const std::int32_t next  = mtp_host_egress->next_extents[row];
                    sequence.mtp_draft_count    = static_cast<std::uint32_t>(next);
                    sequence.mtp_drafts_pending = false;
                    // Step-major at the frame's rows: at most kMaximumSpeculativeRows.
                    const auto frame_rows =
                        static_cast<std::uint32_t>(io.mtp_decode->next_drafts.ne[0]);
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        sequence.mtp_drafts[step] =
                            mtp_host_egress->next_drafts[step * frame_rows + row];
                    }
                    // Context lookup, preferred over the draft head's guess whenever the n-gram has
                    // been seen before. The two are complements: the head is weakest on output that
                    // repeats the input, which is exactly where a lookup is certain. The proposal is
                    // one-hot either way, so verify treats them identically and a wrong guess costs
                    // throughput rather than correctness.
                    if (lookup_ngram != 0) {
                        const auto found = ::ninfer::runtime::lookup_draft(
                            std::span<const TokenId>(sequence.ledger), lookup_ngram, draft_window,
                            sequence.mtp_drafts.data(), sequence.lookup_cursor, &request.lookup_index);
                        if (found != 0) { sequence.mtp_draft_count = found; }
                    }
                }
            } else if (is_masked_draft_backend(speculative_backend)) {
                sequence.dflash_context_frontier =
                    terminal[row] ? sequence.execution_frontier : pending.base_E;
            } else {
                // SoloSpec has no draft-side backend KV or context frontier.
                sequence.dflash_context_frontier = 0;
            }

            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            if (terminal[row]) {
                request.lifecycle = Lifecycle::Finishable;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
        }
    } catch (...) {
        clear_execution_failure_lanes(lanes);
        throw;
    }
    return timing.finish();
}

runtime::PrefillStepResult ProgramImpl::advance_prefill(SequenceState& sequence,
                                                        RequestControl& request,
                                                        runtime::ExecutionTiming* failed_timing,
                                                        std::uint32_t max_tokens,
                                                        const PrefillProceed& proceed) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }

    RequestControl::Prefill& staged = *request.prefill;
    staged.waiting_for_storage = false;
    if (staged.pending_capture_offer != 0) {
        throw std::logic_error("prefill cannot advance while a capture offer is pending");
    }
    const runtime::BeginSummary summary{
        .prompt_tokens        = staged.prompt_tokens,
        .reused_prompt_tokens = staged.memory_restore_frontier != 0
                                    ? staged.memory_restore_frontier
                                    : staged.disk_restore_frontier != 0
                                          ? staged.disk_restore_frontier
                                          : staged.base,
        .prefix_reuse_path    = staged.reported_reuse_path};
    std::uint32_t processed_prompt_tokens = 0;
    std::uint32_t chunks                  = 0;
    // After a failed disk restore the admitted prefix is recomputed without being reported.
    const auto reported_tokens = [&staged, &processed_prompt_tokens] {
        const std::uint32_t hidden = std::min(staged.hidden_replay_tokens, processed_prompt_tokens);
        staged.hidden_replay_tokens -= hidden;
        return processed_prompt_tokens - hidden;
    };
    const auto started                    = Clock::now();
    try {
        if (staged.batched) {
            // A batched pass has computed the rest of the prompt (advance_prefill_batch), or a
            // branched read's prompt part and next branches.
            const RequestControl::Prefill::Batched batched = *staged.batched;
            staged.batched.reset();
            processed_prompt_tokens = batched.processed_prompt_tokens;
            if (!batched.complete) {
                return runtime::PrefillStepResult{
                    .summary                 = summary,
                    .processed_prompt_tokens = reported_tokens(),
                    .timing                  = timing.finish(),
                };
            }
            host_tokens[0] = batched.token;
            if (request.logprobs) { round_logprobs[0] = batched.logprob; }
            if (request.branches == nullptr) {
                return complete_prefill_step(sequence, request, summary, reported_tokens(), {}, false,
                                             timing);
            }
            // The step's round carries every branch's record; its token is the first branch's,
            // which no continuation follows.
            branch_round    = std::move(staged.branch_records);
            const bool tail = staged.branch_tail;
            runtime::PrefillStepResult step =
                complete_prefill_step(sequence, request, summary, reported_tokens(), {}, false, timing);
            if (!tail) { sequence.tail_hidden_valid = false; }
            step.round.branches = std::span<const runtime::RawTokenLogprob>(branch_round);
            return step;
        }
        if (staged.next_capture < staged.capture_groups.size() &&
            staged.capture_groups[staged.next_capture].frontier == staged.cursor) {
            // A capture before any prefill records the resumed state itself: a shared promotion of
            // the base, or a long anchor on an endpoint resumed in place, whose state is still the
            // endpoint's own image (planning/request_plan.cpp).
            const CaptureGroup& group = staged.capture_groups[staged.next_capture];
            const bool in_place = !sequence.state.fork_pending &&
                                  sequence.state.read == sequence.state.write;
            if (staged.cursor != staged.base || group.rewrite ||
                (group.long_anchor ? !in_place : !group.shared)) {
                throw std::logic_error(
                    "zero-prefill capture is neither a shared promotion nor an endpoint anchor");
            }
            if (++next_capture_offer_id_ == 0) { ++next_capture_offer_id_; }
            staged.pending_capture_offer = next_capture_offer_id_;
            return runtime::PrefillStepResult{
                .summary = summary,
                .timing  = timing.finish(),
            };
        }
        if (request.branches != nullptr && staged.cursor >= staged.prompt_tokens) {
            throw std::logic_error("a branched read's branches run only in shared passes");
        }
        // Prefill attention addresses its KV through the shared step table-row scalars. Another
        // lane's staging or capture can rebind them between this lane's steps, so every step
        // binds its own rows before any Prefill or MTP-bridge work.
        bind_sequence_kv(sequence);
        StateImageSelectors selectors = state_selectors(sequence);
        // Hybrid prefix cache taps (docs/maintainer/hybrid-prefix-cache-spec.md §7.1): an exact tap
        // splits the chunk at its frontier; any chunk boundary may realize a flexible tap, so the
        // continuation hidden is kept while the lane has taps left.
        const HybridLaneState* hybrid_lane =
            hybrid_ && sequence.lane < max_concurrency ? &hybrid_lanes_[sequence.lane] : nullptr;
        const auto hybrid_taps_left = [&]() {
            return hybrid_lane != nullptr && hybrid_lane->active && hybrid_lane->publish &&
                   hybrid_lane->next_tap < hybrid_lane->taps.size();
        };
        // The first exact tap past `after`.
        const auto next_hybrid_split =
            [&](std::uint32_t after) -> std::optional<runtime::prefix_cache::PlannedTap> {
            if (!hybrid_taps_left()) { return std::nullopt; }
            for (std::size_t tap = hybrid_lane->next_tap; tap < hybrid_lane->taps.size(); ++tap) {
                const runtime::prefix_cache::PlannedTap& planned = hybrid_lane->taps[tap];
                if (planned.placement == runtime::prefix_cache::TapPlacement::Exact &&
                    planned.position > after) {
                    return planned;
                }
            }
            return std::nullopt;
        };
        // An exact tap inside a text chunk is taken in the pass (TextContext::set_gdn_tap) instead
        // of splitting it, on one device and without a masked drafter, whose context in the
        // image would have to end at the tap too.
        const bool in_pass_taps =
            !staged.vision && !is_masked_draft_backend(speculative_backend) &&
            !(stage_runtime && stage_runtime->tensor_parallel);
        Tensor rewrite_capture_hidden;
        Tensor* rewrite_capture_hidden_ptr = nullptr;
        if (staged.next_capture < staged.capture_groups.size() || hybrid_taps_left()) {
            rewrite_capture_hidden = state_images->continuation_hidden_slot(selectors.destination);
            rewrite_capture_hidden_ptr = &rewrite_capture_hidden;
        }
        execution::PrefillContext schedule_state{
            {device, parameters, work, state_images->linear(0),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, stage_runtime.get(), rope_yarn, fast_prefill_kernel,
             mtp_attention_window, experts.get(), steering.get()},
            text_kv_view(sequence),
            mtp_kv_view(sequence),
            decoder->text_kv,
            decoder->mtp_cache(),
            dflash ? &*dflash : nullptr,
            staged.cursor,
            static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
            rewrite_capture_hidden_ptr,
            selectors.source,
            selectors.destination,
            staged.initial_mtp_extent,
            0};
        if (draft_sampling_config.data != nullptr) {
            schedule_state.draft_sampling = static_cast<const ops::SamplingConfig*>(
                draft_sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data);
        }
        // The first pass after a Host restore waits for each layer's copies (hybrid spec §6.5).
        // The chunk function takes the events itself: they are a view into the landing batch, and
        // the KV commits between chunks (the MTP bridge's among them) poll the cache, which frees
        // a batch that has landed. A landed batch yields no events; its copies are complete.
        schedule_state.take_layer_ready = [this, lane = sequence.lane] {
            return hybrid_take_restore_layers(lane);
        };
        arm_logprobs(request.logprobs);
        schedule_state.readout_count = arm_readout(request.readout_tokens);
        // This path reads prefill_hidden only after the chunk that finalizes the prompt, and a
        // scored prompt's after each of its chunks.
        schedule_state.last_layer_kv_only = !request.prompt_logprobs;
        // The first token leaves the device as soon as it is sampled. The drafter's work on the
        // prompt's end (its MTP pass or bridge and the initial proposals) finishes behind it, and
        // the initial drafts are taken when the lane's first round needs them. A Vision prompt's
        // media and pipeline stages wait for everything.
        const bool early_token = !staged.vision && stage_runtime == nullptr;
        bool token_left        = false;
        const auto send_first_token = [&] {
            copy_round_token();
            if (request.logprobs) {
                fetch_logprobs(1);
                fetch_readout(schedule_state.readout_count);
            }
            first_token_ready->record(device.stream);
            token_left = true;
        };
        if (early_token) {
            make_early_token_resources();
            schedule_state.first_token = send_first_token;
        }
        // A request without drafting leaves the drafter where its frontier stops it.
        const auto drafter_at = [&staged](std::uint32_t position) {
            return !staged.drafter_frontier || position < *staged.drafter_frontier;
        };
        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix && !drafter_at(staged.base)) {
            staged.mtp_bridge = MtpBridgeMode::None;
        }

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = sequence.tail_hidden;
            const execution::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            if (staged.vision) {
                execution::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                 bridge);
            } else {
                Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                const TokenId token = staged.prompt.token_ids[staged.base];
                CUDA_CHECK(cudaMemcpyAsync(bridge_token.data, &token, sizeof(token),
                                           cudaMemcpyHostToDevice, device.stream));
                execution::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                  bridge.position, bridge.rope_position, false);
            }
            sequence.mtp_kv_valid = staged.base;
            commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
            staged.mtp_bridge = MtpBridgeMode::None;
        }

        if (staged.cursor < staged.prompt_tokens) {
            // Across pipeline stages one call may run the rest of the prompt, chunk after chunk
            // with the stages overlapped, for as long as `proceed` lets it.
            const bool overlapped = proceed && max_tokens == 0 && hybrid_lane == nullptr &&
                                    !request.prompt_logprobs && prefill_overlap(parameters) > 1;
            std::uint32_t nominal = staged.prompt_tokens - staged.cursor;
            if (overlapped) {
                schedule_state.proceed = [&staged, &proceed](std::uint32_t completed) {
                    return proceed(completed - std::min(staged.hidden_replay_tokens, completed));
                };
            } else {
                nominal = std::min(prefill_chunk, nominal);
            }
            // A cap only shortens the step: the chunk's workspace and reservation stay planned.
            // A media item's span decides its own step.
            if (max_tokens != 0 && !staged.vision) { nominal = std::min(nominal, max_tokens); }
            const auto query = memory_query_span(staged.prompt);
            prepare_memory_statistics(sequence, static_cast<std::uint32_t>(query.begin),
                                      static_cast<std::uint32_t>(query.begin + query.count));
            if (kvmem_window_tokens && staged.pending_capture_offer == 0) {
                const auto lead = staged.prepare_mtp && staged.initial_mtp_extent
                                      ? staged.initial_mtp_extent - 1U
                                      : 0U;
                if (staged.prompt_tokens - staged.cursor <= nominal) {
                    nominal = std::min(nominal, kvmem_options.reserve_tokens - lead);
                }
                const auto chunk_end = std::min(staged.prompt_tokens, staged.cursor + nominal);
                const auto mapped_end =
                    std::min(capacity, chunk_end +
                                           (chunk_end == staged.prompt_tokens ? lead : 0U));
                if (!prepare_window(sequence, staged.cursor, mapped_end, false, true)) {
                    staged.waiting_for_storage = true;
                    staged.elapsed_seconds +=
                        std::chrono::duration<double>(Clock::now() - started).count();
                    return runtime::PrefillStepResult{.summary = summary,
                                                      .timing  = timing.finish()};
                }
                if (memory_io && !kvmem_options.disk_bytes && chunk_end < staged.prompt_tokens) {
                    // Optional look-ahead: a full I/O queue defers it to the next
                    // prepare_window join instead of failing the request.
                    try {
                        (void)prepare_memory_append(sequence, chunk_end,
                                                    std::min(staged.prompt_tokens,
                                                             chunk_end + prefill_chunk),
                                                    true);
                    } catch (const kvmem::MemoryError&) {
                    }
                }
            }
            schedule_state.execution.memory_statistics =
                memory_statistics ? &*memory_statistics : nullptr;
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            if (is_masked_draft_backend(speculative_backend)) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            std::uint32_t remaining          = nominal;
            std::uint32_t final_chunk_tokens = 0;
            bool finalized                   = false;
            while (remaining != 0) {
                // A prior chunk's window compression moved the resident window; the shift must be
                // current for this chunk's positions and MTP bridge. A chunk that reaches the
                // device window maps onto it (prepare_window's mapped_end), so the shift also
                // covers the overflow: the attention envelope then stays within the window.
                std::uint32_t shift = sequence.window.removed_tokens;
                if (kvmem_window_tokens != 0) {
                    const std::uint32_t frontier =
                        std::min<std::uint32_t>(staged.prompt_tokens,
                                                staged.cursor + std::min<std::uint32_t>(
                                                                    remaining, prefill_chunk));
                    if (frontier > capacity) { shift = std::max(shift, frontier - capacity); }
                }
                schedule_state.cache_position_shift = shift;
                if (staged.first_pass_sample_valid && staged.readout_probe_count == 0) {
                    staged.readout_probe_count = arm_readout(
                        std::span<const TokenId>(&staged.first_pass_sample, 1));
                }
                if (staged.readout_probe_count > 0) {
                    schedule_state.readout_count = staged.readout_probe_count;
                }
                schedule_state.text_kv_base           = staged.cursor;
                selectors                             = state_selectors(sequence);
                schedule_state.state_source_slot      = selectors.source;
                schedule_state.state_destination_slot = selectors.destination;
                schedule_state.dflash_kv_table_row =
                    sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend)
                                         : 0;
                const std::optional<runtime::prefix_cache::PlannedTap> hybrid_split =
                    next_hybrid_split(staged.cursor);
                if (staged.next_capture < staged.capture_groups.size() || hybrid_taps_left()) {
                    rewrite_capture_hidden =
                        state_images->continuation_hidden_slot(selectors.destination);
                    schedule_state.rewrite_checkpoint_hidden = &rewrite_capture_hidden;
                } else {
                    schedule_state.rewrite_checkpoint_hidden = nullptr;
                }

                const std::optional<std::uint32_t> capture_frontier =
                    staged.next_capture < staged.capture_groups.size()
                        ? std::optional<std::uint32_t>(
                              staged.capture_groups[staged.next_capture].frontier)
                        : std::nullopt;
                std::optional<std::uint32_t> split_frontier = capture_frontier;
                const auto memory_frontier = memory_checkpoint_frontier(
                    sequence, staged.prompt_tokens, request.allow_memory_reuse);
                if (memory_frontier > staged.cursor &&
                    (!split_frontier || memory_frontier < *split_frontier)) {
                    split_frontier = memory_frontier;
                }
                // Rewrite execution frontiers split prefill for the Legacy catalog's rewrite
                // checkpoints and execution provenance. The hybrid cache captures nothing there:
                // it keys resume points by content and splits only at its own exact taps, so
                // each split would be a whole extra pass over the model for nothing.
                const auto& rewrite_frontiers = staged.prompt.identity.rewrite_execution_frontiers;
                const auto rewrite_split =
                    hybrid_lane != nullptr && hybrid_lane->active
                        ? rewrite_frontiers.end()
                        : std::upper_bound(rewrite_frontiers.begin(), rewrite_frontiers.end(),
                                           staged.cursor);
                if (rewrite_split != rewrite_frontiers.end() &&
                    (!split_frontier || *rewrite_split < *split_frontier)) {
                    split_frontier = *rewrite_split;
                }
                if (staged.drafter_frontier && *staged.drafter_frontier > staged.cursor &&
                    *staged.drafter_frontier < staged.prompt_tokens &&
                    (!split_frontier || *staged.drafter_frontier < *split_frontier)) {
                    split_frontier = *staged.drafter_frontier;
                }
                // Exact taps inside the chunk are taken in the pass, up to kMaximumGdnTaps; the
                // chunk ends at the first one that is not, where it is realized as before.
                std::array<HybridPendingTap, execution::kMaximumGdnTaps> in_pass{};
                std::array<execution::GdnTap, execution::kMaximumGdnTaps> gdn_taps{};
                std::array<Tensor, execution::kMaximumGdnTaps> tap_hidden{};
                std::size_t in_pass_count = 0;
                if (hybrid_split) {
                    const std::uint32_t chunk_end =
                        std::min(staged.cursor + std::min(remaining, prefill_chunk),
                                 split_frontier.value_or(std::numeric_limits<std::uint32_t>::max()));
                    std::optional<runtime::prefix_cache::PlannedTap> tap = hybrid_split;
                    while (in_pass_taps && tap && tap->position < chunk_end &&
                           in_pass_count < execution::kMaximumGdnTaps) {
                        const std::optional<HybridPendingTap> reserved =
                            hybrid_in_pass_reserve(sequence, tap->position, tap->boundary);
                        if (!reserved) { break; }
                        const std::int32_t slot = state_store->physical_slot(reserved->image);
                        tap_hidden[in_pass_count] = state_images->continuation_hidden_slot(slot);
                        gdn_taps[in_pass_count]   = execution::GdnTap{
                              .frontier   = reserved->frontier,
                              .state_slot = slot,
                              .hidden     = &tap_hidden[in_pass_count]};
                        in_pass[in_pass_count++] = *reserved;
                        tap = next_hybrid_split(tap->position);
                    }
                    if (tap && (!split_frontier || tap->position < *split_frontier)) {
                        split_frontier = tap->position;
                    }
                }
                schedule_state.gdn_taps =
                    std::span<const execution::GdnTap>(gdn_taps.data(), in_pass_count);
                const auto release_in_pass = [&]() noexcept {
                    for (std::size_t i = 0; i < in_pass_count; ++i) {
                        hybrid_in_pass_release(in_pass[i]);
                    }
                    in_pass_count = 0;
                };
                const bool drafter = drafter_at(staged.cursor);
                // When every masked drafter layer uses a bounded sliding window and this entire
                // chunk expires before the next checkpoint or prompt end, skip capturing and
                // projecting its context K/V (the logical frontier still advances below).
                bool skip_expired_dflash = false;
                if (drafter && is_masked_draft_backend(speculative_backend) && dflash &&
                    in_pass_count == 0) {
                    const auto& draft = parameters.model.config().draft;
                    if (draft && draft->sliding_window &&
                        draft->local_layer_count() == draft->num_hidden_layers) {
                        const std::uint32_t chunk_end = std::min(
                            staged.cursor + std::min(remaining, prefill_chunk),
                            split_frontier.value_or(std::numeric_limits<std::uint32_t>::max()));
                        std::uint32_t next_use = split_frontier.value_or(staged.prompt_tokens);
                        if (hybrid_lane != nullptr && hybrid_lane->active && hybrid_lane->publish &&
                            hybrid_lane->next_tap < hybrid_lane->taps.size()) {
                            const auto& next_tap = hybrid_lane->taps[hybrid_lane->next_tap];
                            next_use = std::min(next_use, next_tap.position);
                            if (next_tap.placement !=
                                    runtime::prefix_cache::TapPlacement::Exact &&
                                staged.prompt_tokens - chunk_end <= prefill_chunk) {
                                next_use = std::min(next_use, chunk_end);
                            }
                        }
                        const std::uint64_t window = *draft->sliding_window;
                        if (std::uint64_t(chunk_end) + window <= std::uint64_t(next_use)) {
                            skip_expired_dflash = true;
                            // Overlapped chunks go on to the last one that expires too.
                            if (overlapped) {
                                const std::uint64_t expired = next_use - window - staged.cursor;
                                remaining = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                    remaining, expired - expired % prefill_chunk));
                            }
                        }
                    }
                }
                schedule_state.drafter = drafter && !skip_expired_dflash;
                // A branched read never samples its prompt: its branches run in shared passes.
                const bool final_candidate = staged.cursor + remaining == staged.prompt_tokens &&
                                             request.branches == nullptr;
                execution::PrefillChunkResult result;
                timing.pause();
                try {
                if (staged.vision) {
                    if (!workspace_plan.vision) {
                        throw std::logic_error("active Vision prefill lost its workspace plan");
                    }
                    // An overlay window borrows its encode workspace outside this allocation.
                    if (workspace_plan.vision_resident) {
                        mark_workspace_usage(workspace_plan.vision->capacity_bytes);
                    }
                    result = execution::prefill_multimodal_chunk(schedule_state, staged.prompt,
                                                                 *staged.vision, remaining,
                                                                 split_frontier, final_candidate);
                } else {
                    result = execution::prefill_text_chunk(
                        schedule_state, std::span<const TokenId>(staged.prompt.token_ids),
                        remaining, split_frontier, final_candidate);
                }
                } catch (...) {
                    release_in_pass();
                    throw;
                }
                schedule_state.gdn_taps = {};
                timing.include(result.timing);
                timing.resume_post();
                if (result.processed_tokens == 0 || result.processed_tokens > remaining) {
                    throw std::logic_error("ordinary prefill chunk made invalid progress");
                }
                if (kvmem_options.verify_transfers) {
                    std::fprintf(stderr,
                                 "KVMEM_CHUNK begin=%u end=%u replay=%d firstpass=%d\n",
                                 staged.cursor, staged.cursor + result.processed_tokens,
                                 int(sequence.window.query_replay_active),
                                 int(!sequence.window.query_replayed));
                }
                if (staged.vision) { staged.vision->release_encoded_media_payloads(); }
                if (request.prompt_logprobs) {
                    score_prompt_chunk(request, staged.prompt.token_ids, staged.cursor, result);
                }
                commit_memory_statistics(sequence, staged.cursor,
                                         staged.cursor + result.processed_tokens);
                staged.cursor += result.processed_tokens;
                processed_prompt_tokens += result.processed_tokens;
                remaining -= result.processed_tokens;
                chunks += result.chunks;
                final_chunk_tokens     = result.last_chunk_tokens;
                sequence.text_kv_valid = staged.cursor;
                if (staged.prepare_mtp && drafter) { sequence.mtp_kv_valid = staged.cursor; }
                if (is_masked_draft_backend(speculative_backend) && drafter) {
                    sequence.dflash_context_frontier = staged.cursor;
                }
                commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));

                // Prompt transitions are canonical immediately. If this was the first write after
                // an immutable source, close the Fork before potentially freezing a new rewrite.
                settle_state_fork(sequence);
                if (sequence.window.query_begin != 0 &&
                    staged.cursor == sequence.window.query_begin &&
                    (!sequence.window.prefix_checkpoint ||
                     sequence.window.prefix_checkpoint->prefix.size() != staged.cursor)) {
                    capture_memory_prefix(sequence, result.processed_tokens);
                }
                if (result.tapped) {
                    for (std::size_t i = 0; i < in_pass_count; ++i) {
                        hybrid_in_pass_keep(sequence, in_pass[i]);
                    }
                    in_pass_count = 0;
                } else {
                    release_in_pass();
                }
                if (hybrid_lane != nullptr && !result.finalized) {
                    // A branched read's frontier is a tap position too (its branches follow it).
                    hybrid_after_prefill_chunk(sequence, staged.cursor,
                                               staged.prompt_tokens +
                                                   (request.branches != nullptr ? 1U : 0U));
                }
                const bool reached_capture = capture_frontier && staged.cursor == *capture_frontier;
                if (reached_capture) {
                    if (result.finalized) {
                        // The prompt-frontier state becomes publishable only after the generated
                        // Begin token is committed. commit() emits the offer for this group.
                    } else {
                        staged.elapsed_seconds +=
                            std::chrono::duration<double>(Clock::now() - started).count();
                        if (++next_capture_offer_id_ == 0) { ++next_capture_offer_id_; }
                        staged.pending_capture_offer = next_capture_offer_id_;
                        return runtime::PrefillStepResult{
                            .summary                 = summary,
                            .processed_prompt_tokens = reported_tokens(),
                            .chunks                  = chunks,
                            .timing                  = timing.finish(),
                        };
                    }
                }

                // Overlapped chunks end where the stages must drain or the Engine is wanted.
                finalized = result.finalized;
                if (finalized || remaining == 0 || overlapped) { break; }
            }

            if (!finalized) {
                if (staged.cursor == staged.prompt_tokens && request.branches == nullptr) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                return runtime::PrefillStepResult{
                    .summary                 = summary,
                    .processed_prompt_tokens = reported_tokens(),
                    .chunks                  = chunks,
                    .timing                  = timing.finish(),
                };
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            // The query is complete: admit its retrieval set before the first decode round, so a
            // long prompt's resident window follows the question rather than pure recency. This
            // is the only point where the whole prompt and the whole query are both committed.
            if (kvmem_window_tokens && staged.pending_capture_offer == 0 &&
                !sequence.window.query_replayed && sequence.window.query_tokens != 0 &&
                sequence.window.query_tokens ==
                    sequence.window.query_end - sequence.window.query_begin) {
                if (kvmem_options.verify_transfers) {
                    // The first pass already sampled this prompt frontier. The replay must
                    // reproduce the same next token from the restored state and window.
                    std::fprintf(stderr, "KVMEM_FIRSTPASS_SAMPLE token=%d prompt=%u\n",
                                 static_cast<int>(host_tokens[0]), staged.prompt_tokens);
                }
                staged.first_pass_sample         = host_tokens[0];
                staged.first_pass_sample_valid   = true;
                if (memory_query_probe(sequence, staged.prompt_tokens) &&
                    rewind_memory_query(sequence)) {
                    const auto completed = reported_tokens();
                    staged.cursor = sequence.window.query_begin;
                    staged.hidden_replay_tokens += staged.prompt_tokens - staged.cursor;
                    staged.elapsed_seconds +=
                        std::chrono::duration<double>(Clock::now() - started).count();
                    return runtime::PrefillStepResult{
                        .summary                 = summary,
                        .processed_prompt_tokens = completed,
                        .timing                  = timing.finish()};
                }
                prepare_window(sequence, staged.cursor, staged.prompt_tokens, true, false);
            }
            // The query's retrieval scores become LRFU history for the next request: commit
            // the round and carry it into every checkpoint that covers the accepted input.
            if (kvmem_window_tokens && sequence.window.selector) {
                const bool committed = sequence.window.selector->commit_retrieval_round();
                if (committed) {
                    const auto history = sequence.window.selector->retrieval_checkpoint();
                    for (const auto kind : kKvmemCheckpointKinds) {
                        auto& slot = memory_checkpoint_slot(sequence.window, kind);
                        if (slot && slot->prefix.size() >= staged.prompt_tokens) {
                            slot->history = history;
                        }
                    }
                }
            }
            timing.resume_submit();
            // The model's own output begins past the finalized prompt; decode observations
            // use this to recognize generated rows in the recall graph.
            sequence.window.output_begin = staged.prompt_tokens;
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(final_chunk_tokens) - 1, 1));
        } else {
            mark_workspace_usage(workspace_plan.ordinary_round);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            execution::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                          checked_i32(staged.prompt_tokens, "sample position"),
                                          ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (early_token) { send_first_token(); }
            if (staged.prepare_mtp && drafter_at(staged.base)) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill);
                const auto bridge_rope =
                    prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                execution::mtp_bridge_and_propose(
                    schedule_state, io.token, sequence.tail_hidden,
                    checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                    bridge_rope, staged.initial_mtp_extent != 0);
                sequence.mtp_kv_valid = staged.prompt_tokens;
                commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
                staged.mtp_bridge = MtpBridgeMode::None;
            }
        }

        if (!token_left) {
            copy_round_token();
            if (request.logprobs) {
                fetch_logprobs(1);
                fetch_readout(schedule_state.readout_count);
            }
        }
        const std::uint32_t draft_count = staged.prepare_mtp ? staged.initial_mtp_extent : 0U;
        std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> initial_drafts{};
        const bool drafts_pending = token_left && draft_count != 0;
        if (drafts_pending) {
            auto* row = static_cast<TokenId*>(initial_drafts_host->data()) +
                        static_cast<std::size_t>(sequence.lane) * qwen3_5::kMtpDecodeMaximumDrafts;
            CUDA_CHECK(cudaMemcpyAsync(row, io.mtp->draft_tokens.data, draft_count * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, device.stream));
            initial_drafts_ready[sequence.lane].record(device.stream);
        } else if (draft_count != 0) {
            CUDA_CHECK(cudaMemcpyAsync(initial_drafts.data(), io.mtp->draft_tokens.data,
                                       draft_count * sizeof(TokenId), cudaMemcpyDeviceToHost,
                                       device.stream));
        }
        timing.begin_wait();
        if (token_left) {
            first_token_ready->synchronize();
        } else {
            device.synchronize();
        }
        timing.end_wait();
        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        if (staged.readout_probe_count > 0) {
            fetch_readout(staged.readout_probe_count);
            device.synchronize();
        }
        if (request.logprobs) {
            round_logprobs[0] = fetched_logprob(0, host_tokens[0]);
            attach_readout(round_logprobs[0], schedule_state.readout_count);
        }
        runtime::PrefillStepResult step = complete_prefill_step(
            sequence, request, summary, reported_tokens(),
            std::span<const TokenId>(initial_drafts.data(), draft_count), drafts_pending, timing);
        step.chunks = chunks;
        return step;
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        const std::uint32_t lane = sequence.lane;
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        throw;
    }
}

void ProgramImpl::score_prompt_chunk(RequestControl& request, std::span<const TokenId> tokens,
                                     std::uint32_t chunk_begin,
                                     const execution::PrefillChunkResult& result) {
    if (!prompt_scores || workspace_plan.prompt_score == 0) {
        throw std::logic_error("Program was not constructed for prompt scoring");
    }
    // prefill_hidden holds the call's last chunk; a scored prompt's calls run one chunk each. The
    // first token has a record of its own, and every row then predicts the token after it.
    if (result.chunks != 1 || result.last_chunk_tokens != result.processed_tokens ||
        request.prompt_scored != (chunk_begin == 0 ? 0U : chunk_begin + 1U) ||
        chunk_begin + result.processed_tokens > tokens.size()) {
        throw std::logic_error("a scored prompt's chunk does not continue its records");
    }
    if (chunk_begin == 0) {
        request.prompt_records.push_back(runtime::PromptScores::first(tokens.front()));
    }
    // The prompt's last row predicts the first generated token, which its round reads.
    const auto predicting = static_cast<std::uint32_t>(
        std::min<std::size_t>(result.processed_tokens, tokens.size() - 1U - chunk_begin));
    const DType logits_dtype = execution::target_logits_dtype(parameters.text.output_head);
    const std::size_t before = request.prompt_records.size();
    for (std::uint32_t column = 0; column < predicting; column += kPromptScoreTile) {
        const auto columns =
            static_cast<std::int32_t>(std::min(kPromptScoreTile, predicting - column));
        work.reset();
        mark_workspace_usage(workspace_plan.prompt_score);
        Tensor logits = work.alloc(
            logits_dtype, {execution::dimension(parameters.model.config().text.vocab_size), columns});
        execution::project(prefill_hidden.slice(1, static_cast<std::int32_t>(column), columns),
                           parameters.text.output_head, logits, work, device.stream);
        prompt_scores->read(logits,
                            tokens.subspan(chunk_begin + column + 1U,
                                           static_cast<std::size_t>(columns)),
                            device.stream, request.prompt_records);
    }
    work.reset();
    request.prompt_scored += static_cast<std::uint32_t>(request.prompt_records.size() - before) +
                             (chunk_begin == 0 ? 1U : 0U);
}

runtime::PrefillStepResult ProgramImpl::complete_prefill_step(
    SequenceState& sequence, RequestControl& request, const runtime::BeginSummary& summary,
    std::uint32_t processed_prompt_tokens, std::span<const TokenId> initial_drafts,
    bool drafts_pending, runtime::ExecutionTimingRecorder& timing) {
    RequestControl::Prefill& staged   = *request.prefill;
    if (staged.first_pass_sample_valid && sequence.window.query_replayed) {
        // The replay reports the first pass token's probability under the admitted window. A
        // near-tied instruction/answer choice keeps the authoritative first pass token; a
        // clearly better replay token (genuine recall) wins.
        bool publish_first = true;
        float probe_logprob = 0.0f;
        bool probed         = false;
        // The artifact answers a recall probe with a restating first token ("The user said/asked
        // ...") when the context carries the answer, and with a first-person refusal starter
        // ("I ...") when it does not. A replay whose admitted window found the answer proposes a
        // different, content-bearing start: trust it when the first pass starts at the refusal
        // token. Otherwise the first pass's unrolled-context choice stands.
        constexpr TokenId kRefusalReplyToken = 40;
        if (staged.readout_probe_count > 0 && readout_host) {
            runtime::RawTokenLogprob probe;
            attach_readout(probe, staged.readout_probe_count);
            probe_logprob = probe.readout_values[0];
            probed        = true;
        }
        if (staged.first_pass_sample == kRefusalReplyToken &&
            host_tokens[0] != staged.first_pass_sample) {
            publish_first = false;
        }
        if (kvmem_options.verify_transfers) {
            std::fprintf(stderr,
                         "KVMEM_SAMPLE_PROBE first=%d replay=%d lp_first=%.4f probed=%d "
                         "publish_first=%d\n",
                         static_cast<int>(staged.first_pass_sample),
                         static_cast<int>(host_tokens[0]), static_cast<double>(probe_logprob),
                         int(probed), int(publish_first));
        }
        if (publish_first) { host_tokens[0] = staged.first_pass_sample; }
        staged.first_pass_sample      = 0;
        staged.first_pass_sample_valid = false;
        staged.readout_probe_count    = 0;
    }
    if (kvmem_options.verify_transfers) {
        std::fprintf(stderr, "KVMEM_FINAL_SAMPLE token=%d replayed=%d hidden_replay=%u\n",
                     static_cast<int>(host_tokens[0]), int(sequence.window.query_replayed),
                     staged.hidden_replay_tokens);
    }
    const double vision_seconds       = staged.vision ? staged.vision->elapsed_seconds() : 0.0;
    const std::uint32_t prompt_tokens = staged.prompt_tokens;
    // The bounded query replay is complete: prefill feedback observation resumes for
    // the generated suffix and for every later request on this sequence.
    sequence.window.query_replay_active = false;

    if (!license_tokens(std::span<TokenId>(host_tokens, 1))) {
        throw runtime::NumericalFault("the model produced non-finite logits at the end of a prompt");
    }
    if (sequence.ledger.size() != prompt_tokens) {
        throw std::logic_error("candidate token ledger does not match prompt length");
    }
    sequence.ledger.push_back(host_tokens[0]);
    sequence.prefix_identity.append_generated(1, sequence.rope_delta);
    sequence.prefix_digests.append_generated(std::span<const TokenId>(host_tokens, 1),
                                             sequence.rope_delta);
    sequence.text_kv_valid = prompt_tokens;
    if (staged.prepare_mtp) {
        if (!staged.drafter_frontier && sequence.mtp_kv_valid != prompt_tokens) {
            throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
        }
        sequence.mtp_draft_count = static_cast<std::uint32_t>(initial_drafts.size());
        std::copy(initial_drafts.begin(), initial_drafts.end(), sequence.mtp_drafts.begin());
        sequence.mtp_drafts_pending = drafts_pending;
    } else if (is_masked_draft_backend(speculative_backend) && !staged.drafter_frontier &&
               sequence.dflash_context_frontier != prompt_tokens) {
        throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
    }
    sequence.tail_hidden_valid      = true;
    request.timings.vision_seconds  = vision_seconds;
    request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
    if (staged.vision) {
        const execution::VisionOverlayWindowStats overlay = staged.vision->overlay_stats();
        request.timings.overlay_windows           = overlay.windows;
        request.timings.overlay_exclusive_windows = overlay.exclusive_windows;
        request.timings.overlay_window_seconds    = overlay.window_seconds;
        request.timings.overlay_evict_seconds     = overlay.evict_seconds;
        request.timings.overlay_restore_seconds   = overlay.restore_seconds;
        request.timings.overlay_evicted_bytes     = overlay.evicted_bytes;
        request.timings.overlay_staged_bytes      = overlay.staged_bytes;
    }
    staged.prompt.release_all_media_payloads();
    if (staged.vision) { staged.vision->retire_handoff(); }

    const bool prompt_frontier_capture =
        staged.next_capture < staged.capture_groups.size() &&
        staged.capture_groups[staged.next_capture].frontier == prompt_tokens;
    if (!prompt_frontier_capture) { request.prefill.reset(); }
    request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                         .base_E        = 0,
                                         .base_S        = 0,
                                         .prompt_tokens = prompt_tokens,
                                         .produced      = 1};
    request.lifecycle = Lifecycle::Pending;
    return runtime::PrefillStepResult{
        .summary = summary,
        .round   = runtime::GeneratedRound{
            .tokens   = std::span<const TokenId>(host_tokens, 1),
            .logprobs = request.logprobs
                            ? std::span<const runtime::RawTokenLogprob>(round_logprobs.data(), 1)
                            : std::span<const runtime::RawTokenLogprob>{},
        },
        .processed_prompt_tokens = processed_prompt_tokens,
        .complete                = true,
        .timing                  = timing.finish(),
    };
}

std::optional<PrefillBatchUnit> ProgramImpl::prefill_batch_unit(std::uint32_t lane) const {
    if (lane >= max_concurrency || stage_runtime || prefill_hidden.data == nullptr ||
        !round_host) {
        return std::nullopt;
    }
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return std::nullopt; }
    const RequestControl::Prefill& staged = *request.prefill;
    const SequenceState& sequence         = active_sequence(lane);
    const bool branched                   = request.branches != nullptr;
    const std::uint32_t remaining =
        staged.prompt_tokens - std::min(staged.cursor, staged.prompt_tokens);
    // A branched read's one capture lies at its prompt frontier and is offered with its Begin.
    const std::size_t captures_left = staged.capture_groups.size() - staged.next_capture;
    const bool frontier_capture_only =
        branched && captures_left == 1 &&
        staged.capture_groups[staged.next_capture].frontier == staged.prompt_tokens;
    // Only a text prompt's last chunk with nothing that splits or extends the pass: no capture,
    // bridge, drafter work or exact tap ahead of the cursor. A grammar's first mask is already in
    // the lane's sampling record (install_sampling), which the pass samples its row with.
    if (staged.batched || request.prompt_logprobs || staged.pending_capture_offer != 0 ||
        staged.vision ||
        staged.prompt.has_media() || sequence.rope_delta != 0 || remaining > prefill_chunk ||
        (remaining == 0 && !branched) || (captures_left != 0 && !frontier_capture_only) ||
        staged.initial_mtp_extent != 0) {
        return std::nullopt;
    }
    if (remaining != 0) {
        const bool drafter = !staged.drafter_frontier || staged.cursor < *staged.drafter_frontier;
        if (drafter && speculative_backend != SpeculativeBackend::None) { return std::nullopt; }
        if (staged.mtp_bridge != MtpBridgeMode::None &&
            !(staged.mtp_bridge == MtpBridgeMode::BeforeSuffix && staged.drafter_frontier &&
              staged.base >= *staged.drafter_frontier)) {
            return std::nullopt;
        }
        const HybridLaneState* hybrid_lane = hybrid_ ? &hybrid_lanes_[lane] : nullptr;
        if (hybrid_lane != nullptr && hybrid_lane->active) {
            if (hybrid_lane->publish) {
                for (std::size_t tap = hybrid_lane->next_tap; tap < hybrid_lane->taps.size();
                     ++tap) {
                    const runtime::prefix_cache::PlannedTap& planned = hybrid_lane->taps[tap];
                    if (planned.placement == runtime::prefix_cache::TapPlacement::Exact &&
                        planned.position > staged.cursor &&
                        planned.position < staged.prompt_tokens) {
                        return std::nullopt;
                    }
                }
            }
        } else {
            const auto& rewrite_frontiers = staged.prompt.identity.rewrite_execution_frontiers;
            const auto rewrite_split =
                std::upper_bound(rewrite_frontiers.begin(), rewrite_frontiers.end(), staged.cursor);
            if (rewrite_split != rewrite_frontiers.end() && *rewrite_split < staged.prompt_tokens) {
                return std::nullopt;
            }
        }
    }
    PrefillBatchUnit unit{
        .tokens = remaining, .segments = remaining != 0 ? 1U : 0U, .branched = branched};
    if (branched) {
        // The branches that fit one pass after the prompt part, in order.
        for (std::size_t branch = staged.next_branch; branch < request.branches->size(); ++branch) {
            const auto length =
                static_cast<std::uint32_t>((*request.branches)[branch].tokens.size());
            if (length > prefill_chunk - unit.tokens ||
                unit.segments == execution::kMaximumPrefillSegments) {
                break;
            }
            unit.tokens += length;
            ++unit.segments;
        }
        if (unit.segments == 0) { return std::nullopt; }
    }
    return unit;
}

runtime::ExecutionTiming
ProgramImpl::advance_prefill_batch(std::span<const std::uint32_t> lanes,
                                   runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (lanes.empty() || lanes.size() > max_concurrency) {
        throw std::invalid_argument("batched prefill needs one to max-concurrency lanes");
    }
    std::array<PrefillBatchUnit, kMaximumConcurrency> units{};
    std::uint64_t seen     = 0;
    std::uint32_t columns  = 0;
    std::uint32_t segments = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane                   = lanes[row];
        const std::optional<PrefillBatchUnit> unit = prefill_batch_unit(lane);
        if (!unit || (seen & (1ULL << lane)) != 0) {
            throw std::logic_error("batched prefill lane cannot join the pass");
        }
        seen |= 1ULL << lane;
        units[row] = *unit;
        columns += unit->tokens;
        segments += unit->segments;
    }
    if (columns > prefill_chunk || segments > execution::kMaximumPrefillSegments) {
        throw std::logic_error("batched prefill exceeds one prefill chunk");
    }
    const auto started = Clock::now();
    try {
        // Each lane's prompt part (its rest of the prompt) and, for a branched read, its next
        // branches: blocks over the prompt frontier that start from the state the prompt part
        // leaves and keep nothing.
        struct LanePass {
            std::uint32_t prompt    = 0;
            std::int32_t prompt_end = 0;
            std::size_t branches    = 0;
            std::size_t first_row   = 0;
            StateImageSelectors selectors{};
        };

        std::array<LanePass, kMaximumConcurrency> passes{};
        std::vector<execution::PrefillSegment> pass_segments;
        pass_segments.reserve(segments);
        std::int32_t column = 0;
        std::size_t outputs = 0;
        bool logprobs       = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane              = lanes[row];
            SequenceState& sequence               = active_sequence(lane);
            RequestControl& request               = requests[lane];
            const RequestControl::Prefill& staged = *request.prefill;
            LanePass& pass                        = passes[row];
            bind_sequence_kv(sequence);
            pass.selectors = state_selectors(sequence);
            pass.prompt    = staged.prompt_tokens - staged.cursor;
            pass.first_row = outputs;
            const auto kv_row =
                static_cast<std::int32_t>(text_kv_addresses->bound_row(sequence.kv->text));
            const auto* sampling = static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(lane), 1).data);
            const bool branched = request.branches != nullptr;
            if (request.readout_tokens.size() > kMaximumReadoutTokens) {
                throw std::logic_error("readout token ids exceed the round buffer");
            }
            if (pass.prompt != 0) {
                pass_segments.push_back(execution::PrefillSegment{
                    .ids = std::span<const int>(staged.prompt.token_ids)
                               .subspan(staged.cursor, pass.prompt),
                    .begin                  = staged.cursor,
                    .kv_table_row           = kv_row,
                    .state_source_slot      = pass.selectors.source,
                    .state_destination_slot = pass.selectors.destination,
                    .state_edge_slot        = pass.selectors.destination,
                    .output                 = branched ? execution::SegmentOutput::None
                                                       : execution::SegmentOutput::Sample,
                    .sampling               = sampling,
                    .readout                = branched ? std::span<const std::int32_t>{}
                                                       : std::span<const std::int32_t>(request.readout_tokens),
                });
                column += static_cast<std::int32_t>(pass.prompt);
                pass.prompt_end = column;
                if (!branched) { ++outputs; }
            }
            if (branched) {
                pass.branches = units[row].segments - (pass.prompt != 0 ? 1U : 0U);
                // A block reads the prompt's state where the prompt part leaves it: the lane's
                // destination after that part, its read image when the prompt is complete.
                const std::int32_t block_source =
                    pass.prompt != 0 ? pass.selectors.destination : pass.selectors.source;
                std::uint32_t widest = 0;
                for (std::size_t b = 0; b < pass.branches; ++b) {
                    const runtime::ReadBranch& branch = (*request.branches)[staged.next_branch + b];
                    widest = std::max(widest, static_cast<std::uint32_t>(branch.tokens.size()));
                    if (branch.readout_tokens.size() > kMaximumReadoutTokens) {
                        throw std::logic_error("branch readout token ids exceed the round buffer");
                    }
                    pass_segments.push_back(execution::PrefillSegment{
                        .ids                    = std::span<const int>(branch.tokens),
                        .begin                  = staged.prompt_tokens,
                        .kv_table_row           = kv_row,
                        .state_source_slot      = block_source,
                        .state_destination_slot = -1,
                        .state_edge_slot        = pass.selectors.destination,
                        .output                 = execution::SegmentOutput::Read,
                        .sampling               = sampling,
                        .readout = std::span<const std::int32_t>(branch.readout_tokens),
                    });
                    column += static_cast<std::int32_t>(branch.tokens.size());
                    ++outputs;
                }
                // The blocks' K/V rows past the frontier are scratch within the lane's lease.
                ensure_sequence_kv_mapped(sequence, staged.prompt_tokens + widest, 0);
            }
            logprobs = logprobs || request.logprobs;
            // A Host restore still landing: the shared pass waits for all of its layers.
            for (const cudaEvent_t ready : hybrid_take_restore_layers(lane)) {
                CUDA_CHECK(cudaStreamWaitEvent(device.stream, ready, 0));
            }
        }
        mark_workspace_usage(workspace_plan.text_prefill);
        arm_logprobs(logprobs);
        constexpr std::size_t rows_capacity = execution::kMaximumPrefillSegments;
        constexpr auto top_k                = static_cast<std::size_t>(ops::kLogprobTopK);
        constexpr auto readouts = static_cast<std::size_t>(ops::kReadoutLogprobsMaximum);
        static_assert(kMaximumReadoutTokens <= readouts);
        if (!prefill_batch_host) {
            prefill_batch_host.emplace(rows_capacity *
                                       (sizeof(std::int32_t) + top_k * sizeof(std::int32_t) +
                                        top_k * sizeof(float) + readouts * sizeof(float)));
        }
        auto* host_base   = static_cast<unsigned char*>(prefill_batch_host->data());
        auto* out_tokens  = reinterpret_cast<std::int32_t*>(host_base);
        auto* out_ids     = out_tokens + rows_capacity;
        auto* out_values  = reinterpret_cast<float*>(out_ids + rows_capacity * top_k);
        auto* out_readout = out_values + rows_capacity * top_k;

        const SequenceState& first = active_sequence(lanes.front());
        execution::TextContext card(device, parameters, work, text_kv_view(first),
                                    state_images->linear(0), io, prefill_hidden, prefill_chunk,
                                    pass_segments.front().begin, qwen3_5::PagedKVCacheView{},
                                    &decoder->text_kv, nullptr);
        card.set_expert_runtime(experts.get());
        card.set_steering(steering.get());
        card.set_rope_yarn(rope_yarn);
        card.set_fast_prefill_kernel(fast_prefill_kernel);
        card.set_gdn_state_action(execution::GdnStateAction::UpdateInPlace, nullptr);
        timing.pause();
        const execution::PrefillChunkResult result =
            card.prefill_final_batch(std::span<const execution::PrefillSegment>(pass_segments),
                                     execution::PrefillBatchHost{.tokens     = out_tokens,
                                                                 .top_ids    = out_ids,
                                                                 .top_values = out_values,
                                                                 .readout    = out_readout});
        timing.include(result.timing);
        timing.resume_post();

        // A row's logprob record from the pass's host outputs (prefill_final_batch synchronized).
        const auto record = [&](std::size_t row, std::size_t readout_count) {
            const auto token = static_cast<TokenId>(out_tokens[row]);
            runtime::RawTokenLogprob out{.id = token, .logprob = kLogprobSentinel};
            for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
                out.top_ids[k]    = out_ids[row * top_k + k];
                out.top_values[k] = out_values[row * top_k + k];
                if (out.top_ids[k] == token) { out.logprob = out.top_values[k]; }
            }
            std::copy_n(out_readout + row * readouts, readout_count, out.readout_values.begin());
            out.readout_count = static_cast<std::uint32_t>(readout_count);
            return out;
        };

        // Each prompt part's state and KV now reach its prompt frontier; its continuation hidden
        // is the part's last column. A branched read's frontier state is the hybrid cache's
        // explicit tap there.
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const LanePass& pass            = passes[row];
            SequenceState& sequence         = active_sequence(lanes[row]);
            RequestControl& request         = requests[lanes[row]];
            RequestControl::Prefill& staged = *request.prefill;
            if (pass.prompt == 0) { continue; }
            staged.cursor          = staged.prompt_tokens;
            sequence.text_kv_valid = staged.cursor;
            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            settle_state_fork(sequence);
            const Tensor last = prefill_hidden.slice(1, pass.prompt_end - 1, 1);
            copy_tail(sequence, last);
            if (request.branches != nullptr) {
                staged.branch_tail = true;
                Tensor continuation =
                    state_images->continuation_hidden_slot(pass.selectors.destination);
                CUDA_CHECK(cudaMemcpyAsync(continuation.data, last.data, last.bytes(),
                                           cudaMemcpyDeviceToDevice, device.stream));
                if (hybrid_) {
                    hybrid_after_prefill_chunk(sequence, staged.prompt_tokens,
                                               staged.prompt_tokens + 1U);
                }
            }
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();

        const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const LanePass& pass            = passes[row];
            RequestControl& request         = requests[lanes[row]];
            RequestControl::Prefill& staged = *request.prefill;
            RequestControl::Prefill::Batched batched{.processed_prompt_tokens = pass.prompt};
            if (request.branches == nullptr) {
                batched.token = static_cast<TokenId>(out_tokens[pass.first_row]);
                if (request.logprobs) {
                    batched.logprob = record(pass.first_row, request.readout_tokens.size());
                }
            } else {
                for (std::size_t b = 0; b < pass.branches; ++b) {
                    const runtime::ReadBranch& branch = (*request.branches)[staged.next_branch];
                    staged.branch_records.push_back(
                        record(pass.first_row + b, branch.readout_tokens.size()));
                    ++staged.next_branch;
                }
                batched.complete = staged.next_branch == request.branches->size();
                if (batched.complete) {
                    batched.token   = staged.branch_records.front().id;
                    batched.logprob = staged.branch_records.front();
                }
            }
            staged.elapsed_seconds += elapsed;
            staged.batched = batched;
        }
        return timing.finish();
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
