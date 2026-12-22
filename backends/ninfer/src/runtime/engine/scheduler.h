#pragma once

#include "ninfer/base.h"
#include "runtime/contract/execution.h"
#include "runtime/engine/admission_policy.h"
#include "runtime/engine/prefill_policy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {

template <class Request>
class Scheduler {
public:
    using RequestPtr     = std::shared_ptr<Request>;
    using SequenceHandle = typename Request::SequenceHandle;

    enum class ExecutionAction : std::uint8_t {
        Prefill,
        Decode,
        Wait,
    };

    class AdmissionGrant {
    public:
        AdmissionGrant(AdmissionGrant&&) noexcept            = default;
        AdmissionGrant& operator=(AdmissionGrant&&) noexcept = default;
        AdmissionGrant(const AdmissionGrant&)                = delete;
        AdmissionGrant& operator=(const AdmissionGrant&)     = delete;

        [[nodiscard]] std::uint64_t request_id() const noexcept { return request_id_; }

        [[nodiscard]] BackfillClass backfill_class() const noexcept { return backfill_class_; }

        [[nodiscard]] std::uint64_t protection_epoch() const noexcept { return protection_epoch_; }

        [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept {
            return resource_revision_;
        }

        [[nodiscard]] std::uint64_t service_work_quanta() const noexcept {
            return service_work_quanta_;
        }

    private:
        AdmissionGrant(std::uint64_t request_id, BackfillClass backfill_class,
                       std::uint64_t protection_epoch, ProgramResourceRevision resource_revision,
                       std::uint64_t service_work_quanta) noexcept
            : request_id_(request_id), backfill_class_(backfill_class),
              protection_epoch_(protection_epoch), resource_revision_(resource_revision),
              service_work_quanta_(service_work_quanta) {}

        std::uint64_t request_id_       = 0;
        BackfillClass backfill_class_   = BackfillClass::None;
        std::uint64_t protection_epoch_ = 0;
        ProgramResourceRevision resource_revision_;
        std::uint64_t service_work_quanta_ = 0;

        friend class Scheduler;
    };

    class FifoSnapshot {
    public:
        [[nodiscard]] bool empty() const noexcept { return requests_.empty(); }

        [[nodiscard]] const RequestPtr& head() const {
            if (requests_.empty()) { throw std::logic_error("FIFO snapshot has no head"); }
            return requests_.front();
        }

        [[nodiscard]] std::span<const RequestPtr> backfill_candidates() const noexcept {
            if (requests_.size() <= 1) { return {}; }
            return {requests_.data() + 1, requests_.size() - 1};
        }

    private:
        explicit FifoSnapshot(const std::deque<RequestPtr>& pending)
            : requests_(pending.begin(), pending.end()) {}

        std::vector<RequestPtr> requests_;

        friend class Scheduler;
    };

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::array<RoundBudget, kMaximumConcurrency> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ControlMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::vector<TokenId> tokens;
        std::uint32_t row_stride = 0;
        std::size_t size         = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }
    };

    struct ActiveAdmissionSet {
        std::array<ActiveAdmissionSnapshot, kMaximumConcurrency> requests{};
        std::size_t size = 0;

        [[nodiscard]] std::span<const ActiveAdmissionSnapshot> span() const noexcept {
            return {requests.data(), size};
        }
    };

    [[nodiscard]] static FifoSnapshot fifo_snapshot(const std::deque<RequestPtr>& pending) {
        return FifoSnapshot(pending);
    }

    template <class Slots>
    [[nodiscard]] RoundMembership build_round_membership(const Slots& slots,
                                                         std::uint32_t max_concurrency) const {
        RoundMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            // A lane holding for a park's pages (EngineCore::park_for_device_kv) sits out.
            if (request == nullptr || !request->is_decode_ready() || request->capture_pending ||
                request->lease_hold) {
                continue;
            }
            if (!request->budget) {
                throw std::logic_error("decode-ready request has no generation budget");
            }
            if (!request->sequence) {
                throw std::logic_error("decode-ready request has no sequence handle");
            }
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *request->sequence;
            membership.budgets[membership.size]   = RoundBudget{
                  .generated_tokens_remaining =
                    request->output.model_token_budget_remaining(request->budget->remaining()),
            };
            if (membership.budgets[membership.size].generated_tokens_remaining == 0) {
                throw std::logic_error("decode-ready request has no licensed model tokens");
            }
            ++membership.size;
        }
        return membership;
    }

    template <class Slots>
    [[nodiscard]] ControlMembership build_control_membership(const Slots& slots,
                                                             std::uint32_t max_concurrency,
                                                             std::uint32_t chunk_limit = UINT32_MAX) const {
        ControlMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr || !request->is_control_ready() || request->capture_pending) {
                continue;
            }
            if (!request->budget || !request->sequence) {
                throw std::logic_error("control-ready request has no generation state");
            }
            std::span<const TokenId> control = request->output.pending_control_tokens();
            if (control.empty() || control.size() > request->budget->remaining()) {
                throw std::logic_error("control-ready request has no admissible control span");
            }
            control = control.first(std::min<std::size_t>(control.size(), chunk_limit));
            if (membership.row_stride == 0) {
                membership.row_stride = static_cast<std::uint32_t>(control.size());
                membership.tokens.reserve(static_cast<std::size_t>(membership.row_stride) *
                                          max_concurrency);
            } else if (control.size() != membership.row_stride) {
                throw std::logic_error("compact control membership has ragged target spans");
            }
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *request->sequence;
            membership.tokens.insert(membership.tokens.end(), control.begin(), control.end());
            ++membership.size;
        }
        return membership;
    }

    template <class Slots>
    [[nodiscard]] ActiveAdmissionSet active_admission_set(const Slots& slots,
                                                          std::uint32_t max_concurrency) const {
        ActiveAdmissionSet active;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr) { continue; }
            if (request->remaining_service_work == 0) {
                throw std::logic_error("active request has no admission accounting");
            }
            active.requests[active.size++] = ActiveAdmissionSnapshot{
                .request_id     = request->id,
                .backfill_epoch = request->backfill_epoch,
                .backfill_class = request->backfill_class,
            };
        }
        return active;
    }

    static void consume_service_work(Request& request, std::uint64_t work) {
        if (work == 0 || work > request.remaining_service_work) {
            throw std::logic_error("request service projection consumed " + std::to_string(work) +
                                   " quanta with " +
                                   std::to_string(request.remaining_service_work) + " remaining");
        }
        request.remaining_service_work -= work;
    }

    // A staged prefill does not hold a resource transaction: materialization has already
    // committed the destination lane's full execution reservation, and prefill units are
    // interleaved one chunk per worker boundary. With concurrent prefill admission is therefore
    // allowed while other requests prefill; without it a staged prefill holds admission back,
    // unless every staged prefill has only a last chunk left that can share one pass with others
    // (`staged_prefills_share`): a short request admitted then joins that pass. Either way it
    // stays gated by any open global resource topology transition (context_transaction) and by
    // decode continuity (existing decode is never starved by admission work).
    // `decode_run` counts the decode and control units executed since the last prefill unit.
    [[nodiscard]] bool should_attempt_admission(bool have_pending, bool admission_check_pending,
                                                bool have_decode, std::uint32_t decode_run,
                                                bool context_transaction,
                                                bool staged_prefills_share = false) const noexcept {
        return have_pending && admission_check_pending && !context_transaction &&
               (concurrent_prefill_ || prefill_lanes_ == 0 || staged_prefills_share) &&
               (!have_decode || decode_run != 0);
    }

    // Prefill progress re-arms the admission check even with an empty queue. Only a
    // waiting request can use a free lane at the next chunk boundary.
    [[nodiscard]] static bool yield_prefill_for_admission(bool have_pending,
                                                          bool admission_check_pending,
                                                          bool materializing,
                                                          std::span<const RequestPtr> lanes) {
        return have_pending && admission_check_pending && !materializing &&
               std::any_of(lanes.begin(), lanes.end(), [](const auto& lane) { return !lane; });
    }

    void allow_concurrent_prefill(bool allowed) noexcept { concurrent_prefill_ = allowed; }

    // Decode (or control) units that run before a prefill unit while decode work exists: `rounds`
    // for a full chunk of `chunk_tokens`, and proportionally fewer, at least one, for a shorter
    // unit. A decode round takes tens of milliseconds and a prefill chunk hundreds, so strict
    // alternation leaves decoding streams a few percent of the GPU while another request
    // prefills; scaling by the unit keeps that share and lets a short prompt in after one round.
    void configure_decode_rounds(std::uint32_t rounds, std::uint32_t chunk_tokens) {
        if (rounds == 0 || chunk_tokens == 0) {
            throw std::invalid_argument("decode rounds per prefill unit must be positive");
        }
        decode_rounds_ = rounds;
        chunk_tokens_  = chunk_tokens;
    }

    // Decode units due before a prefill unit of `unit_tokens`.
    [[nodiscard]] std::uint32_t decode_rounds_before(std::uint32_t unit_tokens) const noexcept {
        return prefill_delay(decode_rounds_, chunk_tokens_, std::min(unit_tokens, chunk_tokens_));
    }

    // `next_unit_tokens` is the size of the prefill unit that would run next.
    [[nodiscard]] ExecutionAction choose_execution(bool have_decode, bool prefill_runnable,
                                                   std::uint32_t decode_run,
                                                   std::uint32_t next_unit_tokens) const noexcept {
        if (prefill_runnable) {
            return have_decode && decode_run < decode_rounds_before(next_unit_tokens)
                       ? ExecutionAction::Decode
                       : ExecutionAction::Prefill;
        }
        return have_decode ? ExecutionAction::Decode : ExecutionAction::Wait;
    }

    // Staged prefill ownership is a per-lane mask: a request stays in the set until its
    // staged prefill completes, is settled in terminal state, or is cancelled. Multiple
    // requests may prefill simultaneously (prefill is incremental per worker boundary and
    // holds no resource transaction).
    [[nodiscard]] std::uint64_t prefill_lane_mask() const noexcept { return prefill_lanes_; }

    [[nodiscard]] bool owns_prefill_lane(std::uint32_t lane) const noexcept {
        return lane < kMaximumConcurrency &&
               (prefill_lanes_ & (1ULL << lane)) != 0;
    }

    [[nodiscard]] bool has_prefill_lane() const noexcept { return prefill_lanes_ != 0; }

    // Lowest lane owning staged prefill.
    [[nodiscard]] std::optional<std::uint32_t> select_prefill_lane() const noexcept {
        if (prefill_lanes_ == 0) { return std::nullopt; }
        return static_cast<std::uint32_t>(std::countr_zero(prefill_lanes_));
    }

    // The lane owning staged prefill that runs the next unit. `remaining(lane)` is the lane's
    // prompt suffix still to compute, or nullopt for a lane that must wait, such as one offering
    // an active capture, so it cannot starve the others. A lane passed over kPrefillMaxSkip times
    // runs first (the most passed over, then the lowest lane); otherwise the shortest remaining
    // suffix does, so a short or prefix-cached request is not held behind a long prompt for its
    // whole prefill. Ties go to the lower lane.
    template <class Remaining>
    [[nodiscard]] std::optional<std::uint32_t>
    select_runnable_prefill_lane(std::uint32_t max_concurrency, Remaining&& remaining) const {
        std::optional<std::uint32_t> best;
        PrefillPriority first{};
        std::uint64_t mask           = prefill_lanes_;
        while (mask != 0) {
            const auto lane = static_cast<std::uint32_t>(std::countr_zero(mask));
            mask &= mask - 1U;
            if (lane >= max_concurrency) { continue; }
            const std::optional<std::uint32_t> left = remaining(lane);
            if (!left) { continue; }
            const PrefillPriority candidate{*left, lane, prefill_skips_[lane]};
            if (!best || candidate < first) {
                best  = lane;
                first = candidate;
            }
        }
        return best;
    }

    // Accounts one prefill unit that ran on `lane` against the other lanes owning staged prefill.
    void record_prefill_unit(std::uint32_t lane) noexcept {
        if (lane < kMaximumConcurrency) { record_prefill_units(1ULL << lane); }
    }

    // Accounts one prefill unit that ran on every lane in `ran` (one pass shared by several
    // lanes) against the other lanes owning staged prefill.
    void record_prefill_units(std::uint64_t ran) noexcept {
        std::uint64_t mask = prefill_lanes_ | ran;
        while (mask != 0) {
            const auto lane = static_cast<std::uint32_t>(std::countr_zero(mask));
            mask &= mask - 1U;
            if (lane >= kMaximumConcurrency) { continue; }
            if ((ran & (1ULL << lane)) != 0) {
                prefill_skips_[lane] = 0;
            } else if (prefill_skips_[lane] != UINT32_MAX) {
                ++prefill_skips_[lane];
            }
        }
    }

    [[nodiscard]] std::optional<std::uint64_t> protection_epoch() const noexcept {
        return protection_ ? std::optional<std::uint64_t>(protection_->epoch_id) : std::nullopt;
    }

    void set_prefill_lane(std::uint32_t lane) {
        if (lane >= kMaximumConcurrency) {
            throw std::logic_error("staged prefill lane exceeds the fixed concurrency bound");
        }
        prefill_lanes_ |= 1ULL << lane;
        prefill_skips_[lane] = 0;
    }

    void clear_prefill_lane(std::uint32_t lane) {
        if (lane >= kMaximumConcurrency || (prefill_lanes_ & (1ULL << lane)) == 0) {
            throw std::logic_error("request does not own staged prefill");
        }
        prefill_lanes_ &= ~(1ULL << lane);
    }

    void observe_fifo_head(std::optional<std::uint64_t> request_id) noexcept {
        if (fifo_head_id_ == request_id) { return; }
        fifo_head_id_ = request_id;
        protection_.reset();
    }

    void on_waiting_removed(std::uint64_t request_id) noexcept {
        if (fifo_head_id_ && *fifo_head_id_ == request_id) {
            fifo_head_id_.reset();
            protection_.reset();
        }
    }

    [[nodiscard]] AdmissionGrant grant_head(std::uint64_t request_id,
                                            std::uint64_t service_work_quanta) const {
        if (!fifo_head_id_ || *fifo_head_id_ != request_id || request_id == 0 ||
            service_work_quanta == 0) {
            throw std::logic_error("head admission is not bound to the observed FIFO head");
        }
        return AdmissionGrant(request_id, BackfillClass::None, 0, {}, service_work_quanta);
    }

    [[nodiscard]] bool protect_blocked_head(std::uint64_t request_id,
                                            std::span<const ActiveAdmissionSnapshot> active,
                                            ProgramResourceRevision resource_revision) {
        if (!fifo_head_id_ || *fifo_head_id_ != request_id) {
            throw std::logic_error("blocked admission does not match the observed FIFO head");
        }
        if (!protection_) {
            protection_.emplace(make_admission_protection(next_protection_epoch_++, request_id,
                                                          resource_revision, active));
        } else if (protection_->head_request_id != request_id) {
            throw std::logic_error("protected head changed without a FIFO transition");
        } else {
            rebind_admission_protection(*protection_, active, resource_revision);
        }
        return protection_has_live_donor(*protection_, active);
    }

    [[nodiscard]] std::optional<AdmissionGrant>
    qualify_backfill(std::uint64_t request_id, std::uint64_t service_work_quanta,
                     std::span<const ActiveAdmissionSnapshot> active,
                     ProgramResourceRevision program_proof_revision) const {
        if (!fifo_head_id_ || !protection_ || protection_->head_request_id != *fifo_head_id_) {
            throw std::logic_error("backfill qualification has no open protected head");
        }
        if (request_id == 0 || request_id == *fifo_head_id_ || service_work_quanta == 0) {
            throw std::logic_error("backfill candidate has invalid scheduling identity");
        }
        if (persistent_backfill_is_authorized(*protection_, request_id, active,
                                              program_proof_revision)) {
            return AdmissionGrant(request_id, BackfillClass::Persistent, protection_->epoch_id,
                                  program_proof_revision, service_work_quanta);
        }
        return std::nullopt;
    }

    [[nodiscard]] bool validate_grant(const AdmissionGrant& grant) const noexcept {
        if (grant.request_id_ == 0 || grant.service_work_quanta_ == 0) { return false; }
        if (grant.backfill_class_ == BackfillClass::None) {
            return grant.protection_epoch_ == 0 && grant.resource_revision_.value == 0 &&
                   fifo_head_id_ && *fifo_head_id_ == grant.request_id_;
        }
        if (!fifo_head_id_ || !protection_ || protection_->head_request_id != *fifo_head_id_ ||
            protection_->epoch_id != grant.protection_epoch_ ||
            protection_->resource_revision != grant.resource_revision_ ||
            grant.request_id_ == *fifo_head_id_) {
            return false;
        }
        return grant.backfill_class_ == BackfillClass::Persistent;
    }

    void commit_admission(AdmissionGrant&& grant) {
        if (!validate_grant(grant)) {
            throw std::logic_error("admission grant is stale or inconsistent");
        }
        if (grant.backfill_class_ == BackfillClass::None) {
            fifo_head_id_.reset();
            protection_.reset();
            grant.request_id_          = 0;
            grant.service_work_quanta_ = 0;
            return;
        }
        grant.request_id_          = 0;
        grant.service_work_quanta_ = 0;
    }

    void reset() noexcept {
        prefill_lanes_ = 0;
        prefill_skips_.fill(0);
        fifo_head_id_.reset();
        protection_.reset();
    }

private:
    std::uint64_t prefill_lanes_ = 0; // bit i set when lane i owns staged prefill
    bool concurrent_prefill_     = true;
    std::uint32_t decode_rounds_ = 1;
    std::uint32_t chunk_tokens_  = 1;
    // Prefill units each lane owning staged prefill has been passed over since its last one.
    std::array<std::uint32_t, kMaximumConcurrency> prefill_skips_{};
    std::optional<std::uint64_t> fifo_head_id_;
    std::optional<AdmissionProtection> protection_;
    std::uint64_t next_protection_epoch_ = 1;
};

} // namespace ninfer::runtime
