#pragma once

// Small fixed-capacity request execution for every backend.

#include "core/device.h"
#include "core/resident_memory.h"
#include "core/device_snapshot.h"
#include "core/device_wait.h"
#include "core/nvtx.h"
#include "ninfer/base.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/execution.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/request.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/prefill_pacing.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/context_cache/resource_manager.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/numerical_failure.h"
#include "runtime/engine/worker_fault.h"
#include "kvmem/memory_contract.hpp"
#include "runtime/engine/worker_recovery.h"
#include "text/structured_output.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime {

// `Manager` selects the prefix-cache implementation: ResourceManager (Legacy) or
// HybridResourceManager (docs/maintainer/hybrid-prefix-cache-spec.md). Both expose the same
// admission, capture and terminal-settlement surface to this core.
template <class Instance, class Manager = ResourceManager<typename Instance::ModelContract>>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    using Program            = typename ModelContract::Program;
    using BasePlan           = typename ModelContract::RequestBasePlan;
    using Plan               = typename ModelContract::AdmissionCandidate;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using CaptureOffer       = typename ModelContract::CaptureOffer;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using NgramArchive       = typename ModelContract::NgramArchive;
    using OutputSession      = typename ModelContract::OutputSession;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using FifoSnapshot       = typename Scheduling::FifoSnapshot;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ActiveAdmissionSet = typename Scheduling::ActiveAdmissionSet;
    using ExecutionAction    = typename Scheduling::ExecutionAction;
    using AdmissionGrant     = typename Scheduling::AdmissionGrant;
    using ResourceManagement = Manager;
    using ResourceInspection = typename ResourceManagement::Inspection;
    // Session slots, grafts and the private catalog exist only in the Legacy context cache.
    static constexpr bool kLegacyContextCache =
        std::is_same_v<Manager, ResourceManager<ModelContract>>;
    using Clock              = std::chrono::steady_clock;

    [[nodiscard]] static Manager make_resource_manager(const EngineOptions& options,
                                                       ContextMachineCostModel context_cost) {
        if constexpr (std::is_same_v<Manager, ResourceManager<ModelContract>>) {
            return Manager(
                options.max_concurrency, options.context_cache.max_private_continuations.value(),
                options.context_cache.max_shared_prefixes.value(), options.context_cache.enabled,
                options.context_cache.max_long_anchors_per_continuation.value_or(0),
                std::move(context_cost));
        } else {
            (void)context_cost;
            return Manager(options.max_concurrency);
        }
    }

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options,
               ContextMachineCostModel context_cost)
        : instance_(instance), device_(device), max_context_(options.max_context),
          structured_output_(options.structured_output), max_concurrency_(options.max_concurrency),
          kvmem_enabled_(options.kvmem.selected_tokens != 0),
          thorough_admission_search_(options.context_cache.thorough_admission_search),
          branch_anchors_(options.context_cache.enabled && options.context_cache.branch_anchors),
          endpoint_anchors_(options.context_cache.enabled && options.context_cache.endpoint_anchors),
          recover_invariant_failures_(options.recover_invariant_failures),
          kv_lease_growth_(options.context_cache.kv_lease_growth.value_or(false)),
          parking_(kv_lease_growth_),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          context_cache_enabled_(options.context_cache.enabled),
          // The Program's step, which may differ from the requested chunk: pacing and the
          // charges of cut steps use the unit the service projection counts.
          prefill_chunk_(std::max<std::uint32_t>(instance.program->prefill_chunk(), 1)),
          pacing_(options.prefill_stall_budget_ms, options.prefill_stall_round_budget.value_or(false),
                  context_cost),
          resources_(make_resource_manager(options, std::move(context_cost))),
          suspend_options_(options.suspend) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        scheduler_.allow_concurrent_prefill(options.concurrent_prefill);
        // 0 selects prefill_chunk / 64, which keeps decode's share of GPU time about the same at
        // any chunk size.
        scheduler_.configure_decode_rounds(
            options.decode_rounds_per_prefill != 0
                ? options.decode_rounds_per_prefill
                : std::clamp<std::uint32_t>(options.prefill_chunk / 64, 1, 4096),
            std::max<std::uint32_t>(options.prefill_chunk, 1));
        if (!options.context_cache.max_private_continuations ||
            !options.context_cache.max_shared_prefixes) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        if constexpr (std::is_same_v<Manager, ResourceManager<ModelContract>>) {
            if (options.context_cache.rolling_retention) { resources_.enable_rolling_retention(); }
            if (options.context_cache.release_diverged_checkpoints) {
                resources_.enable_diverged_checkpoint_release();
            }
            if (options.context_cache.recency_eviction) { resources_.enable_recency_eviction(); }
        }
        if (options.speculative.ngram_archive_bytes != 0) {
            ngram_archive_ = std::make_unique<NgramArchive>(typename NgramArchive::Limits{
                .session_bytes = options.speculative.ngram_session_bytes,
                .total_bytes   = options.speculative.ngram_archive_bytes});
        }
        diagnostics_ = options.diagnostic_observer;
        if (options.suspend.enabled) {
            if (!instance_.suspendable()) {
                throw std::logic_error("model suspend is enabled but the instance is not suspendable");
            }
            const bool pinned =
                options.suspend.snapshot_memory == SuspendSnapshotMemory::Pinned;
            const auto memory = pinned ? DeviceSnapshot::Memory::Pinned
                                       : DeviceSnapshot::Memory::Pageable;
            state_snapshot_.emplace(memory,
                                    pinned ? instance_.program->persistent_capacity_bytes() : 0);
            if (options.suspend.weights == SuspendWeightSource::Host) {
                weight_snapshot_.emplace(memory, pinned ? instance_.weight_host_copy_bytes() : 0);
            }
            auto_resume_.store(options.suspend.auto_resume, std::memory_order_release);
        }
        publish_residency();
        if constexpr (kLegacyContextCache) {
            catalog_pinned_grafts();
            slot_session_paths_.resize(resources_.catalog_capacity());
            slot_digest_cache_.resize(resources_.catalog_capacity());
            resources_.set_eviction_observer(
                [this](std::uint32_t slot,
                       const typename ModelContract::ContinuationHandle& handle) {
                    spill_catalog_slot(slot, handle);
                });
            // A slot file binding belongs to the session that saved or restored it; the cell is
            // only where that session lives now. Ending the binding with the catalog entry keeps
            // it from being inherited by the next session in the cell.
            resources_.set_slot_release_observer(
                [this](std::uint32_t slot) { clear_slot_session(slot); });
        }
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            std::optional<DeviceWaitWatch> watched;
            try {
                watched.emplace(device_, "Engine worker");
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~EngineCore() noexcept {
        stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    // Refuses new submissions. At its next unit boundary the worker ends every queued and active
    // request with an Unavailable error and runs the Program's orderly Shutdown cleanup.
    void stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)),
              effective_thinking_budget_(other.effective_thinking_budget_) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
                effective_thinking_budget_ = other.effective_thinking_budget_;
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

        // Fixed when the request was admitted; never reads the session the worker mutates.
        [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
            return effective_thinking_budget_;
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request,
                   std::optional<std::uint32_t> effective_thinking_budget) noexcept
            : owner_(&owner), request_(std::move(request)),
              effective_thinking_budget_(effective_thinking_budget) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;
        std::optional<std::uint32_t> effective_thinking_budget_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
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

    // One request of submit_group: the arguments of submit.
    struct GroupMember {
        PreparedPrompt prompt;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        ResolvedRequestOptions options;
        OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
        GenerationObservationOptions observation;
        Clock::time_point pending_deadline;
    };

    // Queues the members together, in order, under one queue lock, so one worker boundary sees
    // all of them: admission takes every member a lane can take, and their last prompt chunks
    // share a prefill pass. Capacity is reserved for the whole group, and an error for one member
    // queues none.
    std::vector<Submission> submit_group(std::vector<GroupMember> group) {
        const Clock::time_point submitted = Clock::now();
        for (GroupMember& member : group) {
            if (member.options.execution.structured_output.kind != StructuredOutputKind::None &&
                !structured_output_) {
                throw std::invalid_argument(
                    "structured output requires an Engine started with structured_output");
            }
            if (!member.options.execution.bad_words.empty() && !structured_output_) {
                throw std::invalid_argument(
                    "bad_words require an Engine started with structured_output");
            }
            if (!member.options.execution.banned_scripts.empty() && !structured_output_) {
                throw std::invalid_argument(
                    "banned_scripts require an Engine started with structured_output");
            }
            if (member.pending_deadline == Clock::time_point{}) {
                member.pending_deadline = submitted + pending_timeout_;
            }
            if (submitted >= member.pending_deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired before submission");
            }
        }
        const std::size_t count = group.size();
        if (count == 0) { return {}; }
        const auto identities = static_cast<std::uint64_t>(count);

        std::uint64_t first_request_id        = 0;
        std::uint64_t first_publication_order = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (suspended_.load(std::memory_order_acquire) &&
                !auto_resume_.load(std::memory_order_acquire)) {
                throw RequestError(RequestErrorKind::Unavailable, "model is suspended");
            }
            if (outstanding_ + count > max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            constexpr std::uint64_t kLast = std::numeric_limits<std::uint64_t>::max();
            if (next_request_id_ == 0 || next_publication_order_ == 0 ||
                next_request_id_ - 1 > kLast - identities ||
                next_publication_order_ - 1 > kLast - identities) {
                throw std::overflow_error("request identity space exhausted");
            }
            outstanding_ += count;
            first_request_id        = next_request_id_;
            first_publication_order = next_publication_order_;
            next_request_id_ += identities;
            next_publication_order_ += identities;
        }

        std::vector<std::shared_ptr<Request>> requests;
        std::vector<std::optional<std::uint32_t>> effective_budgets;
        requests.reserve(group.size());
        effective_budgets.reserve(group.size());
        try {
            for (std::size_t k = 0; k < count; ++k) {
                GroupMember& member             = group[k];
                ResolvedRequestOptions& options = member.options;
                if (ngram_archive_ && !options.ngram_session.key.empty()) {
                    std::random_device entropy;
                    options.execution.sampling.seed ^=
                        (static_cast<std::uint64_t>(entropy()) << 32) ^ entropy();
                }
                apply_effective_thinking_budget(
                    options.execution.thinking,
                    effective_output_capacity(options.execution.requested_output_tokens,
                                              max_context_, member.prompt_summary.prompt_tokens),
                    instance_.frontend.thinking_control_token_count());
                auto output = instance_.frontend.make_output_session(
                    member.prompt, options.stop, options.output, options.execution.thinking,
                    options.execution.structured_output, options.execution.bad_words,
                    options.execution.banned_scripts);
                // Strict tool arguments bring a grammar without a structured final format.
                if (output.grammar_state() && !structured_output_) {
                    throw std::invalid_argument(
                        "strict tool arguments require an Engine started with structured_output");
                }
                options.execution.grammar = output.grammar_state();
                // Banned words go back to where a word began by queueing the request again
                // (requeue_request), from a copy of its prompt, and a park queues it again where
                // it stands (park_for_device_kv). A branched read keeps every completing token
                // out with its masks instead, and is never parked.
                std::optional<typename Request::Requeue> requeue;
                const bool rewinds = !options.execution.bad_words.empty();
                if ((rewinds || parking_) && !options.execution.branches) {
                    requeue.emplace(typename Request::Requeue{
                        .prompt = instance_.frontend.continue_prompt(member.prompt, {}, nullptr),
                        .requested_output_tokens = options.execution.requested_output_tokens,
                        .sampling                = options.execution.sampling,
                    });
                    if (rewinds) { output.allow_bad_words_rewind(true); }
                }
                requests.push_back(std::make_shared<Request>(
                    first_request_id + k, first_publication_order + k, std::move(member.prompt),
                    std::move(output), member.prompt_summary, member.prepare_seconds,
                    std::move(options), member.consumer_mode, member.observation,
                    member.pending_deadline, submitted));
                requests.back()->requeue = std::move(requeue);
                effective_budgets.push_back(
                    requests.back()->output.thinking_stats().effective_budget);
            }
        } catch (...) {
            std::lock_guard lock(queue_mutex_);
            outstanding_ -= count;
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                outstanding_ -= count;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            for (const std::shared_ptr<Request>& request : requests) { pending_.push_back(request); }
        }
        request_admission_check();
        queue_cv_.notify_one();
        std::vector<Submission> submissions;
        submissions.reserve(requests.size());
        for (std::size_t k = 0; k < requests.size(); ++k) {
            submissions.push_back(Submission(*this, std::move(requests[k]), effective_budgets[k]));
        }
        return submissions;
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

    // Three context-cache exhaustions in a row without a successful admission mean the retained
    // checkpoints have wedged the pools: every retry of the session fails the same way. Reporting
    // the Engine unavailable lets the healthcheck-driven restart clear the pools.
    static constexpr std::uint32_t kStuckContextCacheExhaustions = 3;

    // An Engine-wide failure: every queued request failed, every new one is refused, and the
    // Engine never recovers. A stop or a held suspend is not a failure.
    [[nodiscard]] bool has_failed() const {
        std::lock_guard lock(queue_mutex_);
        return failed_;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        // A suspended model that resumes on demand still serves; one held suspended does not.
        const bool held_suspended = suspended_.load(std::memory_order_acquire) &&
                                    !auto_resume_.load(std::memory_order_acquire);
        return !stopping_ && !failed_ && !held_suspended &&
               consecutive_context_cache_exhaustions_.load(std::memory_order_relaxed) <
                   kStuckContextCacheExhaustions;
    }

    // Model residency (EngineOptions::suspend). A suspend runs between units while the Engine is
    // idle -- nothing queued, admitted or running, no context transaction -- and refuses
    // (Overloaded) otherwise; it never cancels work. While suspended nothing executes: a queued
    // generation request resumes the model first when auto_resume is set and fails as Unavailable
    // when it is not. A failed resume leaves the model suspended with its state intact, fails the
    // requests that were waiting on it and is retried by the next request or an explicit resume.
    ResidencyStatus suspend(std::optional<bool> auto_resume) {
        require_suspend_enabled();
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        device_.bind_to_current_thread();
        if (suspended_.load(std::memory_order_acquire)) {
            auto_resume_.store(auto_resume.value_or(suspend_options_.auto_resume),
                               std::memory_order_release);
            publish_residency();
            return residency();
        }
        {
            std::lock_guard queue_lock(queue_mutex_);
            bool busy = !pending_.empty() || materializing_.has_value() ||
                        instance_.program->has_context_transaction();
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                busy = busy || slots_[lane] != nullptr;
            }
            if (busy) {
                throw RequestError(RequestErrorKind::Overloaded,
                                   "model suspend requires an idle engine");
            }
            // Set before the queue lock is released: a request submitted from here on waits for the
            // resume (or is refused) instead of racing the release of the memory it would use.
            auto_resume_.store(auto_resume.value_or(suspend_options_.auto_resume),
                               std::memory_order_release);
            suspended_.store(true, std::memory_order_release);
        }
        try {
            last_suspend_ = instance_.suspend(device_, *state_snapshot_,
                                              weight_snapshot_ ? &*weight_snapshot_ : nullptr);
        } catch (...) {
            suspended_.store(false, std::memory_order_release);
            queue_cv_.notify_all();
            publish_residency();
            throw;
        }
        ++suspend_count_;
        publish_residency();
        publish_runtime_stats();
        return residency();
    }

    ResidencyStatus resume() {
        require_suspend_enabled();
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        device_.bind_to_current_thread();
        resume_locked();
        return residency();
    }

    [[nodiscard]] ResidencyStatus residency() const {
        std::lock_guard lock(stats_mutex_);
        return published_residency_;
    }

    // Session persistence. A slot is one private catalog cell. Each entry point takes the
    // execution mutex, so its copies run between units, and refuses (Overloaded) rather than
    // waits when a resource transaction is open or the cell is in use. A non-empty
    // expected_digest is a precondition on the cell's resident session, checked atomically with
    // the operation. A successful save or restore binds the cell to session_path so an
    // involuntary eviction can write the session back there (see spill_catalog_slot).
    // `claim` runs under the execution mutex once the operation has succeeded, so the caller can
    // mark every spill queued before it as superseded and every spill queued after it as newer.
    [[nodiscard]] typename ModelContract::SessionSnapshot
    save_slot(std::uint32_t slot, std::string_view model_binding,
              std::string_view expected_digest, std::string_view session_path,
              const std::function<void()>& claim) {
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        device_.bind_to_current_thread();
        ensure_resident_locked();
        require_settled_slot(slot);
        const auto view = resources_.catalog_slot(slot);
        if (view.state != ResourceManagement::CatalogState::Catalogued || view.handle == nullptr) {
            throw std::invalid_argument("slot holds no retained session");
        }
        require_session_digest(view, expected_digest);
        auto snapshot = instance_.program->save_continuation(*view.handle, model_binding);
        bind_slot_session(slot, session_path);
        claim();
        return snapshot;
    }

    [[nodiscard]] std::pair<std::uint32_t, std::string>
    restore_slot(std::uint32_t slot, std::span<const std::uint8_t> snapshot,
                 std::string_view model_binding, std::string_view session_path,
                 const std::function<void()>& claim) {
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        device_.bind_to_current_thread();
        ensure_resident_locked();
        if (!context_cache_enabled_) {
            // Without the cache no finished request can reuse a retained session.
            throw std::invalid_argument("session restore requires the context cache to be enabled");
        }
        require_settled_slot(slot);
        bool idle_lane = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            idle_lane = idle_lane || slots_[lane] == nullptr;
        }
        if (!idle_lane || materializing_) {
            throw RequestError(RequestErrorKind::Overloaded,
                               "session restore requires an idle Engine lane");
        }
        const auto view = resources_.catalog_slot(slot);
        if (view.state == ResourceManagement::CatalogState::Catalogued && view.handle != nullptr) {
            // Involuntary for the session that held the cell: the client asked for a restore,
            // not for that session's destruction. A resident bound to the very file being
            // restored is not written back over it: the client has declared the file's content.
            if (slot < slot_session_paths_.size() && slot_session_paths_[slot] == session_path) {
                clear_slot_session(slot);
            }
            spill_catalog_slot(slot, *view.handle);
            auto evicted = resources_.take_catalogued(slot);
            (void)instance_.program->release_continuation(std::move(evicted));
        }
        clear_slot_session(slot);
        auto restored              = restore_continuation_with_room(snapshot, model_binding);
        const std::uint32_t tokens = instance_.program->continuation_depth(restored);
        std::string digest         = instance_.program->continuation_digest(restored);
        try {
            const auto summary = instance_.program->continuation_summary(restored);
            resources_.adopt_restored(slot, std::move(restored), summary);
        } catch (...) {
            // adopt_restored throws only before taking the handle.
            (void)instance_.program->release_continuation(std::move(restored));
            throw;
        }
        bind_slot_session(slot, session_path);
        claim();
        publish_runtime_stats();
        return {tokens, std::move(digest)};
    }

    // `claim` receives the file the erased session was bound to, if any, so spills of it still
    // queued are superseded: an explicit erase never writes the slot file.
    std::uint32_t erase_slot(std::uint32_t slot, std::string_view expected_digest,
                             const std::function<void(const std::string&)>& claim) {
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        ensure_resident_locked();
        require_settled_slot(slot);
        const auto view = resources_.catalog_slot(slot);
        require_session_digest(view, expected_digest);
        const std::string bound_path =
            slot < slot_session_paths_.size() ? slot_session_paths_[slot] : std::string();
        clear_slot_session(slot);
        if (!bound_path.empty()) { claim(bound_path); }
        if (view.state != ResourceManagement::CatalogState::Catalogued || view.handle == nullptr) {
            return 0;
        }
        const std::uint32_t tokens = instance_.program->continuation_depth(*view.handle);
        auto evicted               = resources_.take_catalogued(slot);
        (void)instance_.program->release_continuation(std::move(evicted));
        publish_runtime_stats();
        return tokens;
    }

    // Forgets every earlier prompt: retained sessions, checkpoints, shared prefixes and cached
    // blocks on the devices, in host memory and in the disk tier. The startup's grafts come back as
    // startup installed them, and a file that a session was bound to stays as it is (`claim`, as in
    // erase_slot). Refuses (Overloaded) while a request runs; one that waits starts afterwards.
    void clear_context_cache(const std::function<void(const std::string&)>& claim) {
        std::scoped_lock lock(execution_mutex_);
        const DeviceWaitWatch watched(device_, "Engine caller");
        device_.bind_to_current_thread();
        ensure_resident_locked();
        bool busy = materializing_.has_value() || instance_.program->has_context_transaction();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            busy = busy || slots_[lane] != nullptr;
        }
        if (busy) {
            throw RequestError(RequestErrorKind::Overloaded,
                               "the context cache is in use by a running request");
        }
        for (std::string& path : slot_session_paths_) {
            if (!path.empty()) { claim(path); }
            path.clear();
        }
        cleanup_program_locked();
        try {
            instance_.program->clear_disk_tier();
            if constexpr (kLegacyContextCache) {
                instance_.inject_pinned_grafts();
                device_.synchronize();
                catalog_pinned_grafts();
            }
        } catch (...) {
            // An Engine without its grafts does not serve what it was configured with.
            fail_all_locked(std::current_exception());
            throw;
        }
        request_admission_check();
        publish_runtime_stats();
    }

    // Served from the snapshot the worker publishes at unit boundaries: the execution mutex is
    // held for most of a running request, so a reader that waited on it would stall behind a
    // long prefill.
    [[nodiscard]] std::vector<SlotState> slot_states() const {
        std::lock_guard lock(stats_mutex_);
        std::vector<SlotState> states = published_slots_;
        if constexpr (kLegacyContextCache) { states.resize(resources_.catalog_capacity()); }
        return states;
    }

    // Installs the auto-save sink: the model binding a snapshot carries, and a consumer that
    // takes each spilled session's (path, snapshot) and writes the file off-thread.
    void set_eviction_sink(
        std::string model_binding,
        std::function<void(std::string, typename ModelContract::SessionSnapshot&&)> sink) {
        std::scoped_lock lock(execution_mutex_);
        eviction_model_binding_ = std::move(model_binding);
        eviction_sink_          = std::move(sink);
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept {
        switch (phase) {
        case EngineHostPhase::Boundary:
            return nvtx::Name::EngineBoundary;
        case EngineHostPhase::CommitOutput:
            return nvtx::Name::EngineCommitOutput;
        case EngineHostPhase::Maintenance:
            return nvtx::Name::EngineMaintenance;
        }
        return nvtx::Name::EngineBoundary;
    }

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept {
        const auto count =
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
        return count > 0 ? static_cast<std::uint64_t>(count) : 0;
    }

    [[nodiscard]] ActiveExposureSet active_exposure_set() const {
        ActiveExposureSet result;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            result.entries[result.size++] = ActiveExposure{.request = slots_[lane], .lane = lane};
        }
        return result;
    }

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const {
        return HostPhaseMeasurement{
            .started          = Clock::now(),
            .accounted_before = worker_accounted_elapsed_ns_,
            .exposed          = active_exposure_set(),
        };
    }

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept {
        current_host_work_class_   = work_class;
        current_decode_lane_count_ = decode_lanes.size();
        for (std::size_t i = 0; i < decode_lanes.size(); ++i) {
            current_decode_lanes_[i] = decode_lanes[i];
        }
    }

    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept {
        return std::find(current_decode_lanes_.begin(),
                         current_decode_lanes_.begin() +
                             static_cast<std::ptrdiff_t>(current_decode_lane_count_),
                         lane) != current_decode_lanes_.begin() +
                                      static_cast<std::ptrdiff_t>(current_decode_lane_count_);
    }

    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (current_host_work_class_) {
        case HostWorkClass::Decode:
            stats.decode_host_ns += host_ns;
            stats.decode_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Prefill:
            stats.prefill_host_ns += host_ns;
            stats.prefill_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Control:
            stats.control_host_ns += host_ns;
            stats.control_device_wait_ns += device_wait_ns;
            break;
        }
    }

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept {
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& timing      = exposure.request->host_timing;
            timing.expose_engine(phase, elapsed,
                                 current_host_work_class_ == HostWorkClass::Decode &&
                                     current_decode_contains(exposure.lane));
        }
    }

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept {
        const std::uint64_t wall    = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested  = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t own     = wall > nested ? wall - nested : 0;
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (phase) {
        case EngineHostPhase::Boundary:
            stats.engine_boundary_ns += own;
            break;
        case EngineHostPhase::CommitOutput:
            stats.engine_commit_output_ns += own;
            break;
        case EngineHostPhase::Maintenance:
            stats.engine_maintenance_ns += own;
            break;
        }
        add_class_host_time(own, 0);
        expose_engine_phase(measurement.exposed, phase, own);
        worker_accounted_elapsed_ns_ += own;
    }

    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.program_submit_ns += timing.submit_host_ns;
        stats.program_post_ns += timing.post_host_ns;
        stats.device_wait_ns += timing.device_wait_ns;
        add_class_host_time(timing.host_ns(), timing.device_wait_ns);
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& request     = exposure.request->host_timing;
            request.expose_program(timing, current_host_work_class_ == HostWorkClass::Decode &&
                                               current_decode_contains(exposure.lane));
        }
        worker_accounted_elapsed_ns_ += timing.elapsed_ns();
    }

    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept {
        const std::uint64_t wall     = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested   = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t observed = timing.elapsed_ns() + nested;
        if (wall > observed) { timing.submit_host_ns += wall - observed; }
        record_program_timing(timing, measurement.exposed);
    }

    void record_detail(std::uint64_t RuntimeHostWorkStats::* elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::* invocation_member,
                       Clock::time_point started) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.*elapsed_member += elapsed_ns(started, Clock::now());
        ++(stats.*invocation_member);
    }

    class DetailScope {
    public:
        DetailScope(EngineCore& owner, std::uint64_t RuntimeHostWorkStats::* elapsed_member,
                    std::uint64_t RuntimeHostWorkStats::* invocation_member,
                    nvtx::Name range_name) noexcept
            : owner_(owner), elapsed_member_(elapsed_member), invocation_member_(invocation_member),
              started_(Clock::now()) {
            range_.emplace(range_name, nvtx::Category::Control);
        }

        ~DetailScope() {
            range_.reset();
            owner_.record_detail(elapsed_member_, invocation_member_, started_);
        }

        DetailScope(const DetailScope&)            = delete;
        DetailScope& operator=(const DetailScope&) = delete;

    private:
        EngineCore& owner_;
        std::uint64_t RuntimeHostWorkStats::* elapsed_member_;
        std::uint64_t RuntimeHostWorkStats::* invocation_member_;
        Clock::time_point started_;
        std::optional<nvtx::ScopedRange> range_;
    };

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats() {
        HostPhaseMeasurement measurement = begin_host_phase();
        std::optional<nvtx::ScopedRange> phase_range;
        phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
        const Clock::time_point detail_started = Clock::now();
        std::optional<nvtx::ScopedRange> detail_range;
        detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
        RuntimeStats snapshot = cumulative_stats_;
        resources_.populate_runtime_stats(*instance_.program, snapshot);
        // Sample Program-owned host gauges at the existing execution boundary.
        // HTTP pollers read only this published snapshot and never query CUDA.
        if (kvmem_enabled_) snapshot.kvmem = instance_.program->memory_summary().kvmem;
        if constexpr (requires { instance_.program->expert_residency_stats(); }) {
            snapshot.experts = instance_.program->expert_residency_stats();
        }
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
            snapshot.parked_requests  = static_cast<std::uint32_t>(std::count_if(
                pending_.begin(), pending_.end(),
                [](const std::shared_ptr<Request>& request) { return request->parked; }));
            const Clock::time_point now = Clock::now();
            for (const auto& request : pending_) {
                if (snapshot.queue_entries == RuntimeStats::kQueueReportCap) { break; }
                snapshot.queue[snapshot.queue_entries++] = RuntimeStats::QueueEntry{
                    .request_id   = request->id,
                    .wait_seconds = std::chrono::duration<double>(now - request->submitted).count(),
                };
            }
            if (!pending_.empty()) { last_queue_publication_ = now; }
        }
        snapshot.prefilling_requests = 0;
        snapshot.materializing_requests = materializing_.has_value() ? 1U : 0U;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->is_prefilling() && !slots_[lane]->capture_pending) {
                ++snapshot.prefilling_requests;
            }
            if (slots_[lane]->is_decode_ready()) { ++snapshot.decode_ready_requests; }
            if (slots_[lane]->capture_pending) { ++snapshot.capture_pending_requests; }
            if (slots_[lane]->terminal_reason) { ++snapshot.terminal_pending_requests; }
        }
        std::vector<SlotState> slot_snapshot;
        if constexpr (kLegacyContextCache) { slot_snapshot = collect_slot_states(); }
        detail_range.reset();
        record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                      &RuntimeHostWorkStats::stats_publication_invocations, detail_started);
        phase_range.reset();
        finish_engine_phase(measurement, EngineHostPhase::Maintenance);
        snapshot.host_work = cumulative_stats_.host_work;
        std::lock_guard lock(stats_mutex_);
        published_stats_ = snapshot;
        published_slots_ = std::move(slot_snapshot);
    }

    void require_settled_slot(std::uint32_t slot) const {
        if (slot >= resources_.catalog_capacity()) {
            throw std::invalid_argument("slot id is outside the retained-session catalog");
        }
        if (instance_.program->has_context_transaction() ||
            resources_.context_transaction_kind()) {
            throw RequestError(RequestErrorKind::Overloaded,
                               "slot catalog is busy with a resource transaction");
        }
        const auto view = resources_.catalog_slot(slot);
        if (view.state == ResourceManagement::CatalogState::Claimed ||
            view.state == ResourceManagement::CatalogState::ReservedForActive || view.active_edge) {
            throw RequestError(RequestErrorKind::Overloaded, "slot is in use by an active request");
        }
    }

    // A template over the view so the Hybrid instantiation, whose manager has no catalog slots,
    // never names the Legacy view type; only the Legacy slot paths call it.
    template <class CatalogSlotView>
    void require_session_digest(const CatalogSlotView& view,
                                std::string_view expected_digest) const {
        if (expected_digest.empty()) { return; }
        const std::string digest =
            view.state == ResourceManagement::CatalogState::Catalogued && view.handle != nullptr
                ? instance_.program->continuation_digest(*view.handle)
                : std::string();
        if (digest != expected_digest) {
            throw SlotSessionMismatch("slot session does not match if_digest");
        }
    }

    // Best-effort spill of a retained session about to be destroyed involuntarily. The snapshot
    // runs on the calling thread; the file write runs on the Engine's writer thread through the
    // sink. Only sessions bound to a slot file spill, and a failed spill never blocks the
    // eviction: it costs the client one cold prefill, as without the feature.
    void spill_catalog_slot(std::uint32_t slot,
                            const typename ModelContract::ContinuationHandle& handle) noexcept {
        if (!eviction_sink_ || slot >= slot_session_paths_.size() ||
            slot_session_paths_[slot].empty()) {
            return;
        }
        try {
            auto snapshot = instance_.program->save_continuation(handle, eviction_model_binding_);
            eviction_sink_(slot_session_paths_[slot], std::move(snapshot));
        } catch (...) {}
        // The binding stays: a planned eviction whose transaction aborts leaves the session in the
        // cell, still bound. The release observer clears it when the entry really goes.
    }

    // Restores a saved session, idle retained sessions and prefixes giving up their room, least
    // recently used first, until it fits: an admission would take it from them too.
    [[nodiscard]] typename ModelContract::ContinuationHandle
    restore_continuation_with_room(std::span<const std::uint8_t> snapshot,
                                   std::string_view model_binding) {
        std::uint32_t released = 0;
        for (;;) {
            try {
                auto restored = instance_.program->restore_continuation(snapshot, model_binding);
                if (released != 0) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                                       "session restore: released %u retained cache owner(s)",
                                       released);
                }
                return restored;
            } catch (const SessionCapacityShortfall& shortfall) {
                const std::uint32_t freed =
                    shortfall.main_pages != 0 || shortfall.backend_pages != 0
                        ? resources_.reclaim_device_kv_for_lease(
                              *instance_.program, shortfall.main_pages, shortfall.backend_pages)
                        : resources_.reclaim_oldest_owner(*instance_.program);
                if (freed == 0) { throw; }
                released += freed;
            }
        }
    }

    void clear_slot_session(std::uint32_t slot) noexcept {
        if (slot < slot_session_paths_.size()) { slot_session_paths_[slot].clear(); }
    }

    // A slot file binds to at most one cell. A conversation's live continuation can move to a
    // new cell turn to turn (an anchor or rewrite restore retains its source), leaving an older
    // copy in another cell bound to the same file; if that copy were evicted later it would
    // overwrite the newer save. Whoever saved or restored a path last owns it, and every other
    // cell holding it is unbound. Called under execution_mutex_.
    void bind_slot_session(std::uint32_t slot, std::string_view session_path) {
        if (session_path.empty() || slot >= slot_session_paths_.size()) { return; }
        for (std::size_t other = 0; other < slot_session_paths_.size(); ++other) {
            if (other != slot && slot_session_paths_[other] == session_path) {
                slot_session_paths_[other].clear();
            }
        }
        slot_session_paths_[slot] = std::string(session_path);
    }

    // Per-cell occupancy for slot readers. Digests come from a cache keyed by the catalog
    // entry's (id, revision), so an unchanged session is not rehashed every unit.
    [[nodiscard]] std::vector<SlotState> collect_slot_states() {
        std::vector<SlotState> out(resources_.catalog_capacity());
        for (std::uint32_t slot = 0; slot < out.size(); ++slot) {
            const auto view = resources_.catalog_slot(slot);
            if (view.state != ResourceManagement::CatalogState::Catalogued ||
                view.handle == nullptr) {
                continue;
            }
            SlotDigestCacheEntry& cache = slot_digest_cache_[slot];
            if (cache.id != view.id || cache.revision != view.revision) {
                cache.id          = view.id;
                cache.revision    = view.revision;
                cache.depth       = instance_.program->continuation_depth(*view.handle);
                cache.digest      = instance_.program->continuation_digest(*view.handle);
                cache.checkpoints = instance_.program->continuation_checkpoints(*view.handle);
            }
            SlotState& state     = out[slot];
            state.retained       = true;
            state.prompt_tokens  = cache.depth;
            state.cached_tokens  = cache.depth;
            state.session_digest = cache.digest;
            state.checkpoints    = cache.checkpoints;
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            const std::optional<std::uint32_t> publication =
                resources_.lane_publication_slot(LaneId{lane});
            if (!publication || *publication >= out.size()) { continue; }
            SlotState& state    = out[*publication];
            state.processing    = true;
            state.prompt_tokens = slots_[lane]->prompt_summary.prompt_tokens;
            state.cached_tokens =
                slots_[lane]->begin ? slots_[lane]->begin->reused_prompt_tokens : 0U;
        }
        return out;
    }

    void record_prefix_selection(const RequestPlanSummary& summary) noexcept {
        switch (summary.prefix_reuse_path) {
        case PrefixReusePath::Root:
            ++cumulative_stats_.root_selections;
            break;
        case PrefixReusePath::PrivateEndpoint:
            ++cumulative_stats_.private_endpoint_selections;
            break;
        case PrefixReusePath::PrivateTurnClosure:
            ++cumulative_stats_.private_turn_closure_selections;
            break;
        case PrefixReusePath::PrivateResponseReplay:
            ++cumulative_stats_.private_response_replay_selections;
            break;
        case PrefixReusePath::PrivateLongAnchor:
            ++cumulative_stats_.private_long_anchor_selections;
            break;
        case PrefixReusePath::SharedStablePrefix:
            ++cumulative_stats_.shared_stable_prefix_selections;
            break;
        }
        cumulative_stats_.reused_prompt_tokens += summary.reusable_prompt_tokens;
        cumulative_stats_.last_selected_frontier_tokens = summary.reusable_prompt_tokens;
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            EngineCore* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done || request->stream_start.has_value() ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                start = std::move(request->stream_start);
                request->stream_start.reset();
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                    for (auto& event : events) {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else {
                            sink->publish(std::move(std::get<OutputDelta>(event)));
                        }
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        request_admission_check();
                        queue_cv_.notify_one();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
    };

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        GenerationBudget budget;
        RequestPlanSummary summary;
        BackfillClass backfill_class   = BackfillClass::None;
        std::uint64_t protection_epoch = 0;
        Clock::time_point started;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        const bool observe_wall =
            request->observation.phase_timings || request->observation.live_timings;
        const bool need_now         = !request->first_token || observe_wall;
        const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
        if (!request->first_token) { request->first_token = now; }
        if (!observe_wall) { return std::nullopt; }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        request->last_token = now;
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
            .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    // Attaches a commit's new content logprob records to its content delta, or to an added empty
    // content delta when the commit withheld all of its content text.
    static void attach_streaming_logprobs(PublishedOutput& output,
                                          const std::vector<TokenLogprob>& records) {
        for (OutputDelta& delta : output) {
            if (delta.channel == OutputChannel::Content) {
                delta.logprobs = records;
                return;
            }
        }
        output.push_back(OutputDelta{.channel = OutputChannel::Content, .logprobs = records});
    }

    // Commits the request's output preview and keeps the logprob records it published.
    static PublishedOutput commit_output(Request& request) {
        PublishedOutput published          = request.output.commit_preview();
        std::vector<TokenLogprob> logprobs = request.output.take_content_logprobs();
        if (logprobs.empty()) { return published; }
        if (request.consumer_mode == OutputConsumerMode::Streaming) {
            attach_streaming_logprobs(published, logprobs);
        }
        request.content_logprobs.insert(request.content_logprobs.end(),
                                        std::make_move_iterator(logprobs.begin()),
                                        std::make_move_iterator(logprobs.end()));
        return published;
    }

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt) {
        sync_request_sampling(*request);
        if (output.empty() && !timing) { return; }
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                                                                              : request->content;
                full += delta.text;
                if (streaming) { request->events.emplace_back(std::move(delta)); }
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    // Every commit and sequence admission ends here so the lane switches sampling on reasoning
    // close and exempts open tool-call bodies from presence/frequency penalties before the next
    // round samples.
    void sync_request_sampling(Request& request) {
        if (!request.sequence) { return; }
        const ResolvedExecutionOptions& exec = request.options.execution;
        const bool post_thinking =
            request.post_thinking_applied ||
            (exec.post_thinking_sampling && request.output.reasoning_closed());
        const bool exempt = request.output.in_tool_call();
        if (post_thinking == request.post_thinking_applied &&
            exempt == request.tool_penalty_exempt) {
            return;
        }
        ResolvedSamplingParameters effective =
            post_thinking ? *exec.post_thinking_sampling : exec.sampling;
        if (exempt) {
            effective.presence_penalty  = 0.0F;
            effective.frequency_penalty = 0.0F;
        }
        instance_.program->update_sampling(*request.sequence, effective);
        if (post_thinking && !request.post_thinking_applied) {
            request.post_thinking_applied = true;
            if (request.requeue) {
                request.requeue->post_thinking_at =
                    static_cast<std::uint32_t>(request.generated.size());
            }
        }
        request.tool_penalty_exempt = exempt;
    }

    // `running` counts the tokens finished in a step that still runs.
    void publish_prompt_progress(const std::shared_ptr<Request>& request,
                                 std::uint32_t running = 0) {
        // A request queued again after a banned-word rewind has reported its prompt already.
        if (!request->observation.prompt_progress ||
            (request->requeue && request->requeue->requeues != 0)) {
            return;
        }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin    = *request->admitted_begin;
        const std::uint32_t computed = request->computed_prompt_tokens + running;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            computed > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + computed,
            .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        request->parked         = false;
        // A request queued again after a banned-word rewind or a park keeps its first
        // admission's start.
        if (request->requeue && request->requeue->requeues != 0) { return; }
        if (request->observation.phase_timings || request->observation.live_timings ||
            request->observation.prompt_progress) {
            request->admitted_at = Clock::now();
        }
        if (request->consumer_mode != OutputConsumerMode::Streaming) { return; }
        {
            std::lock_guard lock(request->mutex);
            if (request->stream_start || request->response_done) {
                throw std::logic_error("streaming request has an invalid generation-start state");
            }
            request->stream_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
        }
        request->cv.notify_one();
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        release_planning_state(request);
        request->ngram_archive.reset();
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        request->requeue.reset();
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->error         = std::move(error);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    // Best-effort noexcept completion for OOM/fatal paths.  Clears request
    // state (prompt, base_plan, sequence, lane, budget, terminal_reason),
    // releases reserved capacity if the consumer already left, sets
    // response_done, and notifies the consumer.  Each step is individually
    // guarded so a throw on one step does not skip the rest.
    void force_complete_error(const std::shared_ptr<Request>& request,
                              const std::exception_ptr& error) noexcept {
        try { request->prompt = {}; } catch (...) {}
        try { request->base_plan.reset(); } catch (...) {}
        try {
            request->ngram_archive.reset();
        } catch (...) {}
        try { request->model_state = EngineRequestState::ModelFinished; } catch (...) {}
        try { request->sequence.reset(); } catch (...) {}
        try { request->lane.reset(); } catch (...) {}
        try { request->budget.reset(); } catch (...) {}
        try { request->terminal_reason.reset(); } catch (...) {}
        try { request->requeue.reset(); } catch (...) {}
        bool release_capacity = false;
        try {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = error;
                request->response_done = true;
            }
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release_capacity            = true;
            }
        } catch (...) {}
        if (release_capacity) { try { release_reserved_capacity(); } catch (...) {} }
        try { request->cv.notify_one(); } catch (...) {}
    }

    // Ends the consumer's wait with `error` while the worker still owns the request. The worker
    // completes the request later with force_complete_error, which keeps this answer.
    void answer_error(const std::shared_ptr<Request>& request,
                      const std::exception_ptr& error) noexcept {
        try {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = error;
                request->response_done = true;
            }
        } catch (...) {}
        try { request->cv.notify_one(); } catch (...) {}
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        HostPhaseMeasurement completion = begin_host_phase();
        double prompt_wall_seconds      = 0.0;
        double generation_wall_seconds  = 0.0;
        if (request->observation.phase_timings && request->first_token) {
            if (!request->admitted_at || !request->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                    .count();
            generation_wall_seconds =
                std::chrono::duration<double>(*request->last_token - *request->first_token).count();
        }
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        if (!request->queue_wait_recorded) {
            request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
            request->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.prompt                  = request->prompt_summary;
        result.generated_token_ids     = std::move(request->generated);
        result.content_logprobs        = std::move(request->content_logprobs);
        result.prompt_logprobs         = std::move(request->prompt_logprobs);
        result.branches                = std::move(request->branch_results);
        result.content                 = std::move(request->content);
        result.reasoning               = std::move(request->reasoning);
        result.tool_calls              = request->output.take_tool_calls();
        result.tool_call_parse         = request->output.tool_call_parse_diagnostics();
        result.reasoning_tokens        = request->output.reasoning_tokens();
        result.finish_reason           = reason;
        result.matched_stop_string     = request->output.matched_stop_string();
        result.timings.prepare_seconds = request->prepare_seconds;
        const std::optional<BeginSummary>& begin =
            request->requeue && request->requeue->begin ? request->requeue->begin
                                                            : request->begin;
        if (begin) {
            result.reused_prompt_tokens = begin->reused_prompt_tokens;
            result.prefix_reuse_path    = begin->prefix_reuse_path;
        }
        if (request->requeue && request->requeue->requeues != 0) {
            // What the sequences that banned-word rewinds ended measured, with this one.
            auto& words = *request->requeue;
            accumulate_measurements(words.timings, request->generation_timings);
            accumulate_measurements(words.speculative, std::move(request->speculative_stats));
            request->generation_timings = words.timings;
            request->speculative_stats  = std::move(words.speculative);
        }
        result.timings                 = request->generation_timings;
        result.timings.prepare_seconds = request->prepare_seconds;
        result.speculative             = std::move(request->speculative_stats);
        result.thinking                = request->output.thinking_stats();
        result.bad_words               = request->output.bad_words_stats();
        result.kv_parks                = request->requeue ? request->requeue->parks : 0U;
        result.thinking.post_thinking_sampling = request->post_thinking_applied;
        if (request->ngram_archive) {
            result.ngram_archive.bound = true;
            if (reason != FinishReason::Cancelled &&
                !request->cancelled.load(std::memory_order_acquire)) {
                result.ngram_archive.published =
                    ngram_archive_->publish(std::move(request->ngram_archive),
                                            result.generated_token_ids, result.reasoning_tokens);
            } else {
                request->ngram_archive.reset();
            }
        }
        if (ngram_archive_) {
            auto stats      = ngram_archive_->stats(request->options.ngram_session.key);
            stats.bound     = result.ngram_archive.bound;
            stats.published = result.ngram_archive.published;
            if (!request->options.ngram_session.key.empty()) {
                stats.sampling_seed = request->options.execution.sampling.seed;
            }
            result.ngram_archive = stats;
        }
        result.materialization = request->materialization_diagnostics;
        result.slot                    = request->retained_slot;
        result.session_digest          = request->retained_session_digest;
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.timings.generation_wall_seconds = generation_wall_seconds;
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        request->requeue.reset();
        finish_engine_phase(completion, EngineHostPhase::CommitOutput);
        result.engine_timing = request->host_timing.public_snapshot();
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    // A banned-word rewind on the Program, which cannot take a sequence back to an earlier state,
    // or a park (park_for_device_kv). The request's sequence has ended (settle_terminal_requests)
    // and the request queues again at the head of the FIFO, its prompt the submitted one followed
    // by the generated tokens the rewind or park keeps. The cache resumes it from the deepest state
    // it holds, and its first draw is the position after them, where after a rewind the output
    // session's masks now ban the dropped token. What was published stays published; the output
    // session already stands at that position. A parked request does not expire in the queue: its
    // client's stream has begun.
    void requeue_request(const std::shared_ptr<Request>& request) {
        auto& words                = *request->requeue;
        const std::uint32_t target = *words.target;
        if (target != request->generated.size() || target >= words.requested_output_tokens) {
            throw std::logic_error("requeued request lost its generated prefix");
        }
        words.target.reset();
        const bool park         = request->park_requested;
        request->park_requested = false;
        request->lease_hold     = false;
        if (park) {
            ++words.parks;
            ++cumulative_stats_.kv_lease_parked_requests;
            request->parked = true;
        }
        accumulate_measurements(words.timings, request->generation_timings);
        accumulate_measurements(words.speculative, std::move(request->speculative_stats));
        request->generation_timings = {};
        request->speculative_stats  = {};
        if (words.requeues == 0) { words.begin = request->begin; }
        ++words.requeues;

        ResolvedExecutionOptions& execution = request->options.execution;
        execution.requested_output_tokens   = words.requested_output_tokens - target;
        // The first generated token's readout belongs to the request's first draw.
        if (target != 0) { execution.readout_tokens.clear(); }
        // The lane starts with the sampling the output stands at, and its penalties count what
        // they counted before: every kept token, or those since the post-thinking switch when
        // only that sampling has penalties.
        const bool post_thinking =
            execution.post_thinking_sampling && request->output.reasoning_closed();
        execution.sampling = post_thinking ? *execution.post_thinking_sampling : words.sampling;
        const bool first_penalties =
            words.sampling.presence_penalty != 0.0F || words.sampling.frequency_penalty != 0.0F;
        execution.penalized_prompt_tokens =
            post_thinking && !first_penalties
                ? target - std::min(target, words.post_thinking_at.value_or(target))
                : target;
        request->post_thinking_applied = post_thinking;
        request->tool_penalty_exempt   = false;
        if (!post_thinking) { words.post_thinking_at.reset(); }

        request->prompt = instance_.frontend.continue_prompt(words.prompt, request->generated,
                                                             request->ngram_archive.get());
        release_planning_state(request);
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        request->admitted_begin.reset();
        request->begin.reset();
        request->model_state              = EngineRequestState::Waiting;
        request->capture_pending          = false;
        request->post_capture_state       = EngineRequestState::Prefill;
        request->lease_shortfall_reported = false;
        request->remaining_service_work   = 0;
        request->backfill_epoch           = 0;
        request->backfill_class           = BackfillClass::None;
        request->computed_prompt_tokens   = 0;
        request->paced_prefill_tokens     = 0;
        request->retained_slot            = -1;
        request->retained_session_digest.clear();
        request->deadline = park ? Clock::time_point::max() : Clock::now() + pending_timeout_;
        {
            std::lock_guard lock(queue_mutex_);
            pending_.push_front(request);
        }
        request_admission_check();
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        append_output(request, commit_output(*request));
        complete_success(request, FinishReason::Cancelled);
    }

    void complete_detached_cancelled(const std::shared_ptr<Request>& request) {
        try {
            complete_cancelled(request);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error(request, error);
            throw;
        }
    }

    void remove_completed_slot(std::uint32_t lane) {
        slots_[lane].reset();
        if (scheduler_.owns_prefill_lane(lane)) { scheduler_.clear_prefill_lane(lane); }
        request_admission_check();
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        // An already-issued active unit may finish while another row owns the global resource
        // transaction.  Its cancellation cannot release topology until that transaction reaches
        // a stable terminal state.
        if (instance_.program->has_context_transaction()) { return cancelled; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->storage_failure || slots_[lane]->cancelled.load(std::memory_order_acquire);
                if constexpr (requires { instance_.program->cancel_memory_ready(*slots_[lane]->sequence); }) {
                    if (cancelled[lane] && slots_[lane]->sequence &&
                        !instance_.program->cancel_memory_ready(*slots_[lane]->sequence)) {
                        slots_[lane]->storage_cancelling = true;
                        cancelled[lane] = false;
                    }
                }
            }
        }
        return cancelled;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        const bool manager_transaction = resources_.context_transaction_kind().has_value();
        const bool program_transaction = instance_.program->has_context_transaction();
        if (manager_transaction != program_transaction) {
            throw std::logic_error("Engine and Program disagree before terminal settlement");
        }
        if (program_transaction) { return false; }

        bool changed = false;
        for (;;) {
            std::optional<std::uint32_t> selected;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->terminal_reason) { continue; }
                if (!selected ||
                    request->publication_order < slots_[*selected]->publication_order) {
                    selected = lane;
                }
            }
            if (!selected) { break; }

            const std::uint32_t lane = *selected;
            const auto request       = slots_[lane];
            if (!request->is_model_finished() || request->capture_pending || !request->sequence ||
                !request->lane || request->lane->value != lane ||
                resources_.lane_state(LaneId{lane}) != LogicalLaneState::TerminalPending) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            const FinishReason reason = *request->terminal_reason;
            // Where the finishing session will be retained, read before finish() settles the lane.
            std::optional<std::uint32_t> publication;
            std::optional<std::uint32_t> retained_source;
            if constexpr (kLegacyContextCache) {
                publication     = resources_.lane_publication_slot(*request->lane);
                retained_source = resources_.lane_retained_private_source_slot(*request->lane);
            }
            auto finished =
                resources_.finish(*instance_.program, *request->lane, *request->sequence);
            request->generation_timings = finished.timings;
            request->speculative_stats  = std::move(finished.speculative);
            if (finished.salvaged) { ++cumulative_stats_.salvaged_continuations; }
            if constexpr (kLegacyContextCache) {
                if (finished.disposition == FinishDisposition::Catalogued && publication) {
                    const auto view = resources_.catalog_slot(*publication);
                    if (view.state == ResourceManagement::CatalogState::Catalogued &&
                        view.handle != nullptr) {
                        request->retained_slot = static_cast<std::int32_t>(*publication);
                        request->retained_session_digest =
                            instance_.program->continuation_digest(*view.handle);
                        // A conversation continued from a retained source lives on in the new
                        // cell; its slot file follows it there, leaving the older copy unbound.
                        if (retained_source && *retained_source != *publication &&
                            *retained_source < slot_session_paths_.size() &&
                            !slot_session_paths_[*retained_source].empty()) {
                            const std::string path = slot_session_paths_[*retained_source];
                            bind_slot_session(*publication, path);
                        }
                    }
                }
            }
            request->terminal_reason.reset();

            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            // Free the slot and publish the post-release snapshot before waking the caller so
            // runtime_stats() read after generate() returns reflects the released lane.
            remove_completed_slot(lane);
            if (request->requeue && request->requeue->target) {
                requeue_request(request);
                publish_runtime_stats();
            } else {
                publish_runtime_stats();
                complete_success(request, reason);
            }
            boundary = begin_host_phase();
            changed  = true;
        }
        return changed;
    }

    // Aborts an active lane. The Program may keep what the lane reached as a continuation; one
    // that kept only a cancelled prefill's anchors has no endpoint and cannot be saved as a
    // session, so a slot file bound to the cell (an in-place reuse of a saved session) no longer
    // describes what is resident there.
    [[nodiscard]] auto abort_active_lane(const Request& request) {
        std::optional<std::uint32_t> publication;
        if constexpr (kLegacyContextCache) {
            publication = resources_.lane_publication_slot(*request.lane);
        }
        auto aborted = resources_.abort(*instance_.program, *request.lane, *request.sequence);
        if constexpr (kLegacyContextCache) {
            if (aborted.salvaged && !aborted.summary.endpoint && publication) {
                clear_slot_session(*publication);
            }
        }
        return aborted;
    }

    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            // A copy: remove_completed_slot below resets the slot, and complete_success must
            // still reach the request.
            const auto request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            if (request->capture_pending) { continue; }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            if (request->storage_failure) {
                (void)resources_.abort(*instance_.program, *request->lane, *request->sequence);
                remove_completed_slot(lane);
                publish_runtime_stats();
                complete_error(request, request->storage_failure);
                continue;
            }
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            auto aborted                = abort_active_lane(*request);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
            if (aborted.salvaged) { ++cumulative_stats_.salvaged_continuations; }
            if (scheduler_.owns_prefill_lane(lane)) {
                ++cumulative_stats_.cancelled_prefills;
                cumulative_stats_.cancelled_prefill_computed_tokens +=
                    request->computed_prompt_tokens;
                if (aborted.salvaged) { ++cumulative_stats_.cancelled_prefills_salvaged; }
                scheduler_.clear_prefill_lane(lane);
            }
            append_output(request, commit_output(*request));
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            // Free the slot and publish the post-release snapshot before waking the caller so
            // runtime_stats() read after generate() returns reflects the released lane.
            remove_completed_slot(lane);
            publish_runtime_stats();
            complete_success(request, FinishReason::Cancelled);
            boundary = begin_host_phase();
        }
    }

    // Structured output: a lane whose next grammar mask is still computing sits out the round
    // (the others run without it), and one whose mask failed ends with an explicit error.
    void admit_structured_lanes(RoundMembership& membership, HostPhaseMeasurement& boundary) {
        if (!structured_output_ || membership.empty()) { return; }
        const bool transaction = instance_.program->has_context_transaction();
        std::size_t kept       = 0;
        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto readiness =
                instance_.program->structured_readiness(membership.sequences[row]);
            if (readiness.failure && !transaction) {
                fail_active_request(membership.lanes[row],
                                    std::make_exception_ptr(RequestError(
                                        RequestErrorKind::Unavailable,
                                        "structured output: " + *readiness.failure)),
                                    boundary);
                continue;
            }
            if (!readiness.ready) { continue; }
            membership.lanes[kept]     = membership.lanes[row];
            membership.sequences[kept] = membership.sequences[row];
            membership.budgets[kept]   = membership.budgets[row];
            ++kept;
        }
        membership.size = kept;
    }

    // Ends an active request with `error`; its sequence keeps nothing it had not published.
    void fail_active_request(std::uint32_t lane, std::exception_ptr error,
                             HostPhaseMeasurement& boundary) {
        // A copy: remove_completed_slot below resets the slot.
        const auto request = slots_[lane];
        if (request == nullptr || request->capture_pending) { return; }
        if (!request->sequence || !request->lane || request->lane->value != lane) {
            throw std::logic_error("failing request has no sequence binding");
        }
        auto aborted                = abort_active_lane(*request);
        request->generation_timings = aborted.timings;
        request->speculative_stats  = std::move(aborted.speculative);
        if (aborted.salvaged) { ++cumulative_stats_.salvaged_continuations; }
        finish_engine_phase(boundary, EngineHostPhase::Boundary);
        remove_completed_slot(lane);
        publish_runtime_stats();
        complete_error(request, std::move(error));
        boundary = begin_host_phase();
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        const auto removed = Clock::now();
        for (const auto& request : cancelled) {
            ++cumulative_stats_.waiting_cancelled_requests;
            cumulative_stats_.waiting_abandoned_seconds +=
                std::chrono::duration<double>(removed - request->submitted).count();
            scheduler_.on_waiting_removed(request->id);
        }
        for (const auto& request : expired) {
            ++cumulative_stats_.waiting_expired_requests;
            cumulative_stats_.waiting_abandoned_seconds +=
                std::chrono::duration<double>(removed - request->submitted).count();
            scheduler_.on_waiting_removed(request->id);
        }
        try {
            for (const auto& request : cancelled) { complete_detached_cancelled(request); }
            for (const auto& request : expired) {
                complete_error(request,
                               std::make_exception_ptr(RequestError(
                                   RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting for admission")));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (const auto& request : cancelled) { complete_error(request, error); }
            for (const auto& request : expired) { complete_error(request, error); }
            throw;
        }
        if (!cancelled.empty() || !expired.empty()) {
            request_admission_check();
            publish_runtime_stats();
        }
        return have_pending;
    }

    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        const std::size_t row_count = lane_indices.size();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            std::array<LaneId, kMaximumConcurrency> invalid_lanes{};
            for (std::size_t row = 0; row < row_count; ++row) {
                invalid_lanes[row] = LaneId{lane_indices[row]};
            }
            resources_.apply_discard(std::span<const LaneId>(invalid_lanes.data(), row_count),
                                     discarded);
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }

        std::array<LaneId, kMaximumConcurrency> lanes{};
        std::array<CommitDecision, kMaximumConcurrency> decisions{};
        // The tokens each row's output took; its sequence keeps fewer when the turn ends at a
        // stop string whose match began inside the round.
        std::array<std::uint32_t, kMaximumConcurrency> output_tokens{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<ContinuationAction, kMaximumConcurrency> continuations{};
        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<bool, kMaximumConcurrency> cancelled{};
        // A row whose tokens its request's grammar rejects ends with this error instead.
        std::array<std::exception_ptr, kMaximumConcurrency> row_errors{};
        // The generated tokens a row's banned-word rewind or park keeps (requeue_request).
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> rewinds{};
        bool generated_staged = false;
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> terminal_requests{};
        std::array<std::uint32_t, kMaximumConcurrency> terminal_lanes{};
        std::array<FinishReason, kMaximumConcurrency> terminal_reasons{};
        std::array<std::exception_ptr, kMaximumConcurrency> terminal_errors{};
        std::size_t terminal_count = 0;
        for (std::size_t row = 0; row < row_count; ++row) {
            lanes[row] = LaneId{lane_indices[row]};
        }
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = slots_[lane_indices[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                cancelled[row] = cancelled_at_unit_start[lane];
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                     static_cast<std::size_t>(count));
                generated_sizes[row]      = request->generated.size();
                if (cancelled[row]) {
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                if (pending.numerical_fault(row) ||
                    (decode_round && row == 0 &&
                     consume_armed_numerical_fault(armed_decode_numerical_faults))) {
                    // The row's logits were not finite. What the sequence published before this
                    // round came from finite logits, so only this request ends: with the error,
                    // its sequence released as a cancelled one's, and every other row commits. A
                    // release waits for a global context transaction, so during one the failure
                    // takes the recovery a prompt's does.
                    if (instance_.program->has_context_transaction()) {
                        throw runtime::NumericalFault(
                            "the model produced non-finite logits during a context transaction");
                    }
                    const auto& begin = request->admitted_begin;
                    const auto context = begin ? numerical_prompt_context(
                                                     begin->prompt_tokens, begin->reused_prompt_tokens,
                                                     begin->prefix_reuse_path)
                                               : std::string("prompt metrics unavailable");
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "lane %u request %llu: non-finite logits or a token outside "
                                       "the vocabulary after %zu generated tokens, %s - ending the "
                                       "request",
                                       lane, static_cast<unsigned long long>(request->id),
                                       request->generated.size(), context.c_str());
                    row_errors[row] = std::make_exception_ptr(RequestError(
                        RequestErrorKind::NumericalFailure,
                        "the model produced non-finite logits while generating"));
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    cancelled[row] = true;
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                if (!decode_round && request->options.execution.prompt_logprobs &&
                    request->options.execution.requested_output_tokens == 0) {
                    // A scored prompt without output: its records are the answer, and the token
                    // its Begin round sampled is not part of it.
                    (void)request->output.preview_terminal(FinishReason::OutputLimit);
                    cancelled[row] = true;
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::OutputLimit;
                    continue;
                }
                // A round carries records for every row once one of its requests asks; only a
                // request that asked takes its row's.
                std::span<const runtime::RawTokenLogprob> row_logprobs{};
                if (request->options.execution.logprobs && !pending.logprobs().empty()) {
                    row_logprobs = pending.logprobs().subspan(
                        static_cast<std::size_t>(row) * pending.row_stride(), count);
                }
                OutputDecision decision;
                try {
                    decision = request->output.preview_model(
                        row_tokens, request->budget->remaining(), request->budget->limit_reason(),
                        row_logprobs);
                } catch (const text::GrammarViolation& violation) {
                    // The round is consistent and only this request's output is wrong: it ends
                    // with the error, its sequence released as a cancelled one's, and every other
                    // row commits. A release waits for a global context transaction, as a
                    // cancellation does, so during one the failure stays engine-wide.
                    if (instance_.program->has_context_transaction()) { throw; }
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "lane %u structured output failed: %s", lane,
                                       violation.what());
                    row_errors[row] = std::current_exception();
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    cancelled[row] = true;
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                if (decision.bad_words_rewind) {
                    // A banned word was completed. The request's sequence ends after this round's
                    // tokens before the rewound position, and the request queues again from there
                    // (requeue_request). When the round keeps a token, the sequence ends
                    // one token short of the requeued prompt, which the cache resumes from;
                    // otherwise its end is behind the prompt's and is not kept.
                    const std::uint32_t target   = *decision.bad_words_rewind;
                    const std::uint32_t accepted = decision.accepted_tokens;
                    const std::size_t generated  = request->generated.size();
                    if (!request->requeue || decision.finished() || accepted >= count ||
                        target > generated + accepted ||
                        (accepted != 0 && target != generated + accepted)) {
                        throw std::logic_error(
                            "output policy returned an invalid banned-word rewind");
                    }
                    output_tokens[row]  = accepted;
                    decisions[row]      = CommitDecision{
                             .accepted_tokens = std::max<std::uint32_t>(accepted, 1U),
                             .terminal        = true,
                             .cancelled       = false,
                             .stop_cut        = accepted == 0,
                    };
                    finish_reasons[row] = FinishReason::None;
                    continuations[row]  = ContinuationAction::Decode;
                    rewinds[row]        = target;
                    continue;
                }
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens)) ||
                    (decision.stop_hold_after &&
                     *decision.stop_hold_after >= decision.accepted_tokens)) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                // A turn that ends at a stop string which leaves the output continues, in a later
                // prompt, from the state before the token that begins the match. When that token
                // is in this round the sequence keeps the round's tokens before it and ends
                // there. When it was in an earlier round the Program has kept that state
                // (stop_cut). A turn that ends otherwise publishes everything it held.
                const bool stop_cut = decision.finished() && decision.stop_cut;
                const bool cut_here = stop_cut && decision.stop_hold_after.has_value();
                const std::uint32_t kept =
                    cut_here ? *decision.stop_hold_after + 1U : decision.accepted_tokens;
                output_tokens[row] = decision.accepted_tokens;
                decisions[row]     = CommitDecision{
                        .accepted_tokens = kept,
                        .terminal        = decision.finished(),
                        .cancelled       = false,
                        .prefix_execution_split_after =
                        decision.prefix_execution_split_after &&
                                *decision.prefix_execution_split_after <= kept
                            ? decision.prefix_execution_split_after
                            : std::nullopt,
                        .stop_hold_after =
                        decision.finished() ? std::nullopt : decision.stop_hold_after,
                        .stop_cut = stop_cut && !cut_here,
                };
                finish_reasons[row] = decision.finish_reason;
                continuations[row]  = decision.continuation;
                // A park (park_for_device_kv) ends the sequence after every token of the round,
                // as a rewind that keeps them all does, at a round whose tokens the output
                // published whole and that continues by decoding.
                if (decode_round && request->park_requested && request->requeue &&
                    !decision.finished() && !decision.stop_hold_after &&
                    !decision.prefix_execution_split_after &&
                    decision.continuation == ContinuationAction::Decode) {
                    decisions[row] = CommitDecision{
                        .accepted_tokens = decision.accepted_tokens,
                        .terminal        = true,
                        .cancelled       = false,
                    };
                    finish_reasons[row] = FinishReason::None;
                    rewinds[row]        = static_cast<std::uint32_t>(request->generated.size()) +
                                   decision.accepted_tokens;
                }
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = output_tokens[row];
                if (accepted == 0) { continue; }
                const auto& request = slots_[lane_indices[row]];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            if (discarded.status == ConsumeStatus::Consumed) {
                resources_.apply_discard(std::span<const LaneId>(lanes.data(), row_count),
                                         discarded);
            } else if (!instance_.program->has_context_transaction()) {
                throw std::logic_error("Program could not abort a failed pending batch");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ProgramCallScope program_call(*this);
            auto committed = instance_.program->commit(
                std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
                CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
            NINFER_CUDA_STAGE("commit");
            program_call.finish(committed.timing);
            // The commit samples and settles the unit's output, so its time belongs to the unit:
            // a decode round, or the prefill unit that emitted the first token.
            (decode_round ? cumulative_stats_.decode_seconds_total
                          : cumulative_stats_.prefill_seconds_total) +=
                static_cast<double>(committed.timing.elapsed_ns()) * 1e-9;
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            if (!instance_.program->has_context_transaction()) {
                resources_.release_failed_commit(std::span<const LaneId>(lanes.data(), row_count));
            }
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.row_count != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected = cancelled[row] ? CommitDisposition::CancelledReleased
                                               : decisions[row].terminal
                                                   ? CommitDisposition::Finishable
                                                   : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
            if (committed.captures[row].has_value() &&
                (decode_round || expected != CommitDisposition::Active)) {
                throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
            }
        }
        resources_.apply_commit(std::span<const LaneId>(lanes.data(), row_count), committed);
        const bool terminal_in_batch = std::any_of(
            decisions.begin(), decisions.begin() + static_cast<std::ptrdiff_t>(row_count),
            [](const CommitDecision& decision) { return decision.terminal; });

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request = slots_[lane_indices[row]];
            if (cancelled[row]) {
                request->generation_timings = committed.rows[row].timings;
                request->speculative_stats  = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            ++cumulative_stats_.decode_rounds;
            cumulative_stats_.decode_row_rounds += row_count;
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!cancelled[row]) {
                    cumulative_stats_.committed_decode_tokens += output_tokens[row];
                }
            }
        }

        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane     = lane_indices[row];
                const auto& request          = slots_[lane];
                const std::uint32_t accepted = output_tokens[row];
                if (!cancelled[row]) {
                    request->budget->commit(accepted);
                    // A banned-word rewind to this round's first token keeps none of its tokens.
                    if (decode_round && accepted != 0) {
                        Scheduling::consume_service_work(*request, accepted);
                    }
                }
                auto published = commit_output(*request);
                auto timing    = record_committed_output(request, accepted);
                append_output(request, std::move(published), std::move(timing));
                if (decisions[row].terminal) {
                    if (cancelled[row]) {
                        terminal_requests[terminal_count] = request;
                        terminal_lanes[terminal_count]    = lane;
                        terminal_reasons[terminal_count]  = finish_reasons[row];
                        terminal_errors[terminal_count]   = row_errors[row];
                        ++terminal_count;
                    } else {
                        request->model_state     = EngineRequestState::ModelFinished;
                        request->terminal_reason = finish_reasons[row];
                        if (rewinds[row]) {
                            request->generated.resize(*rewinds[row]);
                            request->requeue->target = *rewinds[row];
                        }
                    }
                } else if (committed.captures[row]) {
                    if (!request->is_prefilling()) {
                        throw std::logic_error("prompt-frontier capture lost its prefill owner");
                    }
                    const EngineRequestState post_capture_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                    if (terminal_in_batch) {
                        instance_.program->skip_capture(std::move(*committed.captures[row]));
                        request->model_state = post_capture_state;
                    } else {
                        reserve_active_capture(request, std::move(*committed.captures[row]),
                                               post_capture_state);
                    }
                    committed.captures[row].reset();
                    if (!request->capture_pending) {
                        request->model_state =
                            continuations[row] == ContinuationAction::ApplyTargetControl
                                ? EngineRequestState::ControlReady
                                : EngineRequestState::DecodeReady;
                    }
                } else {
                    request->model_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                }
            }
        } catch (...) {
            phase.finish();
            for (std::size_t index = 0; index < terminal_count; ++index) {
                remove_completed_slot(terminal_lanes[index]);
            }
            if (terminal_count != 0) {
                try {
                    publish_runtime_stats();
                } catch (...) {}
            }
            complete_terminal_rows(terminal_requests, terminal_reasons, terminal_errors,
                                   terminal_count);
            throw;
        }
        phase.finish();
        // Free the slots and publish the post-release snapshot once before waking the callers, as
        // the settle and cancel paths do, so runtime_stats() read after generate() returns
        // reflects the released lanes.
        for (std::size_t index = 0; index < terminal_count; ++index) {
            remove_completed_slot(terminal_lanes[index]);
        }
        if (terminal_count != 0) { publish_runtime_stats(); }
        complete_terminal_rows(terminal_requests, terminal_reasons, terminal_errors,
                               terminal_count);
    }

    void complete_terminal_rows(
        const std::array<std::shared_ptr<Request>, kMaximumConcurrency>& requests,
        const std::array<FinishReason, kMaximumConcurrency>& reasons,
        const std::array<std::exception_ptr, kMaximumConcurrency>& errors, std::size_t count) {
        for (std::size_t index = 0; index < count; ++index) {
            if (errors[index]) {
                complete_error(requests[index], errors[index]);
            } else {
                complete_success(requests[index], reasons[index]);
            }
        }
    }

    [[nodiscard]] std::shared_ptr<Request> active_capture_owner() const {
        std::shared_ptr<Request> request;
        for (std::uint32_t candidate = 0; candidate < max_concurrency_; ++candidate) {
            if (slots_[candidate] == nullptr || !slots_[candidate]->capture_pending) { continue; }
            if (request != nullptr) {
                throw std::logic_error("multiple requests own one active-capture transaction");
            }
            request = slots_[candidate];
            if (!request->lane || request->lane->value != candidate || !request->sequence) {
                throw std::logic_error("capture-pending request has no active sequence binding");
            }
        }
        return request;
    }

    void reserve_active_capture(const std::shared_ptr<Request>& request, CaptureOffer&& offer,
                                EngineRequestState post_capture_state) {
        if (!request->lane || !request->sequence || request->capture_pending ||
            post_capture_state == EngineRequestState::Materializing ||
            post_capture_state == EngineRequestState::Waiting ||
            post_capture_state == EngineRequestState::ModelFinished) {
            throw std::logic_error("committed capture offer has invalid Engine ownership");
        }
        std::uint64_t blocked = 0;
        {
            std::lock_guard lock(queue_mutex_);
            blocked = pending_.size();
        }
        for (const auto& active : slots_) {
            if (active != nullptr && active != request && !active->terminal_reason) { ++blocked; }
        }
        const std::uint32_t blocked_runnable_requests =
            blocked > std::numeric_limits<std::uint32_t>::max()
                ? std::numeric_limits<std::uint32_t>::max()
                : static_cast<std::uint32_t>(blocked);
        const auto reserved = resources_.reserve_active_capture(
            *instance_.program, *request->lane, std::move(offer), blocked_runnable_requests,
            CancellationFlagView{&request->cancelled});
        if (reserved == ResourceManagement::ActiveCaptureReserveResult::Skipped) {
            ++cumulative_stats_.active_captures_skipped;
            return;
        }
        request->capture_pending    = true;
        request->post_capture_state = post_capture_state;
        (void)progress_context_transaction(false);
    }

    // `paced` marks a step cut under the stall budget, which charges its request's projection by
    // whole chunks (prefill_step_quanta).
    void resolve_prefill_progress(
        const std::shared_ptr<Request>& request, typename ModelContract::PrefillProgress&& progress,
        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start, bool paced = false) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if constexpr (requires { progress.waiting_for_storage; }) {
            // A storage continuation performed no prefill unit. Charging it
            // here exhausts admission's compute projection merely by waiting.
            if (progress.waiting_for_storage) {
                if (progress.complete || progress.processed_prompt_tokens || progress.pending || progress.capture)
                    throw std::logic_error("storage wait also published prefill work");
                return;
            }
        }
        ++cumulative_stats_.host_work.prefill_units;
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
        if (const std::uint64_t quanta =
                progress.chunks > 1
                    ? prefill_run_quanta(progress.complete || progress.capture.has_value(),
                                         progress.processed_prompt_tokens, prefill_chunk_,
                                         request->paced_prefill_tokens)
                    : prefill_step_quanta(paced, progress.processed_prompt_tokens, prefill_chunk_,
                                          request->paced_prefill_tokens)) {
            Scheduling::consume_service_work(*request, quanta);
        }
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        request->computed_prompt_tokens += progress.processed_prompt_tokens;
        for (const auto& record : progress.prompt_logprobs) {
            request->prompt_logprobs.push_back(instance_.frontend.token_logprob(record));
        }
        if (progress.complete && request->options.execution.prompt_logprobs &&
            request->prompt_logprobs.size() != begin.prompt_tokens) {
            throw std::logic_error("a scored prompt completed without one record per token");
        }
        if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
            throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
        }
        if (progress.processed_prompt_tokens != 0) { publish_prompt_progress(request); }
        if (progress.capture) {
            if (progress.complete || progress.pending) {
                throw std::logic_error("prefill capture offer overlaps prompt completion");
            }
            reserve_active_capture(request, std::move(*progress.capture),
                                   EngineRequestState::Prefill);
            progress.capture.reset();
            return;
        }
        if (!progress.complete) { return; }
        if (!request->lane || !progress.pending) {
            throw std::logic_error("completed prefill has no lane or pending token");
        }
        if (!request->admitted_begin ||
            progress.summary.prompt_tokens != request->admitted_begin->prompt_tokens) {
            throw std::logic_error("runtime Begin summary differs from committed admission");
        }
        if (progress.summary != *request->admitted_begin) {
            // The prefix the prompt actually reused can differ from the admission's estimate once
            // other sequences' shared pages change (the sealed KV and the context cache move
            // pages between admission and prefill). The runtime's summary is the one the prefill
            // ran, so take it instead of failing the whole engine.
            *request->admitted_begin = progress.summary;
        }
        const std::uint32_t lane = request->lane->value;
        if (scheduler_.owns_prefill_lane(lane)) {
            scheduler_.clear_prefill_lane(lane);
            request_admission_check();
        }
        request->begin = progress.summary;
        record_branch_results(*request, progress.branches);
        const std::array<std::uint32_t, 1> lanes{lane};
        phase.finish();
        commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
        progress.pending.reset();
    }

    // A branched read's records as the result reports them: each branch's whole prompt length and
    // its first token's logprob record.
    void record_branch_results(Request& request,
                               std::span<const runtime::RawTokenLogprob> records) const {
        const auto& branches = request.options.execution.branches;
        if (records.empty() && branches == nullptr) { return; }
        if (branches == nullptr || records.size() != branches->size() || !request.begin) {
            throw std::logic_error("branched read completed without one record per branch");
        }
        request.branch_results.clear();
        request.branch_results.reserve(records.size());
        for (std::size_t branch = 0; branch < records.size(); ++branch) {
            BranchResult result;
            result.prompt_tokens = request.begin->prompt_tokens +
                                   static_cast<std::uint32_t>((*branches)[branch].tokens.size());
            result.first         = instance_.frontend.token_logprob(records[branch]);
            request.branch_results.push_back(std::move(result));
        }
    }

    // The lowest lane owning staged prefill that can advance now. A lane offering an active
    // capture, or whose media item still encodes in a concurrent overlay window, yields its unit.
    // The prompt tokens a staged-prefill lane has left to compute, a branched read's branches
    // included.
    [[nodiscard]] std::uint32_t remaining_prompt(std::uint32_t lane) const {
        const auto& request = slots_[lane];
        if (request == nullptr || !request->admitted_begin) { return 0U; }
        const BeginSummary& begin    = *request->admitted_begin;
        const std::uint64_t computed =
            std::uint64_t(begin.reused_prompt_tokens) + request->computed_prompt_tokens;
        const std::uint32_t branches =
            request->sequence ? instance_.program->pending_branch_tokens(*request->sequence) : 0U;
        return static_cast<std::uint32_t>(
                   begin.prompt_tokens > computed ? begin.prompt_tokens - computed : 0U) +
               branches;
    }

    // The prompt tokens before a staged-prefill lane's next step.
    [[nodiscard]] std::uint64_t prompt_position(std::uint32_t lane) const {
        const auto& request = slots_[lane];
        if (request == nullptr || !request->admitted_begin) { return 0U; }
        return std::uint64_t(request->admitted_begin->reused_prompt_tokens) +
               request->computed_prompt_tokens;
    }

    // Whether a lane other than `lane` generates: its next token waits behind `lane`'s step.
    [[nodiscard]] bool other_lane_streaming(std::uint32_t lane) const noexcept {
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            const auto& request = slots_[other];
            if (other != lane && request != nullptr &&
                !request->cancelled.load(std::memory_order_acquire) &&
                (request->is_decode_ready() || request->is_control_ready())) {
                return true;
            }
        }
        return false;
    }

    // The tokens `lane`'s next prefill step may take under the stall budget, or 0 for the planned
    // step: no budget, no other lane generating, or a planned step that fits.
    [[nodiscard]] std::uint32_t paced_prefill_cap(std::uint32_t lane) const {
        if (!pacing_.enabled() || !other_lane_streaming(lane)) { return 0; }
        const std::uint32_t planned = std::min(prefill_chunk_, remaining_prompt(lane));
        return pacing_.step_cap(prompt_position(lane), planned);
    }

    // True when every lane owning staged prefill has only a last chunk left that can share one
    // pass with others: a request admitted meanwhile can join that pass.
    [[nodiscard]] bool staged_prefills_share() const {
        std::uint64_t mask = scheduler_.prefill_lane_mask();
        if (mask == 0) { return false; }
        while (mask != 0) {
            const auto lane = static_cast<std::uint32_t>(std::countr_zero(mask));
            mask &= mask - 1U;
            const auto& request = lane < max_concurrency_ ? slots_[lane] : nullptr;
            if (request == nullptr || !request->is_prefilling() || request->capture_pending ||
                !request->sequence || !instance_.program->prefill_batch_unit(*request->sequence)) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] std::optional<std::uint32_t> runnable_prefill_lane() const {
        return scheduler_.select_runnable_prefill_lane(
            max_concurrency_, [&](std::uint32_t lane) -> std::optional<std::uint32_t> {
                const auto& request = slots_[lane];
                if (request == nullptr || request->storage_failure || request->storage_cancelling ||
                    !request->is_prefilling() || request->capture_pending ||
                    (request->sequence && instance_.program->vision_pending(*request->sequence))) {
                    return std::nullopt;
                }
                if constexpr (requires { instance_.program->memory_pending(*request->sequence); }) {
                    if (request->sequence && instance_.program->memory_pending(*request->sequence)) {
                        return std::nullopt;
                    }
                }
                return remaining_prompt(lane);
            });
    }

    // A prompt step across pipeline stages overlaps them by running chunk after chunk: K chunks
    // over S stages take the time of K + S - 1 instead of K * S. The step goes on while its request
    // is the only work. A request a free lane could take, or a cancellation, ends it at the next
    // chunk; other prompts and a waiting queue let it run kOverlappedChunksPerStage chunks a stage,
    // which keeps four fifths of the gain; and alone it returns to the boundary after
    // kOverlappedStepTime.
    static constexpr std::uint32_t kOverlappedChunksPerStage = 4;
    static constexpr auto kOverlappedStepTime                = std::chrono::seconds(4);

    [[nodiscard]] bool overlapped_prefill_goes_on(const Request& request, std::uint32_t lane,
                                                  std::uint32_t chunks, std::uint32_t overlap,
                                                  Clock::time_point started) {
        if (request.cancelled.load(std::memory_order_acquire)) { return false; }
        bool queued;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_) { return false; }
            queued = !pending_.empty();
        }
        if (scheduler_.yield_prefill_for_admission(
                queued, admission_check_pending_.load(std::memory_order_acquire),
                materializing_.has_value(), std::span(slots_).first(max_concurrency_))) {
            return false;
        }
        const bool waiting = queued || (scheduler_.prefill_lane_mask() & ~(1ULL << lane)) != 0;
        return chunks < kOverlappedChunksPerStage * overlap ||
               (!waiting && Clock::now() - started < kOverlappedStepTime);
    }

    void fail_storage_request(std::uint32_t lane, const std::exception_ptr& error) {
        const auto request = slots_[lane];
        if (!request || !request->lane || !request->sequence)
            throw std::logic_error("storage failure has no active request owner");
        request->storage_failure = error;
    }

    void run_prefill_step(const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        const auto prefill_lane = runnable_prefill_lane();
        if (!prefill_lane) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = *prefill_lane;
        const auto request       = slots_[lane];
        if (request == nullptr || !request->is_prefilling() || request->capture_pending) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        if (!request->sequence) {
            throw std::logic_error("prefill request has no sequence handle");
        }
        // Other lanes' last prompt chunks share the pass when the selected lane's step is a last
        // chunk too: one pass over the model instead of one per request. A branched read's steps
        // always run as such a pass.
        std::array<std::uint32_t, kMaximumConcurrency> batch{};
        std::size_t batch_size = 0;
        bool branched          = false;
        if (const auto unit = instance_.program->prefill_batch_unit(*request->sequence)) {
            const std::uint32_t capacity = instance_.program->prefill_batch_capacity();
            const std::uint32_t segment_capacity = instance_.program->prefill_batch_segments();
            std::uint32_t columns                = unit->tokens;
            std::uint32_t segments               = unit->segments;
            branched                             = unit->branched;
            batch[batch_size++]          = lane;
            std::uint64_t mask           = scheduler_.prefill_lane_mask();
            while (mask != 0) {
                const auto other = static_cast<std::uint32_t>(std::countr_zero(mask));
                mask &= mask - 1U;
                const auto& candidate = slots_[other];
                if (other == lane || other >= max_concurrency_ || candidate == nullptr ||
                    !candidate->is_prefilling() || candidate->capture_pending ||
                    !candidate->sequence) {
                    continue;
                }
                const auto other_unit = instance_.program->prefill_batch_unit(*candidate->sequence);
                // A branched read's pass holds its own segments only, so its answers do not depend
                // on what else runs.
                if (!other_unit || branched || other_unit->branched ||
                    other_unit->tokens > capacity - columns ||
                    other_unit->segments > segment_capacity - segments) {
                    continue;
                }
                columns += other_unit->tokens;
                segments += other_unit->segments;
                batch[batch_size++] = other;
            }
        }
        if (batch_size > 1 || branched) {
            run_prefill_batch(std::span<const std::uint32_t>(batch.data(), batch_size),
                              cancelled_at_unit_start, setup);
            return;
        }
        // While another lane generates, a step the cost model predicts to outlast the stall budget
        // is cut to one that fits it (EngineOptions::prefill_stall_budget_ms).
        const std::uint64_t step_prefix = prompt_position(lane);
        const std::uint32_t planned     = std::min(prefill_chunk_, remaining_prompt(lane));
        const std::uint32_t step_cap    = paced_prefill_cap(lane);
        const std::uint32_t overlap     = instance_.program->prefill_overlap();
        PrefillProceed proceed;
        // A step that overlaps the stages stays one chunk while another lane generates.
        if (overlap > 1 && step_cap == 0 && !other_lane_streaming(lane)) {
            proceed = [this, request, lane, overlap, started = Clock::now(),
                       chunks = std::uint32_t{1}](std::uint32_t completed) mutable {
                if (completed != 0) { publish_prompt_progress(request, completed); }
                return overlapped_prefill_goes_on(*request, lane, chunks++, overlap, started);
            };
        }
        setup.finish();
        ProgramCallScope program_call(*this);
        try {
            auto progress = instance_.program->advance_prefill(
                *request->sequence, &program_call.failed_timing(), step_cap, proceed);
            NINFER_CUDA_STAGE("prefill");
            program_call.finish(progress.timing);
            // Each chunk counts as a unit that ran ahead of the other lanes' prompts.
            for (std::uint32_t chunk = 0; chunk < std::max(progress.chunks, 1U); ++chunk) {
                scheduler_.record_prefill_unit(lane);
            }
            cumulative_stats_.prefill_seconds_total +=
                static_cast<double>(progress.timing.elapsed_ns()) * 1e-9;
            // The model predicts one chunk alone, which overlapped chunks do not time.
            if (progress.processed_prompt_tokens != 0 && progress.chunks <= 1) {
                pacing_.step_done(step_prefix, progress.processed_prompt_tokens,
                                  progress.timing.elapsed_ns());
            }
            const bool paced = step_cap != 0 && progress.processed_prompt_tokens < planned;
            if (paced) {
                ++cumulative_stats_.paced_prefill_steps;
                cumulative_stats_.paced_prefill_deferred_tokens +=
                    planned - progress.processed_prompt_tokens;
            }
            consume_armed_worker_failure();
            if (progress.complete && consume_armed_numerical_fault(armed_prefill_numerical_faults)) {
                throw runtime::NumericalFault("injected numerical fault at the end of a prompt");
            }
            resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start, paced);
            // A completed prefill already re-arms admission (owner cleared above). Re-arm again when
            // the request keeps prefilling: each prefill boundary is an admission point, so a waiting
            // request can be admitted to a free lane while another request is still prefilling.
            if (!progress.complete && request->is_prefilling()) { request_admission_check(); }
            publish_runtime_stats();
        } catch (const kvmem::MemoryError&) {
            fail_storage_request(lane, std::current_exception());
        }
    }

    // One pass computes the rest of every lane's prompt; each lane's step then completes on its
    // own, in lane order, exactly as a step that ran alone.
    void run_prefill_batch(std::span<const std::uint32_t> lanes,
                           const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start,
                           EnginePhaseScope& setup) {
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::uint64_t ran = 0;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            sequences[row] = *slots_[lanes[row]]->sequence;
            ran |= 1ULL << lanes[row];
        }
        scheduler_.record_prefill_units(ran);
        setup.finish();
        {
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->prefill_batch(
                std::span<const SequenceHandle>(sequences.data(), lanes.size()),
                &program_call.failed_timing());
            NINFER_CUDA_STAGE("prefill.batch");
            program_call.finish(timing);
            cumulative_stats_.prefill_seconds_total +=
                static_cast<double>(timing.elapsed_ns()) * 1e-9;
            ++cumulative_stats_.shared_prefill_passes;
            cumulative_stats_.shared_prefill_requests += lanes.size();
            consume_armed_worker_failure();
        }
        for (const std::uint32_t lane : lanes) {
            const auto request = slots_[lane];
            if (request == nullptr || !request->is_prefilling() || !request->sequence) {
                throw std::logic_error("batched prefill lane lost its request");
            }
            ProgramCallScope program_call(*this);
            auto progress =
                instance_.program->advance_prefill(*request->sequence, &program_call.failed_timing());
            NINFER_CUDA_STAGE("prefill");
            program_call.finish(progress.timing);
            resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
        }
        publish_runtime_stats();
    }

    // Shortest remaining work first among queued prefill-only reads (one output token), as
    // PrefillOnly (arXiv 2505.07203) schedules them: the reads trade the queue positions they hold
    // by their prompt tokens less the tokens their wait has earned, so a long read cannot starve.
    // Other requests keep their positions, and a blocked head the scheduler protects keeps its
    // place: nothing moves while one is protected.
    static constexpr double kReadAgingTokensPerSecond = 4096.0;

    void order_prefill_reads() {
        if (scheduler_.protection_epoch()) { return; }
        std::lock_guard lock(queue_mutex_);
        std::vector<std::size_t> positions;
        std::vector<std::pair<double, std::shared_ptr<Request>>> reads;
        const Clock::time_point now = Clock::now();
        for (std::size_t index = 0; index < pending_.size(); ++index) {
            const std::shared_ptr<Request>& request = pending_[index];
            if (request->options.execution.requested_output_tokens > 1) { continue; }
            double work = request->prompt_summary.prompt_tokens;
            if (const auto& branches = request->options.execution.branches) {
                for (const runtime::ReadBranch& branch : *branches) {
                    work += static_cast<double>(branch.tokens.size());
                }
            }
            const double waited = std::chrono::duration<double>(now - request->submitted).count();
            positions.push_back(index);
            reads.emplace_back(work - kReadAgingTokensPerSecond * waited, request);
        }
        if (reads.size() < 2) { return; }
        std::stable_sort(reads.begin(), reads.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (std::size_t k = 0; k < reads.size(); ++k) {
            pending_[positions[k]] = std::move(reads[k].second);
        }
    }

    [[nodiscard]] FifoSnapshot pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return Scheduling::fifo_snapshot(pending_);
    }

    [[nodiscard]] bool has_pending_requests() const {
        std::lock_guard lock(queue_mutex_);
        return !pending_.empty();
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        return true;
    }

    void on_waiting_removed(const std::shared_ptr<Request>& request) noexcept {
        scheduler_.on_waiting_removed(request->id);
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            request->options.execution.publication_order = request->publication_order;
            std::array<std::uint32_t, 2> anchors{};
            std::size_t anchor_count = 0;
            if constexpr (kLegacyContextCache) {
                if (branch_anchors_) {
                    if (const std::optional<std::uint32_t> anchor =
                            resources_.branch_anchor_frontier(*instance_.program, request->prompt)) {
                        anchors[anchor_count++] = *anchor;
                    }
                }
                if (endpoint_anchors_) {
                    if (const std::optional<std::uint32_t> anchor =
                            resources_.endpoint_anchor_frontier(*instance_.program,
                                                                request->prompt)) {
                        anchors[anchor_count++] = *anchor;
                    }
                }
            }
            request->base_plan.emplace(instance_.program->plan_request(
                request->prompt, request->options.execution,
                std::span<const std::uint32_t>(anchors.data(), anchor_count)));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    [[nodiscard]] ResourceInspection inspect_admission(const std::shared_ptr<Request>& request,
                                                       PlanningAllowance allowance) {
        allowance.cancellation = &request->cancelled;
        allowance.control_deadline_ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           request->deadline.time_since_epoch())
                                           .count());
        return resources_.inspect(*instance_.program, request->prompt, *request->base_plan,
                                  request->publication_order, allowance);
    }

    // Hybrid prefix cache: copies a blocked head's Host-only blocks into spare Device cache while
    // it waits (hybrid-prefix-cache-spec §6.6).
    void prefetch_blocked_head(const std::shared_ptr<Request>& head) {
        if constexpr (!kLegacyContextCache) {
            resources_.prefetch_blocked_head(*instance_.program, head->prompt, *head->base_plan,
                                             head->publication_order);
        } else {
            (void)head;
        }
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        on_waiting_removed(request);
        complete_error(request, std::move(error));
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress progress_context_transaction(bool yield_requested) {
        const std::optional<ContextTransactionKind> kind = resources_.context_transaction_kind();
        if (kind.has_value() != instance_.program->has_context_transaction()) {
            throw std::logic_error("Engine and Program disagree on context-transaction ownership");
        }
        if (!kind) { return AdmissionProgress::None; }
        DetailScope detail(*this, &RuntimeHostWorkStats::context_progress_ns,
                           &RuntimeHostWorkStats::context_progress_invocations,
                           nvtx::Name::ContextProgress);
        ++cumulative_stats_.host_work.control_units;

        const std::shared_ptr<Request> capture = active_capture_owner();
        std::atomic<bool> yield{yield_requested};
        CancellationFlagView cancellation{&yield};
        switch (*kind) {
        case ContextTransactionKind::Materialization: {
            if (!materializing_ || capture) {
                throw std::logic_error("materialization has conflicting Engine ownership");
            }
            const MaterializingRequest& control = *materializing_;
            const std::uint32_t lane            = control.destination.value;
            const auto& request                 = control.request;
            if (request == nullptr || !request->is_materializing() || request->lane ||
                request->sequence || request->budget || lane >= max_concurrency_ ||
                slots_[lane] != nullptr) {
                throw std::logic_error("materializing request has invalid Engine ownership");
            }
            cancellation = CancellationFlagView{&request->cancelled};
            break;
        }
        case ContextTransactionKind::ActiveCapture:
            if (materializing_ || !capture) {
                throw std::logic_error("active capture has conflicting Engine ownership");
            }
            cancellation = CancellationFlagView{&capture->cancelled};
            break;
        }

        auto outcome = resources_.progress_context_transaction(*instance_.program, cancellation);
        return std::visit(
            [&](auto&& terminal) -> AdmissionProgress {
                using Outcome = std::decay_t<decltype(terminal)>;
                if constexpr (std::is_same_v<Outcome, ContextTransactionInProgress>) {
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::MaterializationOutcome>) {
                    if (*kind != ContextTransactionKind::Materialization || !materializing_) {
                        throw std::logic_error(
                            "materialization outcome has no Engine control record");
                    }
                    MaterializingRequest& control = *materializing_;
                    const std::uint32_t lane      = control.destination.value;
                    const auto request            = control.request;
                    if (terminal.status == ContextTransactionStatus::Aborted) {
                        if (terminal.activation) {
                            throw std::logic_error(
                                "aborted materialization retained an activation");
                        }
                        materializing_.reset();
                        if (!terminal.failure.empty()) {
                            ++cumulative_stats_.context_cache_exhausted_requests;
                            consecutive_context_cache_exhaustions_.fetch_add(
                                1, std::memory_order_relaxed);
                            complete_error(request, std::make_exception_ptr(RequestError(
                                                        RequestErrorKind::Overloaded,
                                                        "context cache exhausted: " +
                                                            terminal.failure)));
                        } else {
                            complete_detached_cancelled(request);
                        }
                        request_admission_check();
                        publish_runtime_stats();
                        return AdmissionProgress::ControlProgress;
                    }
                    if (terminal.status != ContextTransactionStatus::Published ||
                        !terminal.activation) {
                        throw std::logic_error("published materialization has no adoption token");
                    }
                    auto activation = std::move(*terminal.activation);
                    terminal.activation.reset();
                    const SequenceHandle sequence = activation.sequence();
                    resources_.adopt(*instance_.program, std::move(activation));
                    consecutive_context_cache_exhaustions_.store(0, std::memory_order_relaxed);
                    request->sequence.emplace(sequence);
                    request->tool_penalty_exempt = false;
                    sync_request_sampling(*request);
                    request->budget.emplace(std::move(control.budget));
                    request->lane.emplace(control.destination);
                    request->remaining_service_work      = control.summary.service_work_quanta;
                    request->backfill_epoch              = control.protection_epoch;
                    request->backfill_class              = control.backfill_class;
                    request->materialization_diagnostics = terminal.diagnostics;
                    request->model_state                 = EngineRequestState::Prefill;
                    if (!request->queue_wait_recorded) {
                        request->host_timing.queue_wait_ns =
                            elapsed_ns(request->submitted, Clock::now());
                        request->queue_wait_recorded = true;
                    }
                    slots_[lane]                 = request;
                    record_prefix_selection(control.summary);
                    materializing_.reset();
                    scheduler_.set_prefill_lane(lane);
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::ActiveCaptureOutcome>) {
                    if (*kind != ContextTransactionKind::ActiveCapture || !capture) {
                        throw std::logic_error("active-capture outcome has no Engine owner");
                    }
                    if (terminal.status == ContextTransactionStatus::Published) {
                        ++cumulative_stats_.active_captures_completed;
                    } else if (terminal.status == ContextTransactionStatus::Aborted) {
                        ++cumulative_stats_.active_captures_aborted;
                    } else {
                        throw std::logic_error("active capture returned an invalid terminal state");
                    }
                    capture->capture_pending = false;
                    capture->model_state     = capture->post_capture_state;
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                }
                throw std::logic_error("unknown resource transaction outcome");
            },
            std::move(outcome));
    }

    [[nodiscard]] AdmissionProgress
    admit_planned_request(const std::shared_ptr<Request>& request,
                          typename ResourceManagement::Choice&& choice, AdmissionGrant grant) {
        if (Clock::now() >= request->deadline) {
            const AdmissionProgress progress = remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }

        const LaneId destination         = choice.destination();
        const std::uint32_t lane         = destination.value;
        const RequestPlanSummary summary = choice.summary();
        if (grant.request_id() != request->id ||
            grant.service_work_quanta() != summary.service_work_quanta ||
            !scheduler_.validate_grant(grant)) {
            throw std::logic_error("admission choice lost its Scheduler grant");
        }
        GenerationBudget prepared_budget(summary.effective_output_tokens,
                                         summary.effective_limit_reason);
        try {
            request->generated.reserve(request->generated.size() +
                                       summary.effective_output_tokens);
        } catch (...) {
            const AdmissionProgress progress =
                remove_pending_error(request, std::current_exception());
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        MaterializingRequest control{
            .request          = request,
            .destination      = destination,
            .budget           = std::move(prepared_budget),
            .summary          = summary,
            .backfill_class   = grant.backfill_class(),
            .protection_epoch = grant.protection_epoch(),
            .started          = Clock::now(),
        };

        if (ngram_archive_ && !request->ngram_admission_checked) {
            request->ngram_admission_checked = true;
            request->ngram_archive =
                request->prompt.bind_ngram(*ngram_archive_, request->options.ngram_session);
        }
        typename ResourceManagement::MaterializationReserveResult reserved;
        try {
            reserved = resources_.reserve_materialization(
                *instance_.program, std::move(choice), std::move(request->prompt),
                CancellationFlagView{&request->cancelled});
        } catch (const std::bad_alloc& oom) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                               "out of memory during materialization reserve: %s", oom.what());
            oom_backoff_ = kOomBackoffIterations;
            (void)recovery_streak_.record_failure(Clock::now());
            if (!erase_pending(request)) {
                // The prompt was already moved into reserve_materialization before the
                // throw, so the request is unrecoverable.  This is a logic error — the
                // request must have been in pending_ — but we cannot serve it with a
                // moved-from prompt.  Fail hard rather than silently producing garbage.
                throw std::logic_error("OOM admission lost its waiting request");
            }
            on_waiting_removed(request);
            force_complete_error(request, oom_fallback_error_);
            try { publish_runtime_stats(); } catch (...) {}
            request_admission_check();
            return AdmissionProgress::ControlProgress;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Stale) {
            request_admission_check();
            return AdmissionProgress::ControlProgress;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Aborted) {
            if (!erase_pending(request)) {
                throw std::logic_error("aborted materialization lost its waiting request");
            }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }
        if (!erase_pending(request)) {
            throw std::logic_error("admitted request disappeared from the FIFO queue");
        }
        release_planning_state(request);
        if (materializing_ || slots_[lane] != nullptr) {
            throw std::logic_error("reserved materialization destination is not empty");
        }
        request->model_state = EngineRequestState::Materializing;
        materializing_.emplace(std::move(control));
        scheduler_.commit_admission(std::move(grant));
        publish_generation_start(
            request, BeginSummary{.prompt_tokens        = summary.prompt_tokens,
                                  .reused_prompt_tokens = summary.reusable_prompt_tokens,
                                  .prefix_reuse_path    = summary.prefix_reuse_path});

        publish_runtime_stats();
        return progress_context_transaction(false);
    }

    AdmissionProgress try_admit_one() {
        const auto other_runnable = static_cast<std::uint32_t>(
            std::count_if(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && !request->capture_pending &&
                       (request->is_decode_ready() || request->is_prefilling());
            }));
        const PlanningAllowance allowance = PlanningAllowance::boundary(
            other_runnable, planning_now_ns(), thorough_admission_search_);
        DetailScope detail(*this, &RuntimeHostWorkStats::admission_policy_ns,
                           &RuntimeHostWorkStats::admission_policy_invocations,
                           nvtx::Name::AdmissionPolicy);
        bool control_progress = false;
        for (;;) {
            order_prefill_reads();
            const FifoSnapshot queued = pending_snapshot();
            if (queued.empty()) {
                scheduler_.observe_fifo_head(std::nullopt);
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::shared_ptr<Request>& head = queued.head();
            scheduler_.observe_fifo_head(head->id);
            if (head->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(head)) {
                    on_waiting_removed(head);
                    complete_detached_cancelled(head);
                    publish_runtime_stats();
                    control_progress = true;
                }
                continue;
            }
            if (Clock::now() >= head->deadline) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::QueueTimeout,
                              "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }

            try {
                ensure_base_plan(head);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            // Inspection is read-only: a throw here (e.g. a planning invariant or an arena
            // overflow) must fail only this waiting request, not the whole Engine. A single
            // bad admission must never accumulate worker recoveries into a global fail-all.
            // The inspection result is move-only, so it is emplaced in place rather than
            // assigned after a default construction.
            std::optional<ResourceInspection> head_inspection;
            try {
                head_inspection.emplace(inspect_admission(head, allowance));
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            if (head_inspection->readiness == Readiness::WaitingForIO) {
                // A background read can complete even on an idle engine. Leave
                // the head queued, run active lanes and poll at the next boundary.
                request_admission_check();
                return AdmissionProgress::None;
            }
            if (head_inspection->readiness == Readiness::PermanentlyInfeasible) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::ContextLengthExceeded,
                              "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }
            if (head_inspection->readiness == Readiness::Ready ||
                head_inspection->readiness == Readiness::NeedsTransfer) {
                if (!head_inspection->choice) {
                    throw std::logic_error("ready resource inspection has no admission choice");
                }
                AdmissionGrant grant = scheduler_.grant_head(
                    head->id, head_inspection->choice->summary().service_work_quanta);
                return admit_planned_request(head, std::move(*head_inspection->choice),
                                             std::move(grant));
            }

            const ActiveAdmissionSet active =
                scheduler_.active_admission_set(slots_, max_concurrency_);
            if (active.size == 0) {
                // No active lane will release anything, so the head cannot wait its way in. Fail
                // only this request: a throw would stop the worker and refuse every later request.
                ++cumulative_stats_.context_cache_exhausted_requests;
                consecutive_context_cache_exhaustions_.fetch_add(1, std::memory_order_relaxed);
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::Overloaded,
                              "context cache exhausted: an idle Engine found no placement")));
                control_progress = true;
                continue;
            }
            if (!scheduler_.protect_blocked_head(head->id, active.span(),
                                                 instance_.program->resource_revision())) {
                prefetch_blocked_head(head);
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::optional<std::uint64_t> protection_epoch = scheduler_.protection_epoch();
            if (!protection_epoch) {
                throw std::logic_error("blocked FIFO head has no protection epoch");
            }

            std::array<SequenceHandle, kMaximumConcurrency> persistent_borrowers{};
            std::size_t persistent_borrower_count = 0;
            for (const auto& active_request : slots_) {
                if (active_request == nullptr ||
                    active_request->backfill_class != BackfillClass::Persistent ||
                    active_request->backfill_epoch != *protection_epoch) {
                    continue;
                }
                if (!active_request->sequence) {
                    throw std::logic_error("persistent borrower has no sequence reservation");
                }
                persistent_borrowers[persistent_borrower_count++] = *active_request->sequence;
            }

            for (const std::shared_ptr<Request>& candidate : queued.backfill_candidates()) {
                if (candidate->cancelled.load(std::memory_order_acquire)) {
                    if (erase_pending(candidate)) {
                        on_waiting_removed(candidate);
                        complete_detached_cancelled(candidate);
                        publish_runtime_stats();
                        control_progress = true;
                    }
                    continue;
                }
                if (Clock::now() >= candidate->deadline) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for admission")));
                    control_progress = true;
                    continue;
                }
                try {
                    ensure_base_plan(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                // Same per-request isolation as the FIFO head: a throwing inspection rejects
                // only this backfill candidate and leaves the rest of the Engine running.
                // Move-only inspection result, so emplaced in place.
                std::optional<ResourceInspection> candidate_inspection;
                try {
                    candidate_inspection.emplace(inspect_admission(candidate, allowance));
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                if (candidate_inspection->readiness == Readiness::PermanentlyInfeasible) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::ContextLengthExceeded,
                                       "request reservation exceeds Engine shared KV capacity")));
                    control_progress = true;
                    continue;
                }
                if ((candidate_inspection->readiness != Readiness::Ready &&
                     candidate_inspection->readiness != Readiness::NeedsTransfer) ||
                    !candidate_inspection->choice) {
                    continue;
                }
                const auto proof = resources_.prove_persistent_backfill(
                    *instance_.program, *head->base_plan, *candidate_inspection->choice,
                    std::span<const SequenceHandle>(persistent_borrowers.data(),
                                                    persistent_borrower_count));
                if (!proof) { continue; }
                const RequestPlanSummary& candidate_plan = candidate_inspection->choice->summary();
                auto grant =
                    scheduler_.qualify_backfill(candidate->id, candidate_plan.service_work_quanta,
                                                active.span(), proof->resource_revision());
                if (grant) {
                    return admit_planned_request(
                        candidate, std::move(*candidate_inspection->choice), std::move(*grant));
                }
            }
            // No backfill: the head's wait can move its Host-only blocks onto the Device.
            prefetch_blocked_head(head);
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
    }

    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        ProgramCallScope program_call(*this);
        auto pending = instance_.program->decode(
            membership.sequence_span(), membership.budget_span(), &program_call.failed_timing());
        NINFER_CUDA_STAGE("decode");
        program_call.finish(pending.execution_timing());
        cumulative_stats_.decode_seconds_total +=
            static_cast<double>(pending.execution_timing().elapsed_ns()) * 1e-9;
        pacing_.round_done(pending.execution_timing().elapsed_ns());
        commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
        publish_runtime_stats();
    }

    // A sequence whose Device KV lease can no longer grow finishes at the frontier its lease
    // covers. When the pool ran out of space, retained cache is released first so the answer can
    // continue. When that is not enough a request is parked instead (park_for_device_kv), and only
    // a lease that still cannot take its smallest step and finds no request to park has its
    // remaining budget bounded, so that finish carries the request's generation limit reason
    // instead of the sequence running past its lease and failing a launch.
    void apply_device_kv_lease_settlements() {
        if (!kv_lease_growth_) { return; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !request->is_decode_ready() || !request->sequence ||
                !request->budget) {
                continue;
            }
            if (const auto shortfall =
                    instance_.program->device_kv_lease_shortfall(*request->sequence)) {
                const std::uint32_t released = resources_.reclaim_device_kv_for_lease(
                    *instance_.program, shortfall->main_pages, shortfall->backend_pages);
                if (instance_.program->resume_device_kv_lease(*request->sequence)) {
                    request->lease_hold = false;
                    if (released != 0) {
                        ++cumulative_stats_.kv_lease_reclaimed_extensions;
                        publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                                           "Device KV lease of lane %u extended: released %u "
                                           "retained cache owner(s)",
                                           lane, released);
                    }
                    continue;
                }
                if (park_for_device_kv(lane)) { continue; }
                request->lease_hold = false;
                if (!request->lease_shortfall_reported) {
                    request->lease_shortfall_reported = true;
                    ++cumulative_stats_.kv_lease_cut_requests;
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                       "Device KV lease of lane %u cannot grow after releasing %u "
                                       "retained cache owner(s); still short %u main / %u backend "
                                       "pages for its smallest step, so the answer ends early "
                                       "with finish_reason length",
                                       lane, released, shortfall->main_pages,
                                       shortfall->backend_pages);
                }
            }
            request->lease_hold = false;
            const std::uint32_t control = request->output.control_suffix_tokens();
            const std::optional<std::uint32_t> limit =
                instance_.program->device_kv_lease_settlement_tokens(*request->sequence, control);
            if (limit) { request->budget->cap_remaining(*limit); }
        }
    }

    // Whether lane `short_lane`, whose Device KV lease the pool cannot extend, waits for a park
    // instead of ending early. The oldest active request (by submission) is never parked, so it
    // always reaches its end: the startup minimum of the pool, max(--max-context, the requests)
    // pages, holds it alone. Any other short request parks itself; the oldest parks the youngest
    // decoding request that can queue again, and sits out the rounds until the pages come back,
    // since its settled lease keeps a single step only. A parked request's next commit ends its
    // sequence after the round's tokens, its state goes to the cache like a finished turn's, and
    // it queues again at the head with its generated tokens as part of its prompt
    // (requeue_request); its client's stream stays open.
    [[nodiscard]] bool park_for_device_kv(std::uint32_t short_lane) {
        if (!parking_) { return false; }
        const auto parkable = [](const std::shared_ptr<Request>& request) {
            return request != nullptr && request->requeue && request->is_decode_ready() &&
                   !request->capture_pending && request->sequence && request->budget;
        };
        std::optional<std::uint32_t> oldest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || request->is_waiting()) { continue; }
            if (!oldest || request->publication_order < slots_[*oldest]->publication_order) {
                oldest = lane;
            }
        }
        const auto& request = slots_[short_lane];
        if (oldest != short_lane) {
            if (!parkable(request)) { return false; }
            request->park_requested = true;
            return true;
        }
        std::optional<std::uint32_t> youngest;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& candidate = slots_[lane];
            if (lane == short_lane || !parkable(candidate)) { continue; }
            if (candidate->park_requested) {
                // A park already pending frees its pages at the next boundary.
                request->lease_hold = true;
                return true;
            }
            if (!youngest ||
                candidate->publication_order > slots_[*youngest]->publication_order) {
                youngest = lane;
            }
        }
        if (!youngest) { return false; }
        slots_[*youngest]->park_requested = true;
        request->lease_hold               = true;
        return true;
    }

    void run_control_batch(const ControlMembership& membership) {
        nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                        static_cast<std::uint64_t>(membership.size));
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() !=
                static_cast<std::size_t>(membership.row_stride) * membership.size) {
            throw std::logic_error("thinking control membership is invalid");
        }

        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        bool generated_staged         = false;
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < membership.size; ++row) {
                const auto& request = slots_[membership.lanes[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };

        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr) {
                throw std::logic_error("thinking control membership lost its request");
            }
            generated_sizes[row] = request->generated.size();
        }
        generated_staged = true;
        try {
            for (std::size_t row = 0; row < membership.size; ++row) {
                const std::uint32_t lane = membership.lanes[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->is_control_ready() ||
                    request->capture_pending || !request->budget || !request->sequence ||
                    !request->lane || request->lane->value != lane) {
                    throw std::logic_error("thinking control row lost its active request");
                }
                const std::span<const TokenId> tokens =
                    std::span<const TokenId>(membership.tokens)
                        .subspan(row * membership.row_stride, membership.row_stride);
                const OutputDecision decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                    (decision.continuation != ContinuationAction::Decode &&
                     decision.continuation != ContinuationAction::ApplyTargetControl) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                prefix_execution_splits[row] = decision.prefix_execution_split_after;
                if (request->generated.size() > request->generated.capacity() ||
                    tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error(
                        "admission did not reserve thinking-control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
            }
            phase.pause_range();
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
                membership.sequence_span(), membership.tokens, membership.row_stride,
                std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                              membership.size),
                &program_call.failed_timing());
            program_call.finish(timing);
            // Forced control tokens are counted as committed decode tokens below, so their
            // execution time belongs to the decode total as well.
            cumulative_stats_.decode_seconds_total +=
                static_cast<double>(timing.elapsed_ns()) * 1e-9;
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;

        ++cumulative_stats_.host_work.control_units;
        for (const std::uint32_t lane : membership.lane_span()) {
            ++slots_[lane]->host_timing.control_units;
        }

        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            request->budget->commit(membership.row_stride);
            Scheduling::consume_service_work(*request, membership.row_stride);
            cumulative_stats_.committed_decode_tokens += membership.row_stride;
            auto timing = record_committed_output(request, membership.row_stride);
            append_output(request, commit_output(*request), std::move(timing));
            request->model_state = request->output.pending_control_tokens().empty()
                ? EngineRequestState::DecodeReady : EngineRequestState::ControlReady;
        }
        publish_runtime_stats();
    }

    // Recover from any std::bad_alloc in the work loop (and, with recover_invariant_failures, any
    // std::logic_error) by clearing active state and continuing.  The most common trigger is
    // device-KV reservation failure, but host allocations can also trigger it.  Errors active and
    // materializing requests, resets the scheduler and program state, but leaves pending requests
    // in the FIFO so they can retry once memory is freed.  The worker loop continues after this.
    // The worker holds execution_mutex_ across the failing operation and this cleanup.
    //
    // The cleanup frees pages, StateImages and Host KV that work issued before the failure may
    // still reference, so the device is synchronized first; a device that cannot be synchronized
    // refuses recovery and the caller latches. The cleanup also releases the startup-pinned
    // grafts; they are reinstalled exactly as startup did, and an Engine that cannot reinstall
    // them is not serving what it was configured with, so it latches too. Returns false when the
    // caller must latch.
    [[nodiscard]] bool recover_from_oom_locked(std::exception_ptr error) noexcept {
        if (!error) { error = oom_fallback_error_; }
        try {
            device_.synchronize();
        } catch (...) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                               "worker recovery: device synchronization failed - latching");
            return false;
        }
        try { scheduler_.reset(); } catch (...) {}
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        try { materializing_.reset(); } catch (...) {}
        cleanup_program_locked();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                auto slot_request = std::move(slots_[lane]);
                slots_[lane].reset();
                force_complete_error(slot_request, error);
            }
        }
        if (materializing_request != nullptr) {
            force_complete_error(materializing_request, error);
        }
        if constexpr (kLegacyContextCache) {
            try {
                instance_.inject_pinned_grafts();
                device_.synchronize();
                catalog_pinned_grafts();
            } catch (...) {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "worker recovery: startup grafts could not be reinstalled - "
                                   "latching");
                return false;
            }
        }
        ++cumulative_stats_.engine_recoveries;
        // The failing unit may have consumed the admission check: re-arm it so the still-pending
        // FIFO requests are inspected again without waiting for a new submission.
        request_admission_check();
        try { publish_runtime_stats(); } catch (...) {}
        return true;
    }

    enum class ProgramCleanup : std::uint8_t {
        Failure,
        // The orderly stop: the Program may persist what it caches before dropping it.
        Shutdown,
    };

    // Drops every Program owner and the Engine's catalog of them. Reports when the Program had to
    // rebuild its context stores because an owner could not be released cleanly.
    void cleanup_program_locked(ProgramCleanup cleanup = ProgramCleanup::Failure) noexcept {
        // The cleanup frees physical state that work issued before a failure may still
        // reference; wait for the device first. A device that cannot synchronize is freed anyway:
        // the Engine is latching or shutting down at that point.
        try { device_.synchronize(); } catch (...) {}
        decltype(instance_.program->fail_all_cleanup()) leaked;
        try {
            leaked = cleanup == ProgramCleanup::Shutdown ? instance_.program->shutdown_cleanup()
                                                         : instance_.program->fail_all_cleanup();
        } catch (...) {}
        try { resources_.clear_after_program_cleanup(); } catch (...) {}
        if (leaked) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                               "recovery rebuilt the context stores: cleanup left %u main / %u "
                               "backend Device KV pages, %u Device and %u Host StateImages and "
                               "%zu Host KV bytes without an owner",
                               leaked->device_main_kv_pages, leaked->device_backend_kv_pages,
                               leaked->device_state_slots, leaked->host_state_slots,
                               leaked->host_kv_bytes);
        }
    }

    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state.
    void fail_all_locked(std::exception_ptr error,
                         ProgramCleanup cleanup = ProgramCleanup::Failure) noexcept {
        std::deque<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.swap(pending_);
        }
        try { scheduler_.reset(); } catch (...) {}
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        try { materializing_.reset(); } catch (...) {}
        // An orderly stop saves the prefix cache during the Program cleanup, which takes seconds
        // for a large Host tier: answer every request first rather than after the save.
        if (cleanup == ProgramCleanup::Shutdown) {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) { answer_error(slots_[lane], error); }
            }
            if (materializing_request != nullptr) { answer_error(materializing_request, error); }
            for (const auto& request : pending) { force_complete_error(request, error); }
            pending.clear();
        }
        cleanup_program_locked(cleanup);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                auto slot_request = std::move(slots_[lane]);
                slots_[lane].reset();
                force_complete_error(slot_request, error);
            }
        }
        if (materializing_request != nullptr) {
            force_complete_error(materializing_request, error);
        }
        for (const auto& request : pending) { force_complete_error(request, error); }
        try { publish_runtime_stats(); } catch (...) {}
    }

    void crash_locked(const std::exception_ptr& error) noexcept {
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error, "worker crash: %s", e.what());
        } catch (...) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                               "worker crash: unknown exception");
        }
        HostPhaseMeasurement cleanup = begin_host_phase();
        fail_all_locked(error);
        finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
        try {
            publish_runtime_stats();
        } catch (...) {}
    }

    // Catalogs each graft the Program holds pinned as an external shared prefix, so requests that
    // select it by name plan against it.
    void catalog_pinned_grafts() {
        for (auto& entry : instance_.program->graft_catalog_entries()) {
            const std::uint32_t rm_slot = resources_.register_external_shared_prefix(
                std::move(entry.handle), std::move(entry.summary));
            instance_.program->set_graft_rm_slot(entry.name, rm_slot);
        }
    }

    // Session operations copy device state, so a suspended model resumes for them when it may.
    void ensure_resident_locked() {
        if (!suspended_.load(std::memory_order_acquire)) { return; }
        if (!auto_resume_.load(std::memory_order_acquire)) {
            throw RequestError(RequestErrorKind::Unavailable, "model is suspended");
        }
        device_.bind_to_current_thread();
        resume_locked();
    }

    void require_suspend_enabled() const {
        if (!state_snapshot_) {
            throw std::invalid_argument(
                "model suspend is disabled; start the Engine with suspend enabled");
        }
    }

    // Under the execution mutex.
    void resume_locked() {
        if (!suspended_.load(std::memory_order_acquire)) { return; }
        try {
            last_resume_ = instance_.resume(device_, *state_snapshot_,
                                            weight_snapshot_ ? &*weight_snapshot_ : nullptr);
        } catch (const std::exception& error) {
            last_residency_error_ = error.what();
            publish_residency();
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error, "model resume failed: %s",
                               error.what());
            throw;
        }
        last_residency_error_.clear();
        ++resume_count_;
        suspended_.store(false, std::memory_order_release);
        publish_residency();
        publish_runtime_stats();
        queue_cv_.notify_all();
    }

    // Under the execution mutex, while suspended, from the worker.
    void serve_suspended_queue_locked() {
        bool queued = false;
        {
            std::lock_guard lock(queue_mutex_);
            queued = !pending_.empty();
        }
        if (!queued) { return; }
        if (auto_resume_.load(std::memory_order_acquire)) {
            try {
                resume_locked();
                return;
            } catch (const std::exception& error) {
                fail_pending_locked(std::make_exception_ptr(RequestError(
                    RequestErrorKind::Unavailable,
                    std::string("model resume failed: ") + error.what())));
                return;
            }
        }
        fail_pending_locked(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "model is suspended")));
    }

    // Ends every queued request with `error`; nothing is admitted or running when this is called.
    void fail_pending_locked(const std::exception_ptr& error) {
        std::vector<std::shared_ptr<Request>> failed;
        {
            std::lock_guard lock(queue_mutex_);
            failed.assign(pending_.begin(), pending_.end());
            pending_.clear();
        }
        for (const auto& request : failed) { scheduler_.on_waiting_removed(request->id); }
        for (const auto& request : failed) { complete_error(request, error); }
        if (!failed.empty()) {
            request_admission_check();
            publish_runtime_stats();
        }
    }

    void publish_residency() {
        ResidencyStatus status;
        status.enabled     = state_snapshot_.has_value();
        status.state       = suspended_.load(std::memory_order_acquire) ? ModelResidency::Suspended
                                                                        : ModelResidency::Resident;
        status.auto_resume = auto_resume_.load(std::memory_order_acquire);
        if (status.enabled) {
            status.releasable_device_bytes = instance_.releasable_device_bytes();
            status.host_snapshot_bytes =
                state_snapshot_->bytes() + (weight_snapshot_ ? weight_snapshot_->bytes() : 0);
            status.host_reserved_bytes =
                state_snapshot_->host_capacity_bytes() +
                (weight_snapshot_ ? weight_snapshot_->host_capacity_bytes() : 0);
        }
        status.suspend_count = suspend_count_;
        status.resume_count  = resume_count_;
        status.last_suspend  = last_suspend_;
        status.last_resume   = last_resume_;
        status.last_error    = last_residency_error_;
        std::lock_guard lock(stats_mutex_);
        published_residency_ = std::move(status);
    }

    [[nodiscard]] std::shared_ptr<core::ResidentMemorySession> residency_session() const {
        if constexpr (requires { instance_.residency; }) {
            return instance_.residency;
        } else {
            return {};
        }
    }

    void worker_loop() noexcept {
        const auto residency = residency_session();
        core::ResidentMemoryBinding resident_binding(residency);
        Clock::time_point last_residency_check{};
        bool previous_unit_was_decode = false;
        // Decode and control units executed since the last prefill unit; saturates.
        std::uint32_t decode_run = 0;
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                if (!stopping_ && pending_.empty()) {
                    bool active = materializing_.has_value();
                    if constexpr (requires { instance_.program->memory_maintenance_pending(); })
                        active = active || instance_.program->memory_maintenance_pending();
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active) {
                        if (residency) {
                            queue_cv_.wait_for(lock, std::chrono::milliseconds(250),
                                               [&] { return stopping_ || !pending_.empty(); });
                        } else {
                            queue_cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                        }
                    }
                }
                if (stopping_) {
                    lock.unlock();
                    const auto error = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down"));
                    std::scoped_lock execution_lock(execution_mutex_);
                    // The orderly cleanup reads device state to persist the caches. A model that
                    // resumes on demand comes back for it when there is something to persist; one
                    // held suspended -- or one whose resume fails -- is cleaned up without touching
                    // the device, losing only what the device alone held.
                    ProgramCleanup cleanup = ProgramCleanup::Shutdown;
                    if (suspended_.load(std::memory_order_acquire)) {
                        cleanup = ProgramCleanup::Failure;
                        if (auto_resume_.load(std::memory_order_acquire) &&
                            instance_.program->shutdown_persists()) {
                            try {
                                resume_locked();
                                cleanup = ProgramCleanup::Shutdown;
                            } catch (...) {}
                        }
                    }
                    fail_all_locked(error, cleanup);
                    return;
                }
            }

            std::unique_lock execution_lock(execution_mutex_);
            if (suspended_.load(std::memory_order_acquire)) {
                // Nothing executes while suspended. The wait above returned because work was
                // queued: resume for it, or refuse it when the model is held suspended.
                serve_suspended_queue_locked();
                continue;
            }
            try {
                if (residency && Clock::now() - last_residency_check >=
                                     std::chrono::milliseconds(250)) {
                    residency->check("runtime boundary");
                    last_residency_check = Clock::now();
                }
                set_host_work_class(HostWorkClass::Control);
                HostPhaseMeasurement boundary = begin_host_phase();
                if constexpr (requires { instance_.program->progress_memory_storage(); }) {
                    if (instance_.program->progress_memory_storage()) {
                        request_admission_check();
                        publish_runtime_stats();
                    }
                }
                const bool have_pending       = expire_pending_requests();
                // A pure queue wait changes no state that would publish, so the waits /stats
                // reports are refreshed here.
                if (have_pending &&
                    Clock::now() - last_queue_publication_ >= std::chrono::seconds(1)) {
                    publish_runtime_stats();
                }
                (void)progress_context_transaction(have_pending);
                (void)settle_terminal_requests(boundary);
                const auto cancelled_at_boundary = snapshot_cancellations();
                cancel_active_requests(cancelled_at_boundary, boundary);
                apply_device_kv_lease_settlements();
                RoundMembership membership =
                    scheduler_.build_round_membership(slots_, max_concurrency_);
                const bool admission_check_pending =
                    admission_check_pending_.load(std::memory_order_acquire);
                const bool skip_admission = oom_backoff_ > 0;
                if (skip_admission) { --oom_backoff_; }
                if (!skip_admission &&
                    scheduler_.should_attempt_admission(
                        have_pending, admission_check_pending, !membership.empty(), decode_run,
                        instance_.program->has_context_transaction(), staged_prefills_share()) &&
                    consume_admission_check()) {
                    if (residency) { residency->check("request admission"); }
                    (void)try_admit_one();
                    // Every waiting request a lane can take now is admitted before the next unit
                    // while the gate stays open, so the last prompt chunks of short requests that
                    // arrive together can share one prefill pass.
                    for (std::uint32_t extra = 1;
                         extra < max_concurrency_ && !materializing_ &&
                         scheduler_.should_attempt_admission(
                             has_pending_requests(),
                             admission_check_pending_.load(std::memory_order_acquire),
                             !scheduler_.build_round_membership(slots_, max_concurrency_).empty(),
                             decode_run, instance_.program->has_context_transaction(),
                             staged_prefills_share()) &&
                         consume_admission_check();
                         ++extra) {
                        if (try_admit_one() == AdmissionProgress::None) { break; }
                    }
                    membership = scheduler_.build_round_membership(slots_, max_concurrency_);
                }

                // Cancellation is sampled once for the execution unit. A request arriving while
                // the GPU unit is in flight is observed at the next worker boundary; commit does
                // not reinterpret an already-issued unit with a later atomic read.
                const auto cancelled_at_unit_start = snapshot_cancellations();
                cancel_active_requests(cancelled_at_unit_start, boundary);
                std::uint32_t control_chunk = UINT32_MAX;
                if constexpr (requires { instance_.program->memory_control_chunk(); }) {
                    control_chunk = instance_.program->memory_control_chunk();
                }
                ControlMembership control_membership =
                    scheduler_.build_control_membership(slots_, max_concurrency_, control_chunk);
                if constexpr (requires { instance_.program->prepare_control_memory(control_membership.sequences[0], control_membership.row_stride); }) {
                    std::size_t ready = 0;
                    for (std::size_t row = 0; row < control_membership.size; ++row) {
                        try {
                            if (!instance_.program->prepare_control_memory(control_membership.sequences[row],
                                    control_membership.row_stride)) continue;
                        } catch (const kvmem::MemoryError&) {
                            fail_storage_request(control_membership.lanes[row], std::current_exception());
                            continue;
                        }
                        if (ready != row) {
                            control_membership.lanes[ready] = control_membership.lanes[row];
                            control_membership.sequences[ready] = control_membership.sequences[row];
                            std::copy_n(control_membership.tokens.begin() + row * control_membership.row_stride,
                                control_membership.row_stride,
                                control_membership.tokens.begin() + ready * control_membership.row_stride);
                        }
                        ++ready;
                    }
                    control_membership.size = ready;
                    control_membership.tokens.resize(ready * control_membership.row_stride);
                }
                if (!control_membership.empty()) {
                    set_host_work_class(HostWorkClass::Control);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    run_control_batch(control_membership);
                    decode_run += decode_run != std::numeric_limits<std::uint32_t>::max();
                    recovery_streak_.record_success();
                    continue;
                }
                membership = scheduler_.build_round_membership(slots_, max_concurrency_);
                admit_structured_lanes(membership, boundary);

                if constexpr (requires { instance_.program->prepare_decode_memory(membership.sequences[0]); }) {
                    std::size_t ready = 0;
                    for (std::size_t row = 0; row < membership.size; ++row) {
                        try {
                            if (!instance_.program->prepare_decode_memory(membership.sequences[row])) continue;
                        } catch (const kvmem::MemoryError&) {
                            fail_storage_request(membership.lanes[row], std::current_exception());
                            continue;
                        }
                        if (ready != row) {
                            membership.lanes[ready] = membership.lanes[row];
                            membership.sequences[ready] = membership.sequences[row];
                            membership.budgets[ready] = membership.budgets[row];
                        }
                        ++ready;
                    }
                    membership.size = ready;
                }

                const std::uint64_t prefill_mask = scheduler_.prefill_lane_mask();
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if ((prefill_mask & (1ULL << lane)) != 0 &&
                        (slots_[lane] == nullptr || !slots_[lane]->is_prefilling())) {
                        throw std::logic_error("prefill owner has no active Engine request");
                    }
                }
                const std::optional<std::uint32_t> next_lane = runnable_prefill_lane();
                std::uint32_t next_unit = next_lane ? remaining_prompt(*next_lane) : 0U;
                if (next_lane) {
                    if (const std::uint32_t cap = paced_prefill_cap(*next_lane)) {
                        next_unit = std::min(next_unit, cap);
                    }
                }
                const ExecutionAction action = scheduler_.choose_execution(
                    !membership.empty(), next_lane.has_value(), decode_run, next_unit);
                if (action == ExecutionAction::Prefill) {
                    set_host_work_class(HostWorkClass::Prefill);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    run_prefill_step(cancelled_at_unit_start);
                    decode_run = 0;
                    recovery_streak_.record_success();
                    continue;
                }
                if (action == ExecutionAction::Decode) {
                    set_host_work_class(HostWorkClass::Decode, membership.lane_span());
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    run_decode_round(membership, cancelled_at_unit_start);
                    decode_run += decode_run != std::numeric_limits<std::uint32_t>::max();
                    recovery_streak_.record_success();
                    continue;
                }
                set_host_work_class(HostWorkClass::Control);
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                // Do NOT end the recovery streak here: idle iterations and
                // admission-only iterations (where admit_planned_request caught
                // an OOM internally) did not complete a real work unit.  Only
                // successful control/prefill/decode above clears the streak.
                //
                // With no unit to run, a context transfer in flight is what the next boundary
                // waits for. Waiting on it directly resumes admission when the copy lands; the
                // timed wait below lasts a whole timer tick (about 15.6 ms on Windows).
                if (instance_.program->wait_context_transfer()) { continue; }
            } catch (const std::bad_alloc& oom) {
                {
                    char buf[256];
                    buf[0] = '\0';
                    int n = std::snprintf(buf, sizeof(buf), "worker out of memory: %s - recovering",
                                          oom.what());
                    if (n < 0) { n = 0; buf[0] = '\0'; }
                    if (materializing_ && (size_t)n < sizeof(buf)) {
                        n += std::snprintf(buf + n, sizeof(buf) - n, " mat=%llu",
                                           (unsigned long long)materializing_->request->id);
                    }
                    for (std::uint32_t lane = 0; lane < max_concurrency_ && (size_t)n < sizeof(buf);
                         ++lane) {
                        if (slots_[lane]) {
                            n += std::snprintf(buf + n, sizeof(buf) - n, " lane%u=%llu", lane,
                                               (unsigned long long)slots_[lane]->id);
                        }
                    }
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Warning, "%s", buf);
                }
                if (!recovery_streak_.record_failure(Clock::now())) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "worker out of memory: %u consecutive recoveries - failing "
                                       "all pending",
                                       recovery_streak_.count() - 1);
                    const std::exception_ptr fatal_error = oom_fallback_error_;
                    fail_all_locked(fatal_error);
                    return;
                }
                std::exception_ptr oom_error;
                try { oom_error = std::current_exception(); } catch (...) {}
                if (!oom_error) { oom_error = oom_fallback_error_; }
                HostPhaseMeasurement cleanup = begin_host_phase();
                if (!recover_from_oom_locked(oom_error)) {
                    fail_all_locked(oom_error);
                    finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                    return;
                }
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                oom_backoff_ = kOomBackoffIterations;
                // Scheduler state was cleared by recover_from_oom_locked; treat the next
                // iteration as a fresh scheduling boundary (no decode continuity).
                decode_run = 0;
                continue;
            } catch (const runtime::NumericalFault& fault) {
                // A prompt ended in non-finite logits. Nothing vouches for what its pass wrote
                // (KV pages, recurrent state, snapshots the prefix cache took on the way), so the
                // recovery of an allocation failure runs: active requests end with the error, the
                // Program drops its state and caches, queued requests stay.
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "worker numerical failure: %s - recovering", fault.what());
                const std::exception_ptr numerical_error = std::make_exception_ptr(RequestError(
                    RequestErrorKind::NumericalFailure,
                    "the model produced non-finite logits; the engine reset its state"));
                if (!recovery_streak_.record_failure(Clock::now())) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "worker: %u consecutive recoveries - failing all pending",
                                       recovery_streak_.count() - 1);
                    fail_all_locked(numerical_error);
                    return;
                }
                HostPhaseMeasurement cleanup = begin_host_phase();
                if (!recover_from_oom_locked(numerical_error)) {
                    fail_all_locked(numerical_error);
                    finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                    return;
                }
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                oom_backoff_ = kOomBackoffIterations;
                decode_run   = 0;
                continue;
            } catch (const std::logic_error& invariant) {
                if (!recover_invariant_failures_) {
                    crash_locked(std::current_exception());
                    return;
                }
                publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                   "worker invariant failure: %s - recovering", invariant.what());
                if (!recovery_streak_.record_failure(Clock::now())) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "worker: %u consecutive recoveries - failing all pending",
                                       recovery_streak_.count() - 1);
                    fail_all_locked(std::current_exception());
                    return;
                }
                HostPhaseMeasurement cleanup = begin_host_phase();
                if (!recover_from_oom_locked(std::current_exception())) {
                    fail_all_locked(std::current_exception());
                    finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                    return;
                }
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                oom_backoff_ = kOomBackoffIterations;
                decode_run   = 0;
                continue;
            } catch (...) {
                crash_locked(std::current_exception());
                return;
            }
            execution_lock.unlock();
            std::unique_lock wait_lock(queue_mutex_);
            queue_cv_.wait_for(wait_lock, std::chrono::milliseconds(1));
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    const std::uint32_t max_context_;
    const bool structured_output_;
    const std::uint32_t max_concurrency_;
    const bool kvmem_enabled_;
    const bool thorough_admission_search_;
    const bool branch_anchors_;
    const bool endpoint_anchors_;
    const bool recover_invariant_failures_;
    const bool kv_lease_growth_;
    // Requests whose growing Device KV lease the pool cannot extend are parked (park_for_device_kv)
    // instead of ending early.
    const bool parking_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const bool context_cache_enabled_;
    const std::uint32_t prefill_chunk_;
    // Declared before resources_, which takes the cost model this copies.
    PrefillPacing pacing_;
    ResourceManagement resources_;
    std::unique_ptr<NgramArchive> ngram_archive_;

    mutable std::mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    std::atomic<std::uint32_t> consecutive_context_cache_exhaustions_{0};
    Scheduling scheduler_;
    std::atomic<bool> admission_check_pending_{false};
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    // Worker-thread only: when a snapshot last carried a non-empty queue.
    Clock::time_point last_queue_publication_{};
    RuntimeStats published_stats_;
    // Guarded by stats_mutex_, republished with the runtime stats.
    std::vector<SlotState> published_slots_;
    // Session persistence, guarded by execution_mutex_: the file each cell is bound to, the
    // auto-save sink, and the per-cell digest cache.
    struct SlotDigestCacheEntry {
        std::uint64_t id       = 0;
        std::uint64_t revision = 0;
        std::uint32_t depth    = 0;
        std::string digest;
        std::vector<SlotCheckpoint> checkpoints;
    };
    std::vector<std::string> slot_session_paths_;
    std::vector<SlotDigestCacheEntry> slot_digest_cache_;
    std::string eviction_model_binding_;
    std::function<void(std::string, typename ModelContract::SessionSnapshot&&)> eviction_sink_;
    bool stopping_ = false;
    bool failed_   = false;
    static constexpr std::uint32_t kOomBackoffIterations = 4;
    static constexpr std::uint32_t kOomMaxRecoveries = 8;  // before failing all pending
    // Failures further apart than this do not form a streak; see RecoveryStreak.
    static constexpr std::chrono::seconds kRecoveryHealthyWindow{30};
    std::uint32_t oom_backoff_                    = 0;  // iterations to skip admission after OOM
    // Worker failures without a successful work unit between them.
    RecoveryStreak recovery_streak_{kOomMaxRecoveries, kRecoveryHealthyWindow};
    const std::exception_ptr oom_fallback_error_ = std::make_exception_ptr(
        RequestError(RequestErrorKind::Overloaded, "engine out of memory during execution"));
    DiagnosticObserver diagnostics_;
    // Model residency. The snapshots exist only when suspend is enabled and are touched under the
    // execution mutex; the flags are also read by submit and is_available without it.
    const ModelSuspendOptions suspend_options_;
    std::optional<DeviceSnapshot> state_snapshot_;
    std::optional<DeviceSnapshot> weight_snapshot_;
    std::atomic<bool> suspended_{false};
    std::atomic<bool> auto_resume_{true};
    std::uint64_t suspend_count_ = 0;
    std::uint64_t resume_count_  = 0;
    std::optional<ResidencyTransition> last_suspend_;
    std::optional<ResidencyTransition> last_resume_;
    std::string last_residency_error_;
    // Guarded by stats_mutex_.
    ResidencyStatus published_residency_;
    std::thread worker_;
};

} // namespace ninfer::runtime
