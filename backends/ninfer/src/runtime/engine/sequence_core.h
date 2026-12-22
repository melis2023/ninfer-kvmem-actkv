#pragma once

#include "core/device.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/request.h"
#include "ninfer/types_fwd.h"
#include "runtime/contract/request.h"
#include "runtime/engine/session_slot_record.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <span>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::runtime {


// A model with a sequence per slot and explicit checkpoints. The two instantiations share
// admission, caching, verification and publication. Only the executor mutates sequence state.
template <class Instance>
class SequenceCore {
public:
    using Clock = std::chrono::steady_clock;
    struct Request;

    class Submission {
    public:
        Submission() noexcept = default;
        ~Submission();
        Submission(Submission&& other) noexcept;
        Submission& operator=(Submission&& other) noexcept;
        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation);

        [[nodiscard]] std::optional<std::uint32_t> effective_thinking_budget() const noexcept {
            return effective_thinking_budget_;
        }

    private:
        friend class SequenceCore;
        Submission(SequenceCore& owner, std::shared_ptr<Request> request,
                   std::optional<std::uint32_t> budget) noexcept;
        SequenceCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;
        std::optional<std::uint32_t> effective_thinking_budget_;
    };

    SequenceCore(Instance& instance, DeviceContext& device, const EngineOptions& options);
    ~SequenceCore();
    SequenceCore(const SequenceCore&)            = delete;
    SequenceCore& operator=(const SequenceCore&) = delete;

    void stop() noexcept;

    // Session slots (session_slots.h): slot i is sequence i. Each runs between the worker's steps.
    [[nodiscard]] SessionSlotRecord save_slot(std::uint32_t slot,
                                              const std::string& expected_digest);
    [[nodiscard]] std::pair<std::uint32_t, std::string>
    restore_slot(std::uint32_t slot, std::span<const std::uint8_t> record);
    std::uint32_t erase_slot(std::uint32_t slot, const std::string& expected_digest);
    void clear_context_cache();
    [[nodiscard]] std::vector<SlotState> slot_states() const;

    Submission submit(models::qwen3_5::PreparedPrompt prompt, PromptSummary prompt_summary,
                      double prepare_seconds, ResolvedRequestOptions options,
                      OutputConsumerMode consumer_mode, GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {});

    // One request of submit_group: the arguments of submit.
    struct GroupMember {
        models::qwen3_5::PreparedPrompt prompt;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        ResolvedRequestOptions options;
        OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
        GenerationObservationOptions observation;
        Clock::time_point pending_deadline;
    };

    // Queues the members together, in order, under one queue lock, so the worker admits them at
    // one boundary: the first to reach a prefix they share stores its state there and the others
    // resume from it. Capacity is reserved for the whole group, and an error for one member
    // queues none.
    std::vector<Submission> submit_group(std::vector<GroupMember> group);

    // Natural-log probabilities of tokens [first_target, n) given their prefixes.
    [[nodiscard]] std::vector<float> score(models::qwen3_5::PreparedPrompt prompt,
                                           std::uint32_t first_target);

    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const;
    [[nodiscard]] bool has_failed() const;

    void reset_memory_peaks() noexcept {}

private:
    struct Impl;
    // A member's request, validated and ready to queue, and its effective thinking budget.
    std::shared_ptr<Request> make_request(GroupMember& member,
                                          std::optional<std::uint32_t>& budget);
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::runtime
