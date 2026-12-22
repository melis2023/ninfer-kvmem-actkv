#pragma once

// The Engine core of a Qwen3.8-Flash-Next (Qwen4ExpForCausalLM) artifact. The model family has its
// own load and execution (models/qwen4_exp) and shares the Qwen3.5 frontend: prompts are prepared,
// and output is decoded, stopped and split into reasoning and content exactly as for Qwen3.5.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass whose experts read their weights
// once, and each feeds its sampled token (with any thinking-budget control suffix the frontend asks
// for) back in. With the context cache on, a sequence keeps its state when its request ends, and
// a snapshot of it where the prompt's last user turn closes: a later prompt that starts with what
// the sequence holds, or with the prompt up to that point, resumes there instead of prefilling it
// again.

#include "core/device.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen4_exp/executor.h"
#include "models/qwen4_exp/model.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/request.h"
#include "ninfer/types_fwd.h"
#include "runtime/contract/request.h"
#include "runtime/engine/session_slot_record.h"

#include <chrono>
#include <cstdint>
#include <span>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::runtime {

struct Qwen4ExpInstance {
    std::unique_ptr<models::qwen4_exp::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<models::qwen4_exp::Executor> executor;
    std::vector<float> default_lora;
    std::array<std::uint64_t, 2> default_lora_key{};
    std::uint32_t capacity = 0;
    // Each sequence's snapshot buffers (Executor::size_snapshot), sized at startup before the
    // automatic expert cache took the rest; the core's slots take them.
    std::vector<models::qwen4_exp::SequenceSnapshot> snapshots;
    // With the context cache, a second one per sequence: its state where a stop string's match
    // began, which a turn the stop string ends goes back to.
    std::vector<models::qwen4_exp::SequenceSnapshot> holds;
    // Free memory of the primary device once the weights were placed, and after startup.
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    // SHA-256 (hex) of the n-gram table the PLE layers read; empty without it. The table's values
    // enter every layer's state, so a context store belongs to one table.
    std::string ngram_table_digest;
};

struct ConstructedQwen4Exp {
    std::unique_ptr<Qwen4ExpInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_qwen4_exp_artifact(const std::filesystem::path& path);
// Resolves options.vision_residency where it is Auto.
[[nodiscard]] ConstructedQwen4Exp construct_qwen4_exp(EngineOptions& options,
                                                      DeviceContext& device);

class Qwen4ExpCore {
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
        friend class Qwen4ExpCore;
        Submission(Qwen4ExpCore& owner, std::shared_ptr<Request> request,
                   std::optional<std::uint32_t> budget) noexcept;
        Qwen4ExpCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;
        std::optional<std::uint32_t> effective_thinking_budget_;
    };

    Qwen4ExpCore(Qwen4ExpInstance& instance, DeviceContext& device, const EngineOptions& options);
    ~Qwen4ExpCore();
    Qwen4ExpCore(const Qwen4ExpCore&)            = delete;
    Qwen4ExpCore& operator=(const Qwen4ExpCore&) = delete;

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
