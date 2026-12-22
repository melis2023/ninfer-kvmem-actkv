#pragma once
// The Engine core of a Tencent Hy4-Flash (HYV4FlashForCausalLM) artifact. The model family has
// its own load and execution (models/hy4_flash) and serves prompts through the shared frontend in
// its Hy4 dialect.
//
// Up to max_concurrency requests run at once, each on its own executor sequence, admitted in FIFO
// order. A prompt is prefilled in chunks, one request at a time; between its chunks every decoding
// request advances one token, all of them in one batched pass. With the context cache on, a
// sequence keeps its state when its request ends, and a snapshot of its sliding-window rings and
// sparse indexer tails where the prompt's last user turn closes. Shared prefixes and evicted
// sequences go to pinned host images within --host-cache-mib.
//
// With --lookup-ngram, a request whose last tokens appeared earlier in its sequence verifies what
// followed them then (up to --draft-tokens) after its next token in one pass.
#include "core/device.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/request.h"
#include "ninfer/types_fwd.h"
#include "runtime/contract/request.h"
#include "runtime/engine/session_slot_record.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::runtime {

struct Hy4FlashInstance {
    std::unique_ptr<models::hy4_flash::Model> model;
    models::qwen3_5::Frontend frontend;
    std::unique_ptr<models::hy4_flash::Executor> executor;
    std::uint32_t capacity = 0;
    std::size_t free_after_weights = 0;
    std::size_t free_after_startup = 0;
    std::filesystem::path record_profile;
};

struct ConstructedHy4Flash {
    std::unique_ptr<Hy4FlashInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

[[nodiscard]] bool is_hy4_flash_artifact(const std::filesystem::path& path);
[[nodiscard]] ConstructedHy4Flash construct_hy4_flash(const EngineOptions& options,
                                                      DeviceContext& device);

class Hy4FlashCore {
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
        friend class Hy4FlashCore;
        Submission(Hy4FlashCore& owner, std::shared_ptr<Request> request,
                   std::optional<std::uint32_t> budget) noexcept;
        Hy4FlashCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;
        std::optional<std::uint32_t> effective_thinking_budget_;
    };

    Hy4FlashCore(Hy4FlashInstance& instance, DeviceContext& device, const EngineOptions& options);
    ~Hy4FlashCore();
    Hy4FlashCore(const Hy4FlashCore&)            = delete;
    Hy4FlashCore& operator=(const Hy4FlashCore&) = delete;

    void stop() noexcept;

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

    struct GroupMember {
        models::qwen3_5::PreparedPrompt prompt;
        PromptSummary prompt_summary;
        double prepare_seconds = 0.0;
        ResolvedRequestOptions options;
        OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
        GenerationObservationOptions observation;
        Clock::time_point pending_deadline;
    };

    std::vector<Submission> submit_group(std::vector<GroupMember> group);

    [[nodiscard]] std::vector<float> score(models::qwen3_5::PreparedPrompt prompt,
                                           std::uint32_t first_target);

    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] bool is_available() const;
    [[nodiscard]] bool has_failed() const;

    void reset_memory_peaks() noexcept {}

private:
    struct Impl;
    std::shared_ptr<Request> make_request(GroupMember& member,
                                          std::optional<std::uint32_t>& budget);
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::runtime
