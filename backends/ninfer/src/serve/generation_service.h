#pragma once

// Product-side adapter from one protocol-neutral generation request to the public Engine. Wire
// adapters normalize before this layer and render IDs, usage, and response events after it.

#include "ninfer/engine.h"
#include "product/media_acquire/acquire.h"
#include "serve/branch_memo.h"
#include "serve/prefix_trace.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

struct RequestLifetime;
class RequestCapacity;

struct GenerationMetrics {
    double prepare_seconds = 0.0;
    double ttft_seconds    = 0.0;
    double vision_seconds  = 0.0;
    double prefill_seconds = 0.0;
    std::uint32_t overlay_windows           = 0;
    std::uint32_t overlay_exclusive_windows = 0;
    double overlay_window_seconds     = 0.0;
    double overlay_evict_seconds      = 0.0;
    double overlay_restore_seconds    = 0.0;
    std::size_t overlay_evicted_bytes = 0;
    std::size_t overlay_staged_bytes  = 0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
    ninfer::GenerationEngineTiming engine_timing;

    SpeculativeBackend speculative_backend    = SpeculativeBackend::None;
    std::uint32_t speculative_draft_window    = 0;
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    std::vector<std::uint64_t> speculative_accepted_per_position;
    bool speculative_adaptive                    = false;
    std::uint64_t speculative_window_transitions = 0;
    std::vector<std::uint64_t> speculative_rounds_per_window;
    std::uint64_t ngram_rounds                  = 0;
    std::uint64_t ngram_drafted_tokens          = 0;
    std::uint64_t ngram_accepted_tokens         = 0;
    std::uint64_t ngram_archive_rounds          = 0;
    std::uint64_t ngram_archive_drafted_tokens  = 0;
    std::uint64_t ngram_archive_accepted_tokens = 0;
    NgramArchiveStats ngram_archive;
    std::uint32_t prefix_cache_hit_tokens     = 0;
    ninfer::PrefixReusePath prefix_reuse_path = ninfer::PrefixReusePath::Root;
    ninfer::MaterializationDiagnostics materialization;
};

struct GenerationOutcome {
    std::vector<ninfer::TokenId> tokens; // the generated token ids
    // The catalog cell and session digest the finished session was retained under; -1 and empty
    // when it was not retained.
    std::int32_t id_slot = -1;
    std::string session_digest;
    std::string text;
    std::string reasoning;
    // The content tokens' logprob records, when the request asked for them.
    std::vector<ninfer::TokenLogprob> content_logprobs;
    // The prompt tokens' records, when the request scored its prompt (prompt_logprobs).
    std::vector<ninfer::TokenLogprob> prompt_logprobs;
    // A branched read's records (GenerationService::submit_branches), one per read.
    std::vector<ninfer::BranchResult> branches;
    std::vector<ninfer::GeneratedToolCall> tool_calls;
    ninfer::ToolCallParseDiagnostics tool_call_parse;
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    ninfer::ThinkingBudgetStats thinking;
    ninfer::BadWordsStats bad_words;
    std::uint32_t kv_parks = 0;
    ninfer::FinishReason finish_reason = ninfer::FinishReason::OutputLimit;
    std::optional<std::string> matched_stop_string;
    GenerationMetrics metrics;
};

struct StreamSink {
    std::function<void(const ninfer::GenerationStart& start)> on_start;
    std::function<void(const ninfer::PromptProgress& progress)> on_progress;
    std::function<void(const ninfer::GenerationTimingObservation& timing)> on_timing;
    // A content delta with the logprob records of its tokens (empty unless the request asked for
    // them), so a route can publish both in one event.
    std::function<void(const std::string& delta_text,
                       std::span<const ninfer::TokenLogprob> logprobs)>
        on_content;
    std::function<void(const std::string& delta_text)> on_reasoning;
    std::function<bool()> is_cancelled;
};

enum class GenerationConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

// Translate Engine request failures into the shared protocol-neutral HTTP error contract.
ApiError request_error_to_api_error(const ninfer::RequestError& exception);

// The reads of GenerationService::submit_branches and what the branch memo held for them: each
// read's record when the memo held it, and in order, the reads the Engine runs, each with its key
// when the memo keeps its record.
struct HeldBranches {
    std::vector<std::optional<ninfer::BranchResult>> records;
    std::vector<std::optional<BranchKey>> run;
};

// Preparation ends by synchronously submitting the owning prompt to the Engine FIFO. The returned
// request keeps its ingress/response lifetime reservation until the HTTP response is released and
// is consumed exactly once by run().
struct PreparedRequest {
    ninfer::GenerationHandle generation;
    ninfer::ResolvedSamplingParameters sampling;
    double prepare_seconds     = 0.0;
    double acquisition_seconds = 0.0;
    PromptPreparationStats preparation;
    int prompt_tokens    = 0;
    // The output budget submitted to the Engine, after any concurrent-lane derivation.
    int requested_output_tokens = 0;
    bool enable_thinking = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<std::uint32_t> effective_thinking_budget;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    // The client's own effort choice, or unset when the server default resolved reasoning_effort
    // instead. Logging reports this, not reasoning_effort, so a defaulted request logs null.
    std::optional<RequestedReasoningEffort> requested_reasoning_effort;
    std::optional<bool> preserve_thinking;
    // The client's own choice, or unset when the server default resolved preserve_thinking
    // instead. Logging reports this, not preserve_thinking, so a defaulted request logs null.
    std::optional<bool> requested_preserve_thinking;
    // False trims the finished response to a single tool call. See GenerationRequest.
    bool parallel_tool_calls = true;
    std::shared_ptr<RequestLifetime> lifetime;
    // Keeps the serving model loaded while the request lives: the router's lease on it.
    std::shared_ptr<void> model_hold;
    // Keeps the reply in the server's answer-now registry while the request lives.
    std::shared_ptr<void> answer_now_enrollment;
    // Set by submit_branches. Without `generation`, the memo held every read.
    std::optional<HeldBranches> held_branches;
    // Only ordinary generations with NINFER_PREFIX_DEBUG=1 retain prompt IDs.
    std::vector<TokenId> trace_prompt;
};

// A request prepared up to its Engine submission: its prompt is rendered and tokenized and it
// holds ingress capacity, but the Engine has not seen it.
struct StagedRequest {
    PreparedRequest prepared;
    ninfer::GenerationSubmission submission;
};

// One read of GenerationService::submit_branches or stage_read: a request, the tokens that continue
// its prompt (empty for the prompt itself), and the token ids its first token's record reads out.
struct BranchRead {
    const GenerationRequest* request = nullptr;
    std::vector<ninfer::TokenId> continuation;
    std::vector<ninfer::TokenId> readout;
    // False runs the read even when the branch memo holds its record, and keeps the record it
    // reads out of the memo: a near tie read again alone.
    bool memo = true;
};

// A branch carries token IDs only. Check the actual reads, since even a vision request can
// include a separate pass of text-only calibration probes.
[[nodiscard]] inline bool text_only_reads(std::span<const BranchRead> reads) noexcept {
    for (const auto& read : reads) {
        if (read.request->media_item_count() != 0) { return false; }
    }
    return true;
}

// The Engine configuration a serve invocation selects. Separate from the service so the mapping
// from parsed options to what the Engine is actually started with can be checked without a model.
[[nodiscard]] ninfer::EngineOptions make_engine_options(const ServeOptions& options);

// The acquisition policy of one request media source within the request's remaining media bytes.
// A URL is fetched only when `url_max_bytes` (--media-urls) is not 0, and up to that many bytes;
// otherwise it is refused with 400 `media_urls_disabled`. The server reads no local files.
[[nodiscard]] ninfer::product::media_acquire::Policy
media_acquire_policy(const ninfer::product::media_acquire::Source& source,
                     std::size_t remaining_bytes, std::size_t url_max_bytes);

class GenerationService {
public:
    explicit GenerationService(
        ServeOptions options, StartupObserver startup_observer = {},
        DiagnosticObserver diagnostic_observer                                   = {},
        std::function<void(const ninfer::SlotAutoSaveEvent&)> auto_save_listener = {});

    [[nodiscard]] const ServeOptions& options() const noexcept { return options_; }

    // Engine owns the once-normalized startup configuration. Serving diagnostics must use this
    // value instead of reinterpreting optional defaults from ServeOptions.
    [[nodiscard]] const ninfer::EngineOptions& engine_options() const { return engine_->options(); }

    [[nodiscard]] ninfer::LoadSummary load_summary() const { return engine_->load_summary(); }

    [[nodiscard]] ninfer::ModelMetadata model_metadata() const {
        return engine_->model_metadata();
    }

    [[nodiscard]] ninfer::MemorySummary memory_summary() const { return engine_->memory_summary(); }

    [[nodiscard]] ninfer::RuntimeStats runtime_stats() const { return engine_->runtime_stats(); }

    [[nodiscard]] bool is_available() const { return engine_->is_available(); }

    [[nodiscard]] bool has_failed() const { return engine_->has_failed(); }

    // The artifact tokenizer, for /tokenize and /detokenize.
    [[nodiscard]] std::vector<ninfer::TokenId> tokenize(std::string_view text,
                                                        bool parse_special = true) const {
        return engine_->tokenize_text(text, parse_special);
    }

    [[nodiscard]] std::string token_bytes(ninfer::TokenId token) const {
        return engine_->token_bytes(token);
    }

    // The prompt a chat request renders to, as text (/apply-template); generation does not run.
    [[nodiscard]] std::string render_prompt(const GenerationRequest& request,
                                            std::function<bool()> is_cancelled) const;

    // Model residency (--model-suspend).
    ninfer::ResidencyStatus suspend(std::optional<bool> auto_resume) {
        return engine_->suspend(auto_resume);
    }
    ninfer::ResidencyStatus resume() { return engine_->resume(); }
    [[nodiscard]] ninfer::ResidencyStatus residency() const { return engine_->residency(); }

    // Session persistence over the private context-cache catalog; see ninfer::Engine.
    [[nodiscard]] std::vector<ninfer::SlotState> slot_states() const {
        return engine_->slot_states();
    }
    [[nodiscard]] ninfer::SlotSaveResult slot_save(std::uint32_t slot, const std::string& path,
                                                   const std::string& expected_digest) {
        return engine_->save_slot(slot, path, expected_digest);
    }
    [[nodiscard]] ninfer::SlotRestoreResult slot_restore(std::uint32_t slot,
                                                         const std::string& path) {
        return engine_->restore_slot(slot, path);
    }
    std::uint32_t slot_erase(std::uint32_t slot, const std::string& expected_digest) {
        return engine_->erase_slot(slot, expected_digest);
    }

    // Forgets every earlier prompt: the Engine's context cache and the answers of repeated reads.
    void clear_cache() {
        engine_->clear_context_cache();
        branch_memo_->clear();
    }

    // Requests currently holding ingress capacity (max_concurrency + max_pending_requests).
    [[nodiscard]] std::size_t admitted_requests() const;
    // The most requests that have held ingress capacity at once since startup.
    [[nodiscard]] std::size_t peak_admitted_requests() const;

    [[nodiscard]] ninfer::MediaCacheSummary media_cache_summary() const {
        return engine_->media_cache_summary();
    }

    [[nodiscard]] ninfer::ModelSamplingDefaults sampling_defaults() const {
        return engine_->sampling_defaults();
    }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest& req,
                                          GenerationConsumerMode consumer_mode,
                                          ninfer::GenerationObservationOptions observation = {},
                                          std::function<bool()> is_cancelled               = {},
                                          ContextCacheHints context_cache = {}) const;
    // prepare() up to the Engine submission, which submit_group() makes.
    [[nodiscard]] StagedRequest stage(const GenerationRequest& req,
                                      GenerationConsumerMode consumer_mode,
                                      ninfer::GenerationObservationOptions observation = {},
                                      std::function<bool()> is_cancelled               = {},
                                      ContextCacheHints context_cache                  = {}) const;
    // Submits staged requests at once, in order: they enter the Engine's queue together, so a
    // Qwen3.5-core Engine runs the last prompt chunks of short ones in one shared prefill pass.
    [[nodiscard]] std::vector<PreparedRequest> submit_group(std::vector<StagedRequest> staged) const;
    // stage() of a read's request, its prompt continued by the read's tokens and its readout
    // replaced by the read's. It drafts only when its request does, its prompt is not continued
    // and the Engine publishes a read's endpoint only for a drafting request
    // (read_endpoints_need_drafting): the reads that continue its prompt resume from it.
    [[nodiscard]] StagedRequest stage_read(const BranchRead& read,
                                           ninfer::GenerationObservationOptions observation,
                                           std::function<bool()> is_cancelled,
                                           const ContextCacheHints& context_cache) const;
    // Reads the first token of several one-token reads that share a prefix as one Engine request
    // (ninfer::Engine::submit_branches): the prefix runs once and each read's own tokens run as a
    // block over it. The first read is staged as stage_read() does and holds the request's ingress
    // capacity; the others are prepared in turn, a request's prompt once for all of its reads.
    // run() returns one record per read in `branches`. A read whose request caches its prompt
    // (cache_prompt) answers from the branch memo when it holds the read's record (unless the read
    // turns the memo off), and the Engine runs the rest; without any, the request reaches no
    // Engine. False from runs_branches() when the Engine cannot.
    [[nodiscard]] PreparedRequest submit_branches(std::span<const BranchRead> reads,
                                                  ninfer::GenerationObservationOptions observation,
                                                  std::function<bool()> is_cancelled,
                                                  const ContextCacheHints& context_cache) const;

    [[nodiscard]] bool runs_branches() const { return engine_->runs_branches(); }
    // ninfer::Engine::scores_prompts: whether a request may set prompt_logprobs.
    [[nodiscard]] bool scores_prompts() const { return engine_->scores_prompts(); }
    // ninfer::Engine::read_endpoints_need_drafting.
    [[nodiscard]] bool read_endpoints_need_drafting() const {
        return engine_->read_endpoints_need_drafting();
    }

    // Snapshot each decision source once, before fanout, under the normal acquisition controls.
    void acquire_read_media(std::span<ContentPart*> media, std::size_t maximum_bytes,
                            std::function<bool()> is_cancelled) const;
    [[nodiscard]] int count_prompt_tokens(const GenerationRequest& req,
                                          std::function<bool()> is_cancelled = {}) const;

    // Consumes prepared.generation. A PreparedRequest is single-use.
    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink,
                          std::function<bool()> is_cancelled = {});

    void warmup();

    // Begins the Engine's orderly stop: running and queued generations fail as Unavailable.
    void stop() noexcept { engine_->stop(); }

private:
    // Throws std::invalid_argument for an option the loaded family does not implement.
    void refuse_family_options() const;

    enum class CacheParticipation : std::uint8_t {
        Disabled,
        ReadWrite,
    };

    enum class DeadlinePolicy : std::uint8_t {
        ClientPendingTimeout,
        UnboundedStartup,
    };

    [[nodiscard]] StagedRequest
    stage_impl(const GenerationRequest& req, GenerationConsumerMode consumer_mode,
                 ninfer::GenerationObservationOptions observation,
                 std::function<bool()> is_cancelled, ContextCacheHints context_cache,
                 CacheParticipation cache_participation, DeadlinePolicy deadline_policy) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_request_lifetime(DeadlinePolicy deadline_policy) const;
    [[nodiscard]] std::shared_ptr<RequestLifetime>
    acquire_lifetime(const std::shared_ptr<RequestCapacity>& capacity,
                     DeadlinePolicy deadline_policy, const char* full_message) const;

    ServeOptions options_;
    std::unique_ptr<ninfer::Engine> engine_;
    std::shared_ptr<RequestCapacity> request_capacity_;
    // Token counting runs the whole preparation path on handler threads, so it has its own bound:
    // a flood of counts is rejected before it can occupy the threads generation prepares on.
    std::shared_ptr<RequestCapacity> count_capacity_;
    std::shared_ptr<BranchMemo> branch_memo_;
    std::unique_ptr<PrefixTrace> prefix_trace_;
};

} // namespace ninfer::serve
