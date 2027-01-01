#pragma once

#include "product/media_acquire/source.h"

#include "ninfer/base.h"
#include "ninfer/request.h"

// Internal, wire-format-independent representation of a generation request.
//
// OpenAI and Anthropic schemas map into this wire-independent value.
// translate.cpp then produces the public PromptInput and RequestOptions consumed
// by Engine; media sources remain unresolved until the product service acquires
// owning bytes.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// A structured API error mapped onto an error object + HTTP status. Wire-format
// independent: each protocol layer renders it into its own error body shape.
struct ApiError {
    int status       = 400;
    std::string type = "invalid_request_error";
    std::string message;
    std::string param; // optional
    std::string code;  // optional
    // Retry-After: seconds until a retry may succeed; 0 sends no header.
    std::uint32_t retry_after_seconds = 0;
};

class ApiException : public std::runtime_error {
public:
    explicit ApiException(ApiError error)
        : std::runtime_error(error.message), error_(std::move(error)) {}

    [[nodiscard]] const ApiError& error() const noexcept { return error_; }

private:
    ApiError error_;
};

// Server-side context needed while parsing/validating a request.
struct RequestLimits {
    // --default-max-tokens: the fixed budget of a request that omits its limit. Unset, such a
    // request receives the Engine's concurrent lane budget once its prompt is prepared.
    std::optional<int> default_max_tokens;
    int max_context = 8192; // --max-context, the upper bound of any derived budget
    // Continue a trailing Chat Completions assistant message in place (--assistant-prefill).
    bool assistant_prefill = false;
    // Responses input: assistant message content or reasoning after function_call Items joins
    // the run's assistant turn instead of failing (--lenient-assistant-history).
    bool lenient_assistant_history = false;
    // An image detail other than auto, low or high is read as auto instead of failing
    // (--lenient-image-detail).
    bool lenient_image_detail = false;
};

enum class ContentKind {
    Text,
    Image,
    Video,
};

struct CacheBoundary {
    enum class Ttl : std::uint8_t {
        Default,
        FiveMinutes,
        OneHour,
    };

    ninfer::PromptCacheMarkerKind kind       = ninfer::PromptCacheMarkerKind::SharedStablePrefix;
    ninfer::SharedCandidateEvidence evidence = ninfer::SharedCandidateEvidence::ExplicitBoundary;
    Ttl ttl                                  = Ttl::Default;

    [[nodiscard]] friend constexpr bool operator==(CacheBoundary, CacheBoundary) noexcept = default;
};

struct ContentPart {
    ContentKind kind = ContentKind::Text;
    std::string text;     // populated for Text
    std::string type_raw; // original wire "type" string for diagnostics
    ninfer::product::media_acquire::Source source;
    ninfer::ImageResizePolicy image_resize_policy = ninfer::ImageResizePolicy::Downsize;
    ninfer::ImageDetail image_detail              = ninfer::ImageDetail::Auto;
    // A detail value outside auto, low and high, read as auto until settle_image_details accepts
    // or refuses it.
    std::string unknown_image_detail;
    std::optional<CacheBoundary> cache_boundary_after;
    // ninfer::MessagePart::continues_previous: the server divided one text into parts.
    bool continues_previous = false;
};

// OpenAI's image detail values; empty for any other (see settle_image_details).
[[nodiscard]] inline std::optional<ninfer::ImageDetail> parse_image_detail(std::string_view value) {
    if (value == "auto") { return ninfer::ImageDetail::Auto; }
    if (value == "low") { return ninfer::ImageDetail::Low; }
    if (value == "high") { return ninfer::ImageDetail::High; }
    return std::nullopt;
}

[[nodiscard]] inline const char* image_detail_name(ninfer::ImageDetail detail) noexcept {
    switch (detail) {
    case ninfer::ImageDetail::Auto:
        return "auto";
    case ninfer::ImageDetail::Low:
        return "low";
    case ninfer::ImageDetail::High:
        return "high";
    }
    return "auto";
}

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string input_schema_json;
    // Arguments are generated under input_schema_json (needs --structured-output). Unset where the
    // client says nothing, which --strict-tools reads as true.
    std::optional<bool> strict;
    std::optional<std::string> input_examples_json;
    std::optional<CacheBoundary> cache_boundary_after;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ToolChoiceMode {
    Auto,
    None,
};

struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    // Set when the caller selected one function: `tool_choice` naming it, or a forced choice over
    // exactly one callable tool. Empty leaves the choice to the model.
    std::string forced_name;
};

struct ChatTurn {
    ChatRole role = ChatRole::User;
    std::vector<ContentPart> content; // ordered parts; may be empty when wire content is empty
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id; // populated for role=tool
    // Optional protocol assertion for a tool result. Call-graph normalization verifies it against
    // the function identified by tool_call_id before the Engine sees the history.
    std::optional<std::string> tool_result_name;
    bool tool_result_is_error = false;
    std::string reasoning_content; // assistant thinking carried across turns (round-tripped to the
                                   // template)
    std::optional<CacheBoundary> cache_boundary_after;
};

// Sampling overrides that have an executable Engine meaning. Protocol-only
// fields are normalized or rejected before this value is constructed.
struct SamplingParams {
    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<double> min_p;
    std::optional<int> top_k;
    std::optional<double> presence_penalty;
    std::optional<double> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

// Protocol-level effort vocabulary. Each wire adapter accepts the values from
// its external contract; translation passes explicit values to the selected template.
enum class RequestedReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::optional<RequestedReasoningEffort>
parse_requested_reasoning_effort(std::string_view value) noexcept {
    if (value == "none" || value == "off") { return RequestedReasoningEffort::None; }
    if (value == "minimal") { return RequestedReasoningEffort::Minimal; }
    if (value == "low") { return RequestedReasoningEffort::Low; }
    if (value == "medium") { return RequestedReasoningEffort::Medium; }
    if (value == "high") { return RequestedReasoningEffort::High; }
    if (value == "xhigh") { return RequestedReasoningEffort::XHigh; }
    if (value == "max") { return RequestedReasoningEffort::Max; }
    return std::nullopt;
}

[[nodiscard]] constexpr std::string_view
requested_reasoning_effort_name(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
        return "none";
    case RequestedReasoningEffort::Minimal:
        return "minimal";
    case RequestedReasoningEffort::Low:
        return "low";
    case RequestedReasoningEffort::Medium:
        return "medium";
    case RequestedReasoningEffort::High:
        return "high";
    case RequestedReasoningEffort::XHigh:
        return "xhigh";
    case RequestedReasoningEffort::Max:
        return "max";
    }
    return {};
}

// Maximum tool-name length accepted at every protocol boundary and enforced on
// model-generated tool-call names. The OpenAI schema allows 64 bytes, but agent
// hosts synthesize longer names: VS Code Copilot wraps MCP tools as
// "activate_fallback_mcp_<server>_<tool>" (67 bytes observed), and the Anthropic
// adapter already accepted 128. 256 keeps real client names valid while still
// bounding prompt rendering and the streaming parser.
inline constexpr std::size_t kMaximumToolNameLength = 256;

// The sampler keeps at most kSamplingTopKCap (64) candidates, the runtime contract accepts top_k in
// [1,64]. A request top_k above it is clamped rather than refused, like Strata's cap at 64: with
// top_p or min_p active over the full vocabulary the nucleus almost always closes inside 64
// candidates. The effective value is what reaches the Engine and the request log. Negative values
// stay errors.
[[nodiscard]] constexpr int clamp_request_top_k(int top_k) noexcept {
    return top_k > kSamplingTopKCap ? kSamplingTopKCap : top_k;
}

// One piece of a raw prompt: text the artifact's tokenizer encodes, or a token id used as it is.
struct RawPromptPiece {
    std::string text;
    std::optional<ninfer::TokenId> token;
};

struct GenerationRequest {
    NgramSessionHints ngram_session;
    std::vector<ChatTurn> messages;
    // A raw prompt (llama.cpp's /completion, OpenAI's legacy /v1/completions) instead of messages:
    // generation continues it directly, with no chat template and no reasoning block.
    std::optional<std::vector<RawPromptPiece>> raw_prompt;
    // llama.cpp's cache_prompt: false keeps the request out of the context cache, neither reusing
    // a cached prefix nor retaining its own.
    bool cache_prompt = true;
    std::vector<ToolDefinition> tools;
    std::size_t tool_name_max_length = kMaximumToolNameLength;
    ToolChoice tool_choice;
    std::vector<std::string> stop_strings;
    bool stop_strings_apply_to_reasoning = false;
    // vLLM's bad_words, normalized (ninfer::ExecutionOptions::bad_words; needs
    // --structured-output).
    std::vector<std::string> bad_words;
    // NInfer's banned_scripts, normalized (ninfer::ExecutionOptions::banned_scripts; needs
    // --structured-output); nullopt takes the server's --banned-scripts.
    std::optional<std::vector<std::string>> banned_scripts;
    // Benchmark/serving extension shared with vLLM, SGLang and llama.cpp: suppress the
    // checkpoint's default stop tokens so generation runs to the requested token budget.
    // Caller-supplied stop tokens and stop strings still apply.
    bool ignore_eos = false;
    int max_tokens                       = 0; // resolved budget; zero means immediate output limit
    // The request omitted its limit and the server has no fixed default: GenerationService replaces
    // max_tokens (then the --max-context upper bound) with Engine::concurrent_output_budget().
    bool derive_output_budget = false;
    std::optional<bool> enable_thinking;      // unset => use the server default
    std::optional<std::uint32_t> thinking_budget;
    std::optional<RequestedReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // The client's live answer-now signal (POST /v1/answer_now), or none.
    std::shared_ptr<ninfer::AnswerNowSignal> answer_now;
    std::string chat_template_kwargs_json;
    // NInfer extension: name of a phantom-kv graft loaded with --graft. Unset => use the server's
    // --default-graft (if any); an empty name explicitly selects no graft.
    std::optional<std::string> graft;
    // llama.cpp's `lora`: the adapters loaded with --lora this request runs, by id, and their
    // scales; unset runs each at its server scale (ninfer::PromptOptions::lora).
    std::optional<std::vector<ninfer::LoraScale>> lora;
    ninfer::PromptContinuationMode continuation = ninfer::PromptContinuationMode::NewAssistantTurn;
    bool private_cache_boundary_at_prompt_end   = false;
    bool allow_engine_automatic_shared_prefixes = true;
    // False asks for at most one tool call per assistant turn. Decoding is not constrained; the
    // serving layer keeps the first call and drops the rest, which is the part of the contract a
    // client can actually observe.
    bool parallel_tool_calls = true;
    SamplingParams sampling;
    // Sampling from the token after the reasoning block closes (a `post_thinking` object).
    std::optional<SamplingParams> post_thinking;
    StructuredOutputOptions structured_output;
    // The request field that asked for structured_output, named by errors about it.
    std::string structured_output_param = "response_format";
    // Chat Completions takes a tool's strict flag as a hint where it cannot be enforced (a server
    // without --structured-output); the other protocols refuse it there.
    bool strict_tools_advisory = false;
    // Each generated content token's log probability, with `top_logprobs` (0 to
    // kMaximumTokenLogprobs) of its most likely alternatives in the response.
    bool logprobs    = false;
    int top_logprobs = 0;
    // ninfer::ExecutionOptions::prompt_logprobs: every prompt token's record as well (OpenAI's
    // legacy echo with logprobs), on a model that scores prompts.
    bool prompt_logprobs = false;
    // With logprobs: token ids whose exact log probabilities the first content token's record
    // carries (ninfer::ExecutionOptions::readout_tokens), the typed decisions' label readout.
    std::vector<ninfer::TokenId> readout_tokens;
    // ninfer::OutputOptions::raw: every generated token is content, a stop token or a special
    // token included, so a one-token read (the typed decisions, rerank) has its first token's
    // record whatever token the model chose. The output text is then raw.
    bool raw_output = false;
    // ninfer::PromptOptions::open_answer: the prompt opens the answer for a one-token read.
    bool open_answer = false;
    // ninfer::ExecutionOptions::speculative_drafting: false keeps --spec's drafter off a one-token
    // read that no read continues (rerank, typed decisions with one-character labels).
    bool speculative_drafting = true;

    // The alternatives each reported token carries, absent unless the request asked for logprobs.
    [[nodiscard]] std::optional<int> reported_top_logprobs() const noexcept {
        return logprobs ? std::optional<int>(top_logprobs) : std::nullopt;
    }

    [[nodiscard]] bool uses_tools() const noexcept {
        return !tools.empty() && tool_choice.mode != ToolChoiceMode::None;
    }

    [[nodiscard]] std::size_t media_item_count() const noexcept {
        std::size_t count = 0;
        for (const ChatTurn& message : messages) {
            for (const ContentPart& part : message.content) {
                if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) { ++count; }
            }
        }
        return count;
    }

    [[nodiscard]] bool has_tool_history() const noexcept {
        for (const ChatTurn& message : messages) {
            if (!message.tool_calls.empty() || message.role == ChatRole::Tool) { return true; }
        }
        return false;
    }
};

// The output limit of a request that omitted one.
inline void apply_default_output_limit(GenerationRequest& request, const RequestLimits& limits) {
    request.derive_output_budget = !limits.default_max_tokens.has_value();
    request.max_tokens           = limits.default_max_tokens.value_or(limits.max_context);
}

} // namespace ninfer::serve
