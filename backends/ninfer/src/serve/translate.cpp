#include "serve/translate.h"
#include "serve/request_json.h"
#include "serve/reasoning_text.h"
#include "product/prompt_input/prompt_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ninfer::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    ninfer::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    if (request.top_k) { sampling.top_k = static_cast<std::int32_t>(*request.top_k); }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) {
        sampling.seed = *request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = *server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && *sampling.temperature < 0.0F) {
        invalid_sampling("temperature must not be negative", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    if (sampling.top_k && *sampling.top_k < 0) {
        invalid_sampling("top_k must not be negative", "top_k");
    }
    if (sampling.top_k) { sampling.top_k = clamp_request_top_k(*sampling.top_k); }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

// Request fields over the server's --post-thinking overrides; neither present leaves the answer
// on the request's sampler. The request fields were range-checked by the protocol parser.
std::optional<ninfer::SamplingOverrides>
resolve_post_thinking_overrides(const std::optional<SamplingParams>& request,
                                const ServeOptions& server) {
    if (!request && !server.post_thinking_overrides) { return std::nullopt; }
    ninfer::SamplingOverrides sampling =
        server.post_thinking_overrides.value_or(ninfer::SamplingOverrides{});
    if (request) {
        if (request->temperature) {
            sampling.temperature = static_cast<float>(*request->temperature);
        }
        if (request->top_p) { sampling.top_p = static_cast<float>(*request->top_p); }
        if (request->min_p) { sampling.min_p = static_cast<float>(*request->min_p); }
        if (request->top_k) { sampling.top_k = static_cast<std::int32_t>(*request->top_k); }
        if (request->presence_penalty) {
            sampling.presence_penalty = static_cast<float>(*request->presence_penalty);
        }
        if (request->frequency_penalty) {
            sampling.frequency_penalty = static_cast<float>(*request->frequency_penalty);
        }
        if (request->seed) { sampling.seed = *request->seed; }
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

std::vector<const ToolDefinition*> effective_tools(const GenerationRequest& request) {
    std::vector<const ToolDefinition*> tools;
    if (!request.uses_tools()) { return tools; }
    tools.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) { tools.push_back(&tool); }
    return tools;
}

// The members follow the order the Qwen templates were trained on, name, description and
// parameters; `strict` is the server's enforcement flag for the output contract, and the frontend
// leaves it out of the rendered prompt.
// Agent harnesses often echo an assistant reasoning part by putting
// "<think>...</think>" into the visible message text. Qwen chat templates wrap
// reasoning themselves, so an echoed block becomes a second, sometimes
// unclosed, <think> and the conversation never reaches a clean finish.
// Normalize it here, centrally for every protocol route, before rendering.
std::string trim_space(std::string_view value) {
    constexpr std::string_view spaces = " \t\r\n";
    const auto first = value.find_first_not_of(spaces);
    if (first == std::string_view::npos) return {};
    const auto last = value.find_last_not_of(spaces);
    return std::string(value.substr(first, last - first + 1));
}

std::string take_think_block(std::string & text) {
    const size_t open = find_think_tag(text, 0, false);
    if (open == std::string::npos) return {};
    const size_t gt = text.find('>', open);
    const size_t body = gt == std::string::npos ? text.size() : gt + 1;
    const size_t close = find_think_tag(text, body, true);
    if (close == std::string::npos) {
        text.erase(open, body - open); // stray opener: drop it, keep the answer
        const auto answer = text.find_first_not_of(" \t\r\n");
        if (answer == std::string::npos) {
            text.clear();
        } else {
            text.erase(0, answer);
        }
        return {};
    }
    const size_t close_gt = text.find('>', close);
    const size_t after = close_gt == std::string::npos ? text.size() : close_gt + 1;
    std::string reasoning = trim_space(std::string_view(text).substr(body, close - body));
    text.erase(open, after - open);
    const auto answer = text.find_first_not_of(" \t\r\n");
    if (answer == std::string::npos) {
        text.clear();
    } else {
        text.erase(0, answer);
    }
    return reasoning;
}

void normalize_assistant_thinking(ninfer::ChatMessage & message) {
    if (message.role != ChatRole::Assistant) return;
    ninfer::MessagePart * first_text = nullptr;
    for (auto & part : message.parts) {
        if (part.kind == ninfer::MessagePartKind::Text) { first_text = &part; break; }
    }
    std::string extracted = first_text ? take_think_block(first_text->text) : std::string();
    if (!extracted.empty() && message.reasoning_content.empty()) {
        message.reasoning_content = std::move(extracted);
    }
    // A previous turn may have been served before the reasoning/answer split
    // was repaired: its "answer" is still sitting after </think> in reasoning.
    std::string answer = first_text ? std::move(first_text->text) : std::string();
    split_leaked_thinking(message.reasoning_content, answer);
    if (first_text) {
        first_text->text = std::move(answer);
    } else if (!answer.empty()) {
        ninfer::MessagePart part;
        part.kind = ninfer::MessagePartKind::Text;
        part.text = std::move(answer);
        message.parts.push_back(std::move(part));
    }
    strip_think_tags(message.reasoning_content);
    for (auto & part : message.parts) {
        if (part.kind == ninfer::MessagePartKind::Text) strip_think_tags(part.text);
    }
}

std::string render_tool_definition(const ToolDefinition& tool) {
    using Json  = RequestJson;
    Json schema = Json::parse(tool.input_schema_json);
    Json function{{"name", tool.name}};
    if (!tool.description.empty()) { function["description"] = tool.description; }
    function["parameters"] = std::move(schema);
    if (tool.input_examples_json) {
        function["input_examples"] = Json::parse(*tool.input_examples_json);
    }
    function["strict"] = tool.strict;
    return Json{{"type", "function"}, {"function", std::move(function)}}.dump();
}

// The wire value passes through unchanged. Templates accept different effort sets (the maintained
// Qwen3.8 template only low, medium and xhigh) while clients send the standard vocabulary (OpenAI
// and Claude Code 'high', pi 'minimal' and 'max'); the compiled template probes its accepted set
// once and renders a rejected effort as the nearest accepted one, so every endpoint, the CLI and
// chat_template_kwargs share one substitution that follows the selected template.
ninfer::ReasoningEffort template_reasoning_effort(RequestedReasoningEffort effort) {
    switch (effort) {
    case RequestedReasoningEffort::None:
        return ninfer::ReasoningEffort::None;
    case RequestedReasoningEffort::Minimal:
        return ninfer::ReasoningEffort::Minimal;
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
        return ninfer::ReasoningEffort::Medium;
    case RequestedReasoningEffort::High:
        return ninfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
        return ninfer::ReasoningEffort::XHigh;
    case RequestedReasoningEffort::Max:
        return ninfer::ReasoningEffort::Max;
    }
    throw std::logic_error("invalid requested reasoning effort");
}

} // namespace

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server) {
    using Json  = RequestJson;
    Json kwargs = request.chat_template_kwargs_json.empty()
                      ? Json::object()
                      : Json::parse(request.chat_template_kwargs_json);
    if (!kwargs.is_object())
        invalid_prompt_option("chat_template_kwargs must be an object", "chat_template_kwargs",
                              "invalid_template_option");
    auto merge_boolean = [&](const char* key, std::optional<bool> typed) {
        if (!kwargs.contains(key) || kwargs[key].is_null()) {
            kwargs.erase(key);
            return typed;
        }
        if (!kwargs[key].is_boolean())
            invalid_prompt_option(std::string(key) + " must be a boolean", key,
                                  "invalid_template_option");
        const bool nested = kwargs[key].get<bool>();
        if (typed && *typed != nested)
            invalid_prompt_option(std::string("conflicting ") + key + " values", key,
                                  "conflicting_template_option");
        kwargs.erase(key);
        return std::optional<bool>(nested);
    };
    auto thinking = merge_boolean("enable_thinking", request.enable_thinking);
    auto preserve = merge_boolean("preserve_thinking", request.preserve_thinking);
    auto effort   = request.reasoning_effort;
    if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
        if (!kwargs["reasoning_effort"].is_string())
            invalid_prompt_option("reasoning_effort must be a string", "reasoning_effort",
                                  "invalid_template_option");
        const auto nested =
            parse_requested_reasoning_effort(kwargs["reasoning_effort"].get<std::string>());
        if (!nested)
            invalid_prompt_option("invalid reasoning_effort", "reasoning_effort",
                                  "invalid_template_option");
        if (effort && effort != nested)
            invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                  "conflicting_template_option");
        effort = nested;
    }
    kwargs.erase("reasoning_effort");
    if (request.structured_output.kind != StructuredOutputKind::None) {
        if (!request.stop_strings.empty() ||
            request.continuation != PromptContinuationMode::NewAssistantTurn) {
            invalid_prompt_option(
                "structured output requires default stops and a new assistant turn",
                request.structured_output_param, "incompatible_structured_output");
        }
        // Preserve explicit reasoning requests; retain the economical final-only default when
        // the caller has not selected a reasoning mode or budget.
        if (!thinking && !effort && !request.thinking_budget) { thinking = false; }
    }
    // Thinking resolves to enabled when neither the request nor the server says otherwise, as the
    // family's templates treat an absent enable_thinking. A concrete value is what lets the
    // assistant-prefill guard below refuse a prefill that would open a thinking turn.
    ResolvedPromptSemantics result{
        .enable_thinking             = thinking ? thinking : server.enable_thinking.value_or(true),
        .preserve_thinking           = preserve ? preserve : server.preserve_thinking,
        .requested_preserve_thinking = preserve,
        .chat_template_kwargs_json   = kwargs.dump(),
    };
    result.structured_output_instruction = server.structured_output_instruction;
    // The server's default effort yields to everything the request decides: its own thinking
    // switch, a forced call, and an assistant prefill.
    std::optional<RequestedReasoningEffort> applied = effort;
    if (!applied && server.default_reasoning_effort && result.enable_thinking != false &&
        !(thinking && *server.default_reasoning_effort == RequestedReasoningEffort::None) &&
        request.tool_choice.forced_name.empty() &&
        request.continuation != ninfer::PromptContinuationMode::ContinueFinalAssistant) {
        applied = server.default_reasoning_effort;
    }
    if (applied) {
        const bool enables = *applied != RequestedReasoningEffort::None;
        if (effort && thinking && *thinking != enables)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                                  "reasoning_effort", "conflicting_template_option");
        // A request effort overrides the server's thinking default.
        result.enable_thinking  = enables;
        result.reasoning_effort = template_reasoning_effort(*applied);
        // The client's own choice; a server-default effort is logged as unset.
        result.requested_reasoning_effort = effort;
    }
    // An unset request field takes the server default; an explicit empty name opts out of it.
    const std::string& graft = request.graft ? *request.graft : server.default_graft;
    if (!graft.empty()) {
        const bool loaded = std::any_of(
            server.grafts.begin(), server.grafts.end(),
            [&](const ninfer::GraftSource& source) { return source.name == graft; });
        if (!loaded) {
            invalid_prompt_option("graft '" + graft + "' is not loaded on this server", "graft",
                                  "unknown_graft");
        }
        result.graft = graft;
    }
    if (request.lora) {
        for (const ninfer::LoraScale& entry : *request.lora) {
            if (entry.id >= server.steering.lora_adapters.size()) {
                invalid_prompt_option("lora id " + std::to_string(entry.id) +
                                          " is not an adapter loaded on this server",
                                      "lora", "unknown_lora_adapter");
            }
        }
        result.lora = request.lora;
    }
    if (!request.tool_choice.forced_name.empty() && result.enable_thinking != false) {
        // The call opener is written into the generation prompt, and a thinking prompt ends
        // inside the reasoning block, where the opener has no place. Reasoning that only a
        // default turned on (the server's, or the chat template's when nothing is set) yields to
        // the forced call, so clients that never mention reasoning can force a function;
        // reasoning the request itself asks for is refused rather than silently dropped.
        const bool reasoning_requested =
            thinking.value_or(false) || (effort && *effort != RequestedReasoningEffort::None);
        if (reasoning_requested) {
            invalid_prompt_option("a forced tool_choice cannot be combined with reasoning that "
                                  "the request enables",
                                  "tool_choice", "tool_choice_not_supported");
        }
        result.enable_thinking = false;
    }
    if (request.continuation == ninfer::PromptContinuationMode::ContinueFinalAssistant &&
        result.enable_thinking == true) {
        invalid_prompt_option("assistant prefill cannot be combined with enabled thinking",
                              "messages", "assistant_prefill_not_supported");
    }
    return result;
}

ninfer::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media) {
    ninfer::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (std::size_t turn_index = 0; turn_index < request.messages.size(); ++turn_index) {
        const ChatTurn& turn = request.messages[turn_index];
        ninfer::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(ninfer::ToolCall{call.id, call.name, call.arguments_json});
        }

        if (turn.role == ChatRole::Tool && turn.tool_result_is_error) {
            ninfer::MessagePart error;
            error.text = "[tool_error]\n";
            message.parts.push_back(std::move(error));
        }

        std::uint64_t text_bytes = 0;
        for (std::size_t part_index = 0; part_index < turn.content.size(); ++part_index) {
            const ContentPart& part = turn.content[part_index];
            if (part.kind == ContentKind::Text) {
                ninfer::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                if (part.text.size() > std::numeric_limits<std::uint32_t>::max() - text_bytes) {
                    throw std::invalid_argument("cacheable instruction text exceeds uint32");
                }
                text_bytes += part.text.size();
            } else if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                ninfer::MessagePart media;
                media.kind  = ninfer::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
            } else {
                ApiError error;
                error.message = "content type '" + part.type_raw + "' is not supported";
                error.param   = "messages";
                error.code    = "modality_not_supported";
                throw ApiException(std::move(error));
            }
            if (part.cache_boundary_after) {
                if (turn_index >= std::numeric_limits<std::uint32_t>::max() ||
                    part_index >= std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("conversation cache boundary exceeds uint32");
                }
                const bool leading_instruction =
                    turn_index == 0 &&
                    (turn.role == ChatRole::System || turn.role == ChatRole::Developer) &&
                    part.kind == ContentKind::Text;
                if (leading_instruction) {
                    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                        .kind     = part.cache_boundary_after->kind,
                        .evidence = part.cache_boundary_after->evidence,
                        .location = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
                        .leading_instruction_bytes = static_cast<std::uint32_t>(text_bytes),
                    });
                } else {
                    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                        .after_message_count = static_cast<std::uint32_t>(turn_index + 1U),
                        .kind                = part.cache_boundary_after->kind,
                        .evidence            = part.cache_boundary_after->evidence,
                        .location = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                        .after_message_part_count =
                            static_cast<std::uint32_t>(message.parts.size()),
                    });
                }
            }
        }
        normalize_assistant_thinking(message);
        input.messages.push_back(std::move(message));
        if (turn.cache_boundary_after) {
            if (input.messages.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::overflow_error("conversation cache boundary exceeds uint32");
            }
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .after_message_count = static_cast<std::uint32_t>(input.messages.size()),
                .kind                = turn.cache_boundary_after->kind,
                .evidence            = turn.cache_boundary_after->evidence,
                .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
            });
        }
    }

    input.options.continuation                     = request.continuation;
    input.options.enable_thinking                  = semantics.enable_thinking;
    input.options.reasoning_effort                 = semantics.reasoning_effort;
    input.options.preserve_thinking                = semantics.preserve_thinking;
    input.options.chat_template_kwargs_json        = semantics.chat_template_kwargs_json;
    input.options.graft                            = semantics.graft;
    input.options.lora                             = semantics.lora;
    input.options.add_vision_id                    = false;
    input.options.speculative_drafting             = request.speculative_drafting;
    input.options.open_answer                      = request.open_answer;
    const std::vector<const ToolDefinition*> tools = effective_tools(request);
    input.options.tool_jsons.reserve(tools.size());
    for (std::size_t index = 0; index < tools.size(); ++index) {
        input.options.tool_jsons.push_back(render_tool_definition(*tools[index]));
        if (tools[index]->cache_boundary_after) {
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .kind             = tools[index]->cache_boundary_after->kind,
                .evidence         = tools[index]->cache_boundary_after->evidence,
                .location         = ninfer::PromptCacheMarkerLocation::ToolBoundary,
                .after_tool_count = static_cast<std::uint32_t>(index + 1U),
            });
        }
    }
    if (request.uses_tools()) { input.options.forced_tool_name = request.tool_choice.forced_name; }
    input.context_cache.allow_engine_automatic_shared_prefixes =
        request.allow_engine_automatic_shared_prefixes;
    if (request.private_cache_boundary_at_prompt_end && !input.messages.empty()) {
        const ninfer::PromptCacheMarker automatic{
            .after_message_count = static_cast<std::uint32_t>(input.messages.size()),
            .kind                = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
            .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
        };
        input.context_cache.markers.insert(input.context_cache.markers.begin(), automatic);
    }
    if (semantics.structured_output_instruction) {
        product::apply_structured_output_instruction(input, request.structured_output);
    }
    return input;
}

std::optional<std::string> derived_session_key(const GenerationRequest& request) {
    const auto append_text = [](std::string& out, const ChatTurn& turn) {
        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Text) { out += part.text; }
        }
    };
    std::string preimage;
    for (const ChatTurn& turn : request.messages) {
        if (turn.role == ChatRole::System || turn.role == ChatRole::Developer) {
            append_text(preimage, turn);
            preimage += '\x1f';
        }
    }
    const auto first_user =
        std::find_if(request.messages.begin(), request.messages.end(),
                     [](const ChatTurn& turn) { return turn.role == ChatRole::User; });
    if (first_user == request.messages.end()) { return std::nullopt; }
    const std::size_t instructions = preimage.size();
    append_text(preimage, *first_user);
    if (preimage.size() == instructions) { return std::nullopt; }
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char c : preimage) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ULL;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string key              = "cs-";
    for (int shift = 60; shift >= 0; shift -= 4) { key += kHex[(hash >> shift) & 0xFU]; }
    return key;
}

ninfer::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = allow_prefix_reuse;
    options.execution.structured_output       = request.structured_output;
    if (semantics.enable_thinking != false) {
        options.execution.thinking.budget =
            request.thinking_budget ? request.thinking_budget : server.default_thinking_budget;
        options.execution.thinking.answer_reserve = server.thinking_answer_reserve;
        // Constrained requests too: the guard's control span goes through the same grammar-checked
        // path a reached thinking budget uses.
        options.execution.thinking.loop = server.reasoning_loop;
    }
    options.execution.thinking.answer_now  = request.answer_now;
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.execution.post_thinking_sampling =
        resolve_post_thinking_overrides(request.post_thinking, server);
    // A second tool call repeats the first one's markup and function name, which a presence penalty
    // punishes: under the Qwen presets' 1.5 the model drops calls it would otherwise make. A request
    // that offers tools samples without one unless the request or the server named a value.
    if (request.uses_tools()) {
        if (!options.execution.sampling.presence_penalty) {
            options.execution.sampling.presence_penalty = 0.0F;
        }
        if (options.execution.post_thinking_sampling &&
            !options.execution.post_thinking_sampling->presence_penalty) {
            options.execution.post_thinking_sampling->presence_penalty = 0.0F;
        }
    }
    options.execution.bad_words      = request.bad_words;
    options.execution.logprobs       = request.logprobs;
    options.execution.readout_tokens = request.readout_tokens;
    options.execution.speculative_drafting = request.speculative_drafting;
    options.output.raw                     = request.raw_output;
    options.output.preserve_special_tokens =
        request.structured_output.kind == StructuredOutputKind::None &&
        (request.uses_tools() || request.has_tool_history());
    options.output.tool_name_max_length = static_cast<std::uint32_t>(request.tool_name_max_length);
    options.stop.include_model_defaults = !request.ignore_eos;
    options.stop.strings.reserve(request.stop_strings.size() *
                                 (request.stop_strings_apply_to_reasoning ? 2U : 1U));
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                ninfer::StopString{.text              = stop,
                                   .channel           = ninfer::OutputChannel::Content,
                                   .include_in_output = false});
            if (request.stop_strings_apply_to_reasoning) {
                options.stop.strings.push_back(
                    ninfer::StopString{.text              = stop,
                                       .channel           = ninfer::OutputChannel::Reasoning,
                                       .include_in_output = false});
            }
        }
    }
    return options;
}

} // namespace ninfer::serve
