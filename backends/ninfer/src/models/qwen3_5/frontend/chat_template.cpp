#include "models/qwen3_5/frontend/chat_template.h"

#include "models/qwen3_5/frontend/deepseek_output.h"
#include "models/qwen3_5/frontend/flint_output.h"
#include "models/qwen3_5/frontend/gemma_output.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/inkling_output.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/mistral5_output.h"
#include "models/qwen3_5/frontend/muse_output.h"
#include "models/qwen3_5/frontend/prompt_layout.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/exact_json.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <future>
#include <map>
#include <stdexcept>
#include <system_error>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return "developer";
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

// What the generation prompt ends with when the caller forced a function: the syntax's call opener
// up to the function name, then what follows the name. Everything the model produces after it can
// only continue that call.
struct ForcedCallOpener {
    std::string head;
    std::string_view tail;
};

ForcedCallOpener forced_call_opener(ToolCallSyntax syntax) {
    switch (syntax) {
    case ToolCallSyntax::Qwen:
        return {.head = "<tool_call>\n<function=", .tail = ">\n"};
    case ToolCallSyntax::Gemma:
        // <|tool_call> is a special token, which the tokenizer reads here as it does in the
        // template's own rendering of an earlier call; the name is the only literal text.
        return {.head = std::string(kGemmaCallOpen) + std::string(kGemmaCallHead),
                .tail = kGemmaArgumentsOpen};
    case ToolCallSyntax::Mistral5:
        // [TOOL_CALLS] and [ARGS] are control tokens; the call's JSON arguments follow [ARGS].
        return {.head = std::string(kMistral5CallOpen), .tail = kMistral5Arguments};
    case ToolCallSyntax::Flint:
        // <tool_call> is a token of Flint's vocabulary; the arguments follow the name directly
        // (render_as opens the first where the function requires one).
        return {.head = std::string(kFlintCallOpen), .tail = {}};
    case ToolCallSyntax::DeepSeek:
        // The calls block after the closed reasoning, then the call's invoke tag; its parameters
        // follow on the next line.
        return {.head = std::string(kDeepSeekCallsSeparator) + std::string(kDeepSeekCallsOpen) +
                        "\n" + std::string(kDeepSeekInvokeOpen),
                .tail = "\">\n"};
    case ToolCallSyntax::Inkling:
        // A call block's header names the function; the model writes the call's JSON after it.
        return {.head = std::string(kInklingHeader), .tail = kInklingCallOpen};
    case ToolCallSyntax::Hy4:
        return {.head = std::string(kHy4CallsOpen) + std::string(kHy4CallOpen), .tail = {}};
    case ToolCallSyntax::Muse:
        // The generation prompt's header gets the function as its recipient; the call's invoke
        // tag names it again (render_as writes that part).
        return {.head = " to=", .tail = {}};
    }
    throw std::invalid_argument("invalid tool call syntax");
}

struct ContentSource {
    std::uint32_t tag = 0;
    std::vector<std::size_t> part_ends;
    std::vector<std::uint32_t> part_tags;
    std::vector<std::optional<std::size_t>> part_media;
    std::uint32_t reasoning_tag = 0;
};

// Where the first `bytes` bytes of the parts' own text end in the message's joined text, which may
// hold separators between the parts; `ends` holds the end of each part there.
std::size_t joined_offset(const std::vector<ChatPart>& parts, const std::vector<std::size_t>& ends,
                          std::size_t bytes) {
    std::size_t text = 0;
    for (std::size_t i = 0; i < ends.size(); ++i) {
        text += parts[i].text.size();
        if (bytes <= text) return ends[i] - (text - bytes);
    }
    return std::string::npos;
}

// Thinking efforts in ascending order; bit i of an accepted-effort mask stands for entry i.
constexpr std::array<std::string_view, 6> kThinkingEfforts = {"minimal", "low",   "medium",
                                                             "high",    "xhigh", "max"};

// Templates accept different effort sets (the official Qwen3.8 template only low, medium and
// xhigh), while clients send the standard values. A rejected effort becomes the nearest accepted
// one, and a tie rounds up so the request thinks at least as much as it asked: high and max
// become xhigh there. DeepSeek's release gives xhigh the budget of high, not of max. A template
// that accepts none keeps the request's value and its error.
std::string_view accepted_effort(std::string_view requested, std::uint8_t accepted,
                                 ToolCallSyntax syntax) {
    const auto found = std::find(kThinkingEfforts.begin(), kThinkingEfforts.end(), requested);
    if (found == kThinkingEfforts.end() || accepted == 0) return requested;
    const auto index = static_cast<std::size_t>(found - kThinkingEfforts.begin());
    const auto has   = [&](std::size_t i) { return ((accepted >> i) & 1U) != 0; };
    if (has(index)) return requested;
    if (syntax == ToolCallSyntax::DeepSeek && requested == "xhigh")
        return accepted_effort("high", accepted, syntax);
    for (std::size_t distance = 1; distance < kThinkingEfforts.size(); ++distance) {
        if (index + distance < kThinkingEfforts.size() && has(index + distance))
            return kThinkingEfforts[index + distance];
        if (index >= distance && has(index - distance)) return kThinkingEfforts[index - distance];
    }
    return requested;
}

struct ProbedEfforts {
    std::uint8_t accepted = 0x3f;
    CompiledChatTemplate::DisableEffort disable = CompiledChatTemplate::DisableEffort::None;
};

// The text of a small conversation with a generation prompt, rendered at resolve to learn how the
// template behaves; nothing where the template raises.
std::optional<std::string> probe_render(const text::JinjaTemplate& compiled,
                                        const Json& special_tokens, Json messages,
                                        Json context = Json::object()) {
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens.items()) control_variables.push_back(item.key());
    context["continue_final_message"] = false;
    context["messages"]               = std::move(messages);
    context["add_generation_prompt"]  = true;
    context.update(special_tokens);
    try {
        return compiled.render(context, {.control_variables = control_variables}).text;
    } catch (const std::exception&) { return std::nullopt; }
}

Json probe_message(std::string_view role, std::string_view content = "probe") {
    return Json{{"role", role}, {"content", content}};
}

// What the template writes behind a user message to open the assistant's turn, under the variables
// of `context`: nothing for a template whose model opens its messages itself.
std::string generation_prompt_after_user(const text::JinjaTemplate& compiled, Json context,
                                         const text::TemplateRenderOptions& options) {
    context["messages"]              = Json::array({probe_message("user")});
    context["add_generation_prompt"] = false;
    const std::string without        = compiled.render(context, options).text;
    context["add_generation_prompt"] = true;
    const std::string with           = compiled.render(context, options).text;
    return with.starts_with(without) ? with.substr(without.size()) : std::string();
}

// Renders a one-message chat once per effort to learn which thinking efforts and which disable
// keyword ("none", "off", or omitted) the template accepts without raising. A template that cannot
// render the probe without an effort says nothing about its efforts, so every effort stays accepted.
ProbedEfforts probe_accepted_efforts(const text::JinjaTemplate& compiled,
                                     const Json& special_tokens) {
    const auto renders = [&](bool enable_thinking, std::optional<std::string_view> effort) {
        Json context{{"enable_thinking", enable_thinking}};
        if (effort) context["reasoning_effort"] = *effort;
        return probe_render(compiled, special_tokens, Json::array({probe_message("user")}),
                            std::move(context))
            .has_value();
    };
    constexpr std::uint8_t kAll = (1U << kThinkingEfforts.size()) - 1U;
    ProbedEfforts out{.accepted = kAll, .disable = CompiledChatTemplate::DisableEffort::None};
    if (!renders(true, std::nullopt)) return out;
    out.accepted = 0;
    for (std::size_t i = 0; i < kThinkingEfforts.size(); ++i) {
        if (renders(true, kThinkingEfforts[i])) out.accepted |= static_cast<std::uint8_t>(1U << i);
    }
    if (renders(false, "none")) {
        out.disable = CompiledChatTemplate::DisableEffort::None;
    } else if (renders(false, "off")) {
        out.disable = CompiledChatTemplate::DisableEffort::Off;
    } else if (renders(false, "no_think")) {
        out.disable = CompiledChatTemplate::DisableEffort::NoThink;
    } else if (renders(false, std::nullopt)) {
        out.disable = CompiledChatTemplate::DisableEffort::Omit;
    }
    return out;
}

// Renders a one-message generation prompt with thinking off: Qwen4's template closes an empty
// reasoning block there as `<think></think>`, Qwen3.5's as `<think>\n\n</think>\n\n`.
ReasoningLayout probe_reasoning_layout(const text::JinjaTemplate& compiled,
                                       const Json& special_tokens) {
    const auto prompt = probe_render(compiled, special_tokens, Json::array({probe_message("user")}),
                                     Json{{"enable_thinking", false}});
    return prompt && prompt->ends_with("<think></think>") ? ReasoningLayout::Compact
                                                          : ReasoningLayout::Spaced;
}

// Renders an instruction in front of a conversation and after an answer, as a developer and as a
// system message, to find where the template prints which.
CompiledChatTemplate::DeveloperRole probe_developer_role(const text::JinjaTemplate& compiled,
                                                         const Json& special_tokens) {
    using DeveloperRole = CompiledChatTemplate::DeveloperRole;
    constexpr std::string_view kInstruction = "instruction-probe";
    const auto prints = [&](std::string_view role, bool first) {
        Json messages = Json::array({probe_message(role, kInstruction), probe_message("user")});
        if (!first) {
            messages.insert(messages.begin(), {probe_message("user"), probe_message("assistant")});
        }
        const auto prompt = probe_render(compiled, special_tokens, std::move(messages));
        return prompt && prompt->find(kInstruction) != std::string::npos;
    };
    bool own = false, system = false;
    for (const bool first : {true, false}) {
        if (prints("developer", first)) {
            own = true;
        } else if (prints("system", first)) {
            system = true;
        }
    }
    if (!system) return DeveloperRole::Own;
    return own ? DeveloperRole::OwnThenSystem : DeveloperRole::System;
}

void merge_option(Json& context, std::string_view key, const Json& value) {
    const std::string name(key);
    if (context.contains(name) && !context[name].is_null() && context[name] != value) {
        throw std::invalid_argument("conflicting chat template parameter: " + name);
    }
    context[name] = value;
}

Json template_parameters(const ChatRenderOptions& options, const Json& special_tokens,
                         std::uint8_t accepted_efforts,
                         CompiledChatTemplate::DisableEffort disable_effort) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) throw std::invalid_argument("chat_template_kwargs must be an object");
    for (const auto& item : context.items()) {
        const auto& key = item.key();
        if (key == "messages" || key == "tools" || key == "response_format" ||
            key == "add_generation_prompt" || key == "continue_final_message" ||
            key == "bos_token" || key == "eos_token" || key == "pad_token" || key == "unk_token" ||
            key == "sep_token" || key == "cls_token" || key == "mask_token" ||
            key == "additional_special_tokens" || special_tokens.contains(key)) {
            throw std::invalid_argument("chat_template_kwargs cannot override " + key);
        }
    }
    for (const char* name :
         {"enable_thinking", "preserve_thinking", "reasoning_effort", "add_vision_id"}) {
        if (context.contains(name) && context[name].is_null()) context.erase(name);
    }
    if (options.enable_thinking) merge_option(context, "enable_thinking", *options.enable_thinking);
    if (options.preserve_thinking)
        merge_option(context, "preserve_thinking", *options.preserve_thinking);
    if (options.reasoning_effort) {
        const auto name = reasoning_effort_name(*options.reasoning_effort);
        if (name.empty()) throw std::invalid_argument("invalid reasoning effort");
        // Treat "off" in chat_template_kwargs as the same disable intent as ReasoningEffort::None.
        if (*options.reasoning_effort == ReasoningEffort::None &&
            context.contains("reasoning_effort") && context["reasoning_effort"] == "off") {
            context["reasoning_effort"] = name;
        } else {
            merge_option(context, "reasoning_effort", name);
        }
    }
    if (options.add_vision_id) merge_option(context, "add_vision_id", true);
    for (const char* name : {"enable_thinking", "preserve_thinking", "add_vision_id"}) {
        if (context.contains(name) && !context[name].is_boolean()) {
            throw std::invalid_argument(std::string(name) + " must be a boolean");
        }
    }
    if (context.contains("reasoning_effort")) {
        const auto& effort = context["reasoning_effort"];
        if (!effort.is_string() ||
            (effort != "none" && effort != "off" && effort != "no_think" && effort != "minimal" &&
             effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh" &&
             effort != "max")) {
            throw std::invalid_argument("invalid reasoning_effort template parameter");
        }
        const bool thinking = effort != "none" && effort != "off" && effort != "no_think";
        if (context.contains("enable_thinking") && context["enable_thinking"] != thinking) {
            throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
        }
        // The protocol's 'none'/'off'/'no_think' is an explicit disable mapped to the template's
        // own disable vocabulary. Other efforts retain template defaults and render as the nearest
        // effort the template accepts.
        if (!thinking) {
            context["enable_thinking"] = false;
            switch (disable_effort) {
            case CompiledChatTemplate::DisableEffort::None:
                context["reasoning_effort"] = "none";
                break;
            case CompiledChatTemplate::DisableEffort::Off:
                context["reasoning_effort"] = "off";
                break;
            case CompiledChatTemplate::DisableEffort::NoThink:
                context["reasoning_effort"] = "no_think";
                break;
            case CompiledChatTemplate::DisableEffort::Omit:
                context.erase("reasoning_effort");
                break;
            }
        } else {
            const std::string requested = effort.get<std::string>();
            context["reasoning_effort"] =
                accepted_effort(requested, accepted_efforts, options.tool_call_syntax);
        }
    } else if (disable_effort == CompiledChatTemplate::DisableEffort::NoThink &&
               context.contains("enable_thinking") && context["enable_thinking"] == false) {
        context["reasoning_effort"] = "no_think";
    }
    context.update(special_tokens);
    return context;
}

std::optional<std::size_t> containing_message(const PromptLayout& layout, text::ByteSpan region) {
    for (std::size_t i = 0; i < layout.messages.size(); ++i) {
        const auto& message = layout.messages[i];
        if (region.begin >= message.content_begin && region.end <= message.content_end) return i;
    }
    return std::nullopt;
}

// Equal text alone does not prove equal control-token interpretation.
bool same_prefix(const text::TemplateOutput& lhs, const text::TemplateOutput& rhs,
                 std::size_t size) {
    if (lhs.text.size() < size || rhs.text.size() < size ||
        std::string_view(lhs.text).substr(0, size) != std::string_view(rhs.text).substr(0, size))
        return false;
    for (std::size_t i = 0;; ++i) {
        const bool left  = i < lhs.literal_spans.size() && lhs.literal_spans[i].begin < size;
        const bool right = i < rhs.literal_spans.size() && rhs.literal_spans[i].begin < size;
        if (!left || !right) return left == right;
        const auto a = lhs.literal_spans[i];
        const auto b = rhs.literal_spans[i];
        if (a.begin != b.begin || std::min(a.end, size) != std::min(b.end, size)) return false;
    }
}

bool has_text(const ChatMessage& message) {
    return std::any_of(message.parts.begin(), message.parts.end(), [](const ChatPart& part) {
        return part.text.find_first_not_of(" \t\r\n\f\v") != std::string::npos;
    });
}

// Whether the output holds bytes of the input string that carries `tag`, or the place where
// trimming collapsed them.
bool prints_source(const text::TemplateOutput& output, std::uint32_t tag) {
    const auto tagged = [&](const auto& mark) { return mark.tag == tag; };
    return std::any_of(output.regions.begin(), output.regions.end(), tagged) ||
           std::any_of(output.boundary_mappings.begin(), output.boundary_mappings.end(), tagged);
}

bool real_user(const ChatMessage& message) {
    if (message.role != ChatRole::User) return false;
    if (message.has_media()) return true;
    std::string content;
    for (const auto& part : message.parts) content += part.text;
    const auto chars  = text::unicode_internal::utf8_codepoints(content, "message content");
    std::size_t begin = 0, end = chars.size();
    while (begin < end && text::unicode_internal::is_whitespace(chars[begin].value)) ++begin;
    while (end > begin && text::unicode_internal::is_whitespace(chars[end - 1].value)) --end;
    const auto offset = begin < chars.size() ? chars[begin].offset : content.size();
    const auto limit  = end < chars.size() ? chars[end].offset : content.size();
    const auto body   = std::string_view(content).substr(offset, limit - offset);
    return !(body.starts_with("<tool_response>") && body.ends_with("</tool_response>"));
}

// Whether an assistant message follows the request's query (its last real user message, or
// without one its last tool result): render_as then probes a next user turn.
bool assistant_after_query(const std::vector<ChatMessage>& messages) {
    std::optional<std::size_t> query;
    for (std::size_t i = messages.size(); i > 0; --i) {
        if (real_user(messages[i - 1])) {
            query = i - 1;
            break;
        }
        if (!query && messages[i - 1].role == ChatRole::Tool) query = i - 1;
    }
    return query && std::any_of(messages.begin() + static_cast<std::ptrdiff_t>(*query) + 1,
                                messages.end(), [](const ChatMessage& message) {
                                    return message.role == ChatRole::Assistant;
                                });
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    return std::any_of(parts.begin(), parts.end(),
                       [](const ChatPart& part) { return part.kind != ChatPartKind::Text; });
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source, std::string source_name,
                                                   Json special_tokens) {
    CompiledChatTemplate result(text::JinjaTemplate(std::string(source), std::move(source_name)),
                                std::move(special_tokens));
    const ProbedEfforts probed = probe_accepted_efforts(result.compiled_, result.special_tokens_);
    result.accepted_efforts_   = probed.accepted;
    result.disable_effort_     = probed.disable;
    result.reasoning_layout_   = probe_reasoning_layout(result.compiled_, result.special_tokens_);
    result.developer_role_     = probe_developer_role(result.compiled_, result.special_tokens_);
    return result;
}

void CompiledChatTemplate::set_fallback(CompiledChatTemplate fallback) {
    fallback_ = std::make_shared<const CompiledChatTemplate>(std::move(fallback));
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          ChatRenderOptions options,
                                          const PreparationControl& control) const {
    // A text that raises at a later instruction would first render everything before it.
    if (fallback_ && messages.size() > 1 &&
        std::any_of(messages.begin() + 1, messages.end(), [](const ChatMessage& message) {
            return message.role == ChatRole::System || message.role == ChatRole::Developer;
        })) {
        return fallback_->render(messages, std::move(options), control);
    }
    // A developer message is a system-level instruction, so a template without the role (the
    // upstream Qwen templates raise on it, DeepSeek-V4.1's leaves the message out) gets it as a
    // system message; a template that refuses the system role as well still fails.
    const bool developer =
        std::any_of(messages.begin(), messages.end(), [](const ChatMessage& message) {
            return message.role == ChatRole::Developer;
        });
    const bool as_system = developer && developer_role_ == DeveloperRole::System;
    try {
        return render_as(messages, options, control, as_system);
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument&) {
        if (fallback_) return fallback_->render(messages, std::move(options), control);
        if (!developer || as_system) throw;
        return render_as(messages, options, control, true);
    }
}

RenderedChat CompiledChatTemplate::render_as(const std::vector<ChatMessage>& messages,
                                             const ChatRenderOptions& options,
                                             const PreparationControl& control,
                                             bool developer_as_system) const {
    if (messages.empty()) throw std::invalid_argument("chat requires at least one message");
    check_preparation_control(control, "chat template");
    const bool continuation =
        options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    Json context =
        template_parameters(options, special_tokens_, accepted_efforts_, disable_effort_);
    if (context.value("enable_thinking", true) == false && !context.contains("reasoning_effort")) {
        if (options.tool_call_syntax == ToolCallSyntax::Inkling) {
            // Inkling's template has no thinking switch: its effort level 0 is the model's own.
            context["reasoning_effort"] = "none";
        } else if (options.tool_call_syntax == ToolCallSyntax::Muse) {
            // Muse Glimmer's template has no thinking switch either: the generation prompt closes
            // an empty reasoning message, and the system prompt asks for the least reasoning.
            context["reasoning_effort"] = "low";
        } else if (disable_effort_ == DisableEffort::Off) {
            context["reasoning_effort"] = "off";
        }
    }
    if (continuation) {
        const auto& final = messages.back();
        if (final.role != ChatRole::Assistant || final.has_media() ||
            !final.reasoning_content.empty() || !final.tool_calls.empty() ||
            context.value("enable_thinking", false)) {
            throw std::invalid_argument("assistant continuation requires a final text-only "
                                        "assistant message and disabled thinking");
        }
    }
    context["continue_final_message"] = continuation;
    context["messages"]               = Json::array();
    context["add_generation_prompt"]  = !continuation && options.add_generation_prompt;
    std::vector<text::TemplateInputRegion> regions;
    std::uint32_t next_tag = 1;
    const auto tag         = [&](std::string pointer) {
        const auto id = next_tag++;
        regions.push_back({std::move(pointer), id});
        return id;
    };
    // Gemma 4's template writes an assistant message's calls and their responses before its text,
    // then closes the turn: text the model wrote before a call reads as its answer to the response,
    // and a prompt that ends there has no model turn to write in. Such a message goes to the
    // template as two messages of one model turn, the text first. Kept thinking of an earlier turn
    // renders only on a message with calls, so that message stays whole.
    const auto text_before_calls = [&](std::size_t index) {
        const ChatMessage& message = messages[index];
        if (options.tool_call_syntax != ToolCallSyntax::Gemma ||
            message.role != ChatRole::Assistant || message.tool_calls.empty()) {
            return false;
        }
        if (!message.has_media() && !has_text(message)) return false;
        return message.reasoning_content.empty() || !context.value("preserve_thinking", false) ||
               std::none_of(messages.begin() + static_cast<std::ptrdiff_t>(index) + 1,
                            messages.end(),
                            [](const ChatMessage& later) { return later.role == ChatRole::User; });
    };
    // Mistral 5 reads the reasoning of its earlier turns unless a request drops it. Published
    // artifacts embed templates that drop it when the variable is undefined, so it is always
    // defined here; others print it whatever the variable says, so a request that drops it filters
    // the messages before adjacent replies are grouped, and the next-turn probe likewise.
    const bool mistral = options.tool_call_syntax == ToolCallSyntax::Mistral5;
    if (mistral && !context.contains("preserve_thinking")) context["preserve_thinking"] = true;
    const bool drop_history = mistral && !context.value("preserve_thinking", true);
    std::size_t keep_from = 0;
    if (drop_history) {
        for (std::size_t i = messages.size(); i > 0; --i) {
            if (messages[i - 1].role == ChatRole::User) {
                keep_from = i;
                break;
            }
        }
    }
    // DeepSeek-V4.1's encoder puts a blank line between the parts of a message, the other formats
    // nothing. The parts of a message with media reach the template apart, which joins them.
    const std::string_view part_separator =
        options.tool_call_syntax == ToolCallSyntax::DeepSeek ? "\n\n" : "";
    std::vector<ContentSource> sources(messages.size());
    // The template messages that the first n input messages became.
    std::vector<std::size_t> context_ends(messages.size() + 1);
    std::vector<Modality> media;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        if (instruction(message.role) &&
            (message.has_media() || !message.reasoning_content.empty() ||
             !message.tool_calls.empty() || !message.tool_call_id.empty())) {
            throw std::invalid_argument("system and developer messages may contain only text");
        }
        Json value{{"role", message.role == ChatRole::Developer && developer_as_system
                                ? role_name(ChatRole::System)
                                : role_name(message.role)}};
        const auto pointer = "/messages/" + std::to_string(context["messages"].size());
        auto& origin       = sources[i];
        if (!message.has_media()) {
            std::string content;
            for (const auto& part : message.parts) {
                if (!origin.part_ends.empty() && !part.continues_previous)
                    content += part_separator;
                content += part.text;
                origin.part_ends.push_back(content.size());
            }
            value["content"] = std::move(content);
            origin.tag       = tag(pointer + "/content");
        } else {
            value["content"] = Json::array();
            for (std::size_t j = 0; j < message.parts.size(); ++j) {
                const auto& part = message.parts[j];
                const auto item  = pointer + "/content/" + std::to_string(j);
                if (part.kind == ChatPartKind::Text) {
                    value["content"].push_back({{"type", "text"}, {"text", part.text}});
                    origin.part_tags.push_back(tag(item + "/text"));
                    origin.part_media.push_back(std::nullopt);
                } else {
                    const bool image = part.kind == ChatPartKind::Image;
                    value["content"].push_back({{"type", image ? "image" : "video"}});
                    origin.part_media.push_back(media.size());
                    media.push_back(image ? Modality::Image : Modality::Video);
                    origin.part_tags.push_back(0);
                }
            }
        }
        if (i >= keep_from && !message.reasoning_content.empty()) {
            value["reasoning_content"] = message.reasoning_content;
            origin.reasoning_tag       = tag(pointer + "/reasoning_content");
        }
        if (!message.tool_calls.empty()) {
            value["tool_calls"] = Json::array();
            for (const auto& call : message.tool_calls) {
                value["tool_calls"].push_back(
                    {{"id", call.id},
                     {"type", "function"},
                     {"function",
                      {{"name", call.name},
                       {"arguments", (call.arguments_json.empty()
                                          ? Json::object()
                                          : text::parse_exact_json(call.arguments_json))}}}});
            }
        }
        if (!message.tool_call_id.empty()) value["tool_call_id"] = message.tool_call_id;
        if (text_before_calls(i)) {
            Json calls{{"role", value["role"]},
                       {"content", ""},
                       {"tool_calls", std::move(value["tool_calls"])}};
            value.erase("tool_calls");
            context["messages"].push_back(std::move(value));
            context["messages"].push_back(std::move(calls));
        } else {
            context["messages"].push_back(std::move(value));
        }
        context_ends[i + 1] = context["messages"].size();
    }
    std::vector<std::uint32_t> tool_tags;
    if (!options.tool_jsons.empty()) {
        context["tools"] = Json::array();
        for (std::size_t i = 0; i < options.tool_jsons.size(); ++i) {
            Json tool = text::parse_exact_json(options.tool_jsons[i]);
            // `strict` selects the output contract's grammar; the model reads a definition as its
            // template was trained on it, without that server flag.
            if (tool.is_object()) {
                const auto function = tool.find("function");
                if (function != tool.end() && function->is_object()) { function->erase("strict"); }
            }
            context["tools"].push_back(std::move(tool));
            tool_tags.push_back(tag("/tools/" + std::to_string(i)));
        }
    }
    // Like every other input string, the schema's strings stay text: a control token's spelling in
    // them does not become that token.
    if (!options.response_format_json.empty()) {
        context["response_format"] = text::parse_exact_json(options.response_format_json);
    }
    std::vector<std::string> control_variables;
    for (const auto& item : special_tokens_.items()) control_variables.push_back(item.key());
    text::TemplateRenderOptions execution{
        .checkpoint        = [&] { check_preparation_control(control, "chat template"); },
        .regions           = regions,
        .control_variables = control_variables};
    if (!options.forced_tool_name.empty()) {
        // The opener of the forced call is appended to the generation prompt, so the turn has to
        // open fresh, with the reasoning block already closed (a thinking prompt ends inside it)
        // and a declared tool to name.
        if (continuation || !options.add_generation_prompt) {
            throw std::invalid_argument("a forced tool call requires a new assistant turn to open");
        }
        if (options.enable_thinking != false) {
            throw std::invalid_argument("a forced tool call cannot start in thinking mode");
        }
        if (options.tool_jsons.empty()) {
            throw std::invalid_argument("a forced tool call requires declared tools");
        }
    }
    // Two probes render the whole conversation again and read only `context`: the history without
    // the generation prompt (where that prompt starts) and, when an assistant message follows the
    // query, the history before a new user turn (whether a next turn keeps it). They run on their
    // own threads beside the main render, under the request's deadline; leaving this function
    // stops a probe still running, one that the layout turned out not to need. A probe that cannot
    // start a thread renders here when it is needed.
    const auto next_turn_context = [&] {
        Json probe = context;
        if (drop_history) {
            for (auto& message : probe["messages"]) { message.erase("reasoning_content"); }
        }
        probe["messages"].push_back({{"role", "user"}, {"content", ""}});
        probe["add_generation_prompt"] = false;
        return probe;
    };
    auto next_turn_options    = execution;
    next_turn_options.regions = {};
    std::atomic<bool> stop_probes{false};
    const PreparationControl probe_control{
        .deadline     = control.deadline,
        .cancellation = CancellationView(
            [&stop_probes] { return stop_probes.load(std::memory_order_relaxed); }),
    };
    const auto start_probe = [&](Json probe, text::TemplateRenderOptions probe_options) {
        probe_options.checkpoint = [&probe_control] {
            check_preparation_control(probe_control, "chat template");
        };
        try {
            return std::async(std::launch::async, [this, probe = std::move(probe),
                                                   probe_options = std::move(probe_options)] {
                return compiled_.render(probe, probe_options);
            });
        } catch (const std::system_error&) { return std::future<text::TemplateOutput>{}; }
    };
    std::future<text::TemplateOutput> history_render, next_turn_render;
    if (!continuation && options.add_generation_prompt) {
        Json probe                     = context;
        probe["add_generation_prompt"] = false;
        history_render                 = start_probe(std::move(probe), execution);
    }
    if (!continuation && assistant_after_query(messages)) {
        next_turn_render = start_probe(next_turn_context(), next_turn_options);
    }

    // Destroyed before the futures, whose destructors wait for their probes.
    const struct StopProbes {
        std::atomic<bool>& stop;

        ~StopProbes() { stop.store(true, std::memory_order_relaxed); }
    } stop_on_exit{stop_probes};
    auto output = compiled_.render(context, execution);
    const bool new_turn = !continuation && options.add_generation_prompt;
    // The conversation without the generation prompt, where a step before the boundaries needed it.
    std::optional<text::TemplateOutput> history;
    if (const ChatRole last = messages.back().role;
        new_turn && last != ChatRole::User && last != ChatRole::Tool) {
        // A template may write no generation prompt behind an answer (Hy4-Flash's) or behind the
        // first instruction (DeepSeek-V4.1's release). The turn opens there as it does behind a
        // user message, unless the template left the answer itself open for the model to continue.
        const auto content = unique_output_region(output, sources.back().tag);
        if (last != ChatRole::Assistant || !content || content->end != output.text.size()) {
            try {
                if (history_render.valid()) {
                    history = history_render.get();
                } else {
                    Json probe                     = context;
                    probe["add_generation_prompt"] = false;
                    history                        = compiled_.render(probe, execution);
                }
                if (history->text == output.text) {
                    output.text +=
                        generation_prompt_after_user(compiled_, context, next_turn_options);
                }
            } catch (const RequestError&) { throw; } catch (const std::invalid_argument&) {
                // The template renders this conversation only with the generation prompt.
            }
        }
    }
    if (developer_role_ == DeveloperRole::OwnThenSystem && !developer_as_system) {
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == ChatRole::Developer && has_text(messages[i]) &&
                !prints_source(output, sources[i].tag)) {
                throw std::invalid_argument("chat template leaves out a developer message");
            }
        }
    }
    auto layout = inspect_prompt_layout(output, media, reasoning_layout_);
    if (continuation) {
        const auto content = unique_output_region(output, sources.back().tag);
        if (!content || layout.messages.empty())
            throw std::invalid_argument(
                "chat template does not expose the final assistant content for continuation");
        const auto& final = layout.messages.back();
        if (final.role != ChatRole::Assistant || content->begin < final.content_begin ||
            content->end > final.content_end) {
            throw std::invalid_argument(
                "chat template cannot continue the final assistant content unambiguously");
        }
        output.text.resize(content->end);
        std::erase_if(output.regions,
                      [&](const auto& region) { return region.begin > output.text.size(); });
        for (auto& region : output.regions) region.end = std::min(region.end, output.text.size());
        std::erase_if(output.literal_spans,
                      [&](auto span) { return span.begin >= output.text.size(); });
        if (!output.literal_spans.empty())
            output.literal_spans.back().end =
                std::min(output.literal_spans.back().end, output.text.size());
        layout = inspect_prompt_layout(output, media, reasoning_layout_);
    }
    RenderedChat result;
    result.starts_in_reasoning = layout.starts_in_reasoning;
    // Inkling decides itself whether to think, at every effort (its effort 0 may still open a
    // thinking block). Flint and Gemma 4 open their reasoning in a new turn while the template
    // has thinking on: Flint's has no switch (thinking off closes an empty block), Gemma's
    // thinks only when asked.
    if (options.tool_call_syntax == ToolCallSyntax::Inkling) {
        result.model_opens_reasoning = true;
    } else if (options.tool_call_syntax == ToolCallSyntax::Mistral5) {
        // A forced call's prompt ends inside the call.
        result.model_opens_reasoning = new_turn && options.forced_tool_name.empty() &&
                                       !options.open_answer;
    } else if (options.tool_call_syntax == ToolCallSyntax::Muse) {
        // A forced call's prompt ends inside the call; thinking off closed an empty reasoning
        // message.
        result.model_opens_reasoning = new_turn && options.forced_tool_name.empty() &&
                                       context.value("enable_thinking", true);
    } else if (options.tool_call_syntax == ToolCallSyntax::Flint) {
        result.model_opens_reasoning = new_turn && context.value("enable_thinking", true);
    } else if (options.tool_call_syntax == ToolCallSyntax::Gemma) {
        result.model_opens_reasoning = new_turn && context.value("enable_thinking", false);
    }
    // The union of the rendered tool-definition regions. A template that folds tools into the
    // system preamble without input provenance leaves this empty; KVMem then falls back to the
    // positional sink.
    if (!tool_tags.empty()) {
        std::optional<text::ByteSpan> tools;
        const auto include_tool = [&](text::ByteSpan bytes) {
            if (!tools) {
                tools = bytes;
            } else {
                tools->begin = std::min(tools->begin, bytes.begin);
                tools->end   = std::max(tools->end, bytes.end);
            }
        };
        for (const auto tag : tool_tags) {
            if (const auto region = unique_output_region(output, tag); region) {
                include_tool(*region);
            }
        }
        result.tools_region = tools;
    }
    result.media_placeholders           = layout.media_placeholders;
    result.rewrite_execution_boundaries = layout.execution_boundaries;
    result.message_boundaries.resize(messages.size() + 1);
    result.cache_boundaries.resize(options.cache_markers.size());

    // Only requested/structural boundaries need proof, independent of history length.
    std::map<std::size_t, std::optional<std::size_t>> prefix_cache;
    auto prefix = [&](std::size_t count) -> std::optional<std::size_t> {
        if (count > messages.size()) return std::nullopt;
        if (const auto it = prefix_cache.find(count); it != prefix_cache.end()) return it->second;
        std::optional<std::size_t> boundary;
        try {
            text::TemplateOutput rendered;
            if (count == messages.size() && (history || history_render.valid())) {
                rendered = history ? std::move(*history) : history_render.get();
            } else {
                Json probe = context;
                probe["messages"].erase(probe["messages"].begin() +
                                            static_cast<std::ptrdiff_t>(context_ends[count]),
                                        probe["messages"].end());
                probe["add_generation_prompt"] = false;
                rendered                       = compiled_.render(probe, execution);
            }
            if (same_prefix(output, rendered, rendered.text.size()))
                boundary = rendered.text.size();
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument&) { /* This subset has no independent serialization. */
        }
        prefix_cache.emplace(count, boundary);
        result.message_boundaries[count] = boundary;
        return boundary;
    };
    // Associate actual input regions with complete ChatML blocks. Several tool results may
    // share one user block; their individual closing tags provide the intermediate boundaries.
    std::vector<std::optional<std::size_t>> message_blocks(messages.size());
    std::vector<std::optional<text::ByteSpan>> content_regions(messages.size());
    std::vector<std::size_t> block_users(layout.messages.size());
    for (std::size_t i = 0; i < sources.size(); ++i) {
        const auto& origin = sources[i];
        std::optional<text::ByteSpan> extent;
        const auto include = [&](text::ByteSpan bytes) {
            if (!extent)
                extent = bytes;
            else {
                extent->begin = std::min(extent->begin, bytes.begin);
                extent->end   = std::max(extent->end, bytes.end);
            }
        };
        for (const auto& region : output.regions) {
            if (region.tag == origin.tag || region.tag == origin.reasoning_tag ||
                std::find(origin.part_tags.begin(), origin.part_tags.end(), region.tag) !=
                    origin.part_tags.end()) {
                include({region.begin, region.end});
            }
        }
        for (const auto index : origin.part_media) {
            if (index) include(layout.media_placeholders[*index].bytes);
        }
        content_regions[i] = extent;
        if (extent) message_blocks[i] = containing_message(layout, *extent);
        if (message_blocks[i]) ++block_users[*message_blocks[i]];
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (real_user(messages[i])) {
            result.first_user_region = content_regions[i];
            break;
        }
    }
    // Tool continuation: score history against the action that opened the tool call,
    // not against the user's original question. Accept both the raw tool-result turn
    // and the follow-up user turn immediately after it.
    const bool tool_continuation =
        (!messages.empty() && messages.back().role == ChatRole::Tool) ||
        (messages.size() >= 2 && messages[messages.size() - 2].role == ChatRole::Tool);
    if (tool_continuation) {
        for (std::size_t i = messages.size(); i > 0; --i) {
            const auto& message = messages[i - 1];
            if (message.role == ChatRole::Assistant && !message.tool_calls.empty()) {
                result.action_region = content_regions[i - 1];
                break;
            }
        }
    }
    for (std::size_t i = messages.size(); i > 0; --i) {
        if (real_user(messages[i - 1])) {
            // Ordinary tool continuation is append + Pressure, even on a cold
            // session. Transport roles, rather than cached Q availability, decide.
            const bool tools = std::any_of(messages.begin() + i, messages.end(),
                [](const auto& message) { return message.role == ChatRole::Tool ||
                    (message.role == ChatRole::User && !real_user(message)); });
            if (!tools) result.memory_query = content_regions[i - 1];
            break;
        }
    }
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (!message_blocks[i]) continue;
        const auto& block = layout.messages[*message_blocks[i]];
        if (block.closed && block_users[*message_blocks[i]] == 1)
            result.message_boundaries[i + 1] = block.end;
        if (messages[i].role == ChatRole::Tool && content_regions[i]) {
            constexpr std::string_view close = "\n</tool_response>";
            const auto pos                   = output.text.find(close, content_regions[i]->end);
            if (pos != std::string::npos && pos + close.size() <= block.content_end) {
                const auto end = pos + close.size();
                const bool sourced =
                    text::overlaps(output.literal_spans, content_regions[i]->end, end);
                if (!sourced)
                    result.message_boundaries[i + 1] =
                        end == block.content_end && block.closed ? block.end : end;
            }
        }
    }
    if (instruction(messages.front().role) && !result.message_boundaries[1]) (void)prefix(1);

    const auto generation_begin = continuation
                                      ? std::optional<std::size_t>(layout.messages.back().begin)
                                  : options.add_generation_prompt ? prefix(messages.size())
                                                                  : std::nullopt;
    if (!options.add_generation_prompt && !continuation)
        result.message_boundaries.back() = output.text.size();
    std::optional<std::size_t> first_tail_assistant;
    if (!continuation) {
        std::optional<std::size_t> query_message;
        for (std::size_t i = messages.size(); i > 0; --i) {
            if (real_user(messages[i - 1])) {
                query_message = i - 1;
                break;
            }
            // Imported history may begin with a tool result after its user turn was removed.
            if (!query_message && messages[i - 1].role == ChatRole::Tool) query_message = i - 1;
        }
        if (query_message && message_blocks[*query_message]) {
            for (std::size_t j = *message_blocks[*query_message] + 1; j < layout.messages.size();
                 ++j) {
                if (layout.messages[j].role == ChatRole::Assistant) {
                    first_tail_assistant = j;
                    break;
                }
            }
        }
    }
    // Select a recovery point from the template's observed serialization. A single ordinary
    // next-turn probe distinguishes retained history from a rewritten open turn, including
    // templates whose defaults or aliases differ from the typed request hint. A history assistant
    // whose turn is still open (Gemma 4's tool calls, answered inside the model's turn) is probed
    // too: where a next turn keeps it, the prompt's end is the checkpoint. The generation prompt's
    // own open turn is not history. This only chooses the checkpoint to retain: subsequent
    // requests still require exact token/state identity.
    bool retain_open_turn = context.value("preserve_thinking", false);
    if (first_tail_assistant &&
        (layout.messages[*first_tail_assistant].closed ||
         layout.messages[*first_tail_assistant].begin <
             generation_begin.value_or(output.text.size()))) {
        try {
            const auto next_turn = next_turn_render.valid()
                                       ? next_turn_render.get()
                                       : compiled_.render(next_turn_context(), next_turn_options);
            const auto history_bytes = generation_begin.value_or(output.text.size());
            retain_open_turn         = same_prefix(next_turn, output, history_bytes);
        } catch (const RequestError&) { throw; } catch (const std::invalid_argument&) {
            retain_open_turn = false;
        }
    }
    if (generation_begin && *generation_begin > 0) {
        result.rewrite_checkpoint = RewriteCheckpointByteSpec{
            .kind   = continuation || retain_open_turn ? RewriteCheckpointKind::ResponseReplay
                                                       : RewriteCheckpointKind::TurnClosure,
            .offset = *generation_begin};
    }
    if (!continuation && !retain_open_turn && first_tail_assistant) {
        const auto begin = layout.messages[*first_tail_assistant].begin;
        if (begin > 0)
            result.rewrite_checkpoint = RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::TurnClosure, .offset = begin};
    }
    for (std::size_t i = 0; i < options.cache_markers.size(); ++i) {
        const auto& marker = options.cache_markers[i];
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count < result.message_boundaries.size()) {
                auto& boundary = result.message_boundaries[marker.after_message_count];
                if (!boundary) boundary = prefix(marker.after_message_count);
                result.cache_boundaries[i] = boundary;
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (instruction(messages.front().role))
                result.cache_boundaries[i] =
                    source_boundary(output, sources.front().tag,
                                    joined_offset(messages.front().parts, sources.front().part_ends,
                                                  marker.leading_instruction_bytes));
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_tool_count && marker.after_tool_count <= tool_tags.size()) {
                if (const auto region =
                        unique_output_region(output, tool_tags[marker.after_tool_count - 1]))
                    result.cache_boundaries[i] = region->end;
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count && marker.after_message_count <= sources.size() &&
                marker.after_message_part_count) {
                const auto& origin = sources[marker.after_message_count - 1];
                const auto part    = marker.after_message_part_count - 1;
                if (part < origin.part_ends.size())
                    result.cache_boundaries[i] =
                        source_boundary(output, origin.tag, origin.part_ends[part]);
                else if (part < origin.part_tags.size()) {
                    // The boundary follows the first `part + 1` parts wherever the template writes
                    // them: Mistral 5 writes one image after only text before that text, as
                    // mistral-common does. A media part ends where its placeholder's part ends.
                    const auto part_end = [&](std::size_t p) -> std::optional<std::size_t> {
                        if (origin.part_tags[p]) {
                            if (const auto region = unique_output_region(output, origin.part_tags[p]))
                                return region->end;
                        } else if (origin.part_media[p]) {
                            return layout.media_placeholders[*origin.part_media[p]].part_end;
                        }
                        return std::nullopt;
                    };
                    if (auto end = part_end(part)) {
                        for (std::size_t p = 0; p < part; ++p) {
                            if (const auto earlier = part_end(p)) end = std::max(*end, *earlier);
                        }
                        result.cache_boundaries[i] = end;
                    }
                }
            }
            break;
        }
    }
    if (options.tool_call_syntax == ToolCallSyntax::Flint && !continuation &&
        options.add_generation_prompt && context.value("enable_thinking", true) == false) {
        // Flint's template has no thinking switch, and the model opens <think> itself when it
        // reasons. Disabled thinking closes an empty reasoning block, GLM's switch for the same
        // role-marker format: after it Flint answers at once.
        output.text.append(kFlintThinkOpen);
        output.text.append(kFlintThinkClose);
    }
    if (options.tool_call_syntax == ToolCallSyntax::Muse && new_turn &&
        options.forced_tool_name.empty() && context.value("enable_thinking", true) == false) {
        // Muse Glimmer's model opens a reasoning message itself. Disabled thinking closes an empty
        // one, and the model writes its next message's recipient after the header it opens.
        output.text.append(" to=self");
        output.text.append(kMuseMessage);
        output.text.append(kMuseEom);
        output.text.append(kMuseStart);
        output.text.append(kMuseAssistant);
    }
    if (options.open_answer && (options.tool_call_syntax == ToolCallSyntax::Inkling ||
                                options.tool_call_syntax == ToolCallSyntax::Mistral5)) {
        if (!new_turn || !options.forced_tool_name.empty()) {
            throw std::invalid_argument("an opened answer requires a new assistant turn without "
                                        "a forced call");
        }
        if (options.tool_call_syntax == ToolCallSyntax::Mistral5) {
            // Low effort still lets the model open a thought. Read labels after its close.
            output.text.append(kMistral5ThinkOpen);
            output.text.append(kMistral5ThinkClose);
        } else {
            // Inkling writes its own block header. Supply the opener for the first text token.
            output.text.append(kInklingHeader);
            output.text.append(kInklingText);
        }
    }
    if (!options.forced_tool_name.empty()) {
        // The syntax's call opens with the function name; everything the model produces after
        // this can only continue that call. The name is caller text, so it is a literal span like
        // any other user-sourced bytes.
        ForcedCallOpener opener = forced_call_opener(options.tool_call_syntax);
        if (options.tool_call_syntax == ToolCallSyntax::Flint ||
            options.tool_call_syntax == ToolCallSyntax::Hy4) {
            const auto contract =
                build_tool_call_output_contract(options.tool_jsons, true, options.forced_tool_name);
            if (forced_call_opens_argument(*contract)) {
                opener.tail =
                    options.tool_call_syntax == ToolCallSyntax::Flint ? kFlintKeyOpen : kHy4KeyOpen;
            }
        }
        output.text.append(opener.head);
        const std::size_t name_begin = output.text.size();
        output.text.append(options.forced_tool_name);
        output.literal_spans.push_back(text::ByteSpan{name_begin, output.text.size()});
        output.text.append(opener.tail);
        if (options.tool_call_syntax == ToolCallSyntax::Muse) {
            // The call message's body opens its ATEM block and the invoke of the same function.
            output.text.append(kMuseMessage);
            output.text.append(kMuseCallsOpen);
            const std::string head = MuseToolCallDecoder::forced_invoke_head(options.forced_tool_name);
            const std::size_t head_begin = output.text.size();
            output.text.append(head);
            const std::size_t invoke_name = head_begin + 1 + kMuseInvokeOpen.size();
            output.literal_spans.push_back(text::ByteSpan{
                invoke_name, invoke_name + muse_escape_attribute(options.forced_tool_name).size()});
        }
    }
    result.text          = std::move(output.text);
    result.literal_spans = std::move(output.literal_spans);
    return result;
}

} // namespace ninfer::models::qwen3_5::frontend
