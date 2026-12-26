#pragma once

#include "models/qwen3_5/frontend/tokenizer.h"
#include "text/jinja.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "ninfer/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";

// How a Qwen-dialect template writes an assistant turn's reasoning block: Qwen3.5's spaced
// `<think>\n` ... `\n</think>\n\n` before the answer, or Qwen4's compact `<think>` ... `</think>`
// with the answer right after the close. A template is compact when its generation prompt with
// thinking off ends with `<think></think>`.
enum class ReasoningLayout : std::uint8_t {
    Spaced,
    Compact,
};

// The bytes that open the reasoning block and end it before the answer, in `layout`.
[[nodiscard]] constexpr std::string_view reasoning_open(ReasoningLayout layout) noexcept {
    return layout == ReasoningLayout::Compact ? std::string_view("<think>")
                                              : std::string_view("<think>\n");
}

[[nodiscard]] constexpr std::string_view reasoning_close(ReasoningLayout layout) noexcept {
    return layout == ReasoningLayout::Compact ? std::string_view("</think>")
                                              : kCanonicalReasoningCloseSerialization;
}

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct MediaPlaceholderByteSpec {
    text::ByteSpan bytes;
    Modality modality      = Modality::Image;
    std::size_t item_index = 0;
    // Where the media part's rendered bytes end: after Qwen's <|vision_end|>, which closes the
    // part behind its pad, and at the placeholder's end in templates that write it alone.
    std::size_t part_end = 0;
};

struct MediaTokenRunByteSpec {
    text::ByteSpan bytes;
    Modality modality       = Modality::Image;
    std::size_t item_index  = 0;
    std::size_t frame_index = 0;
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
    ImageDetail image_detail              = ImageDetail::Auto;
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;
    // MessagePart::continues_previous.
    bool continues_previous = false;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
};

// The syntax a model writes its tool calls in, which decides how a forced call is opened.
enum class ToolCallSyntax : std::uint8_t {
    Qwen,     // <tool_call>\n<function=NAME>\n ...
    Gemma,    // <|tool_call>call:NAME{ ...
    Mistral5, // Tekken v15 model settings and reasoning
    Flint,    // <tool_call>NAME<arg_key> ...
    DeepSeek, // \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n ...
    Inkling,  // <|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}
    Hy4,      // <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource> ...
    Muse,     // <|start|>assistant to=NAME<|message|><atem:function_calls>\n<atem:invoke name= ...
};

struct ChatRenderOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    // Internal renderer control used by frontend qualification. Product PromptInput always
    // selects either a new assistant turn or continuation of the final assistant.
    bool add_generation_prompt = true;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    // The template's `response_format`, an OpenAI response format object; empty for none.
    std::string response_format_json;
    // Function whose call the generation prompt opens; the opener is written in `tool_call_syntax`.
    std::string forced_tool_name;
    // PromptOptions::open_answer: place the read at the first answer token.
    bool open_answer                = false;
    ToolCallSyntax tool_call_syntax = ToolCallSyntax::Qwen;
    std::vector<PromptCacheMarker> cache_markers;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::size_t offset         = 0;
};

struct RenderedChat {
    std::string text;
    std::vector<text::ByteSpan> literal_spans;
    // Actual last user content provenance from Jinja input regions, not text search.
    std::optional<text::ByteSpan> memory_query;
    // First real user content and the union of the declared tool definitions. KVMem uses these
    // to keep the task brief and the tool schema resident across reselects.
    std::optional<text::ByteSpan> first_user_region;
    std::optional<text::ByteSpan> tools_region;
    // Tool-call arguments of the last assistant message, set only when this request is a tool
    // continuation (the final message is a tool result). KVMem scores history against the
    // action that triggered the tool, not against the user's original question.
    std::optional<text::ByteSpan> action_region;

    bool starts_in_reasoning = false;
    // PromptSummary::model_opens_reasoning: the model opens its reasoning itself after this prompt.
    bool model_opens_reasoning = false;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<MediaTokenRunByteSpec> media_token_runs;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> rewrite_execution_boundaries;
    // Index n is the exact byte frontier after serializing the first n input messages. A missing
    // value means the template has no independent boundary there (for example, before a leading
    // instruction message folded into the system preamble).
    std::vector<std::optional<std::size_t>> message_boundaries;
    // One rendered byte boundary per requested cache marker.
    std::vector<std::optional<std::size_t>> cache_boundaries;
};

class CompiledChatTemplate {
public:
    // How the template expects disabled thinking to be named in `reasoning_effort`: "none"
    // (Inkling, Qwen3.8), "off" (Qwen4), "no_think" (Hy4-Flash), or omitted.
    enum class DisableEffort : std::uint8_t { None, Off, NoThink, Omit };

    // The role a developer message reaches the template with: its own, a system message's, or its
    // own unless the render leaves the message out. A render that raises on the message's own role
    // is repeated with the system one.
    enum class DeveloperRole : std::uint8_t { Own, System, OwnThenSystem };

    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string source_name = "chat_template.jinja",
            nlohmann::ordered_json special_tokens = nlohmann::ordered_json::object());
    // Renders with `fallback` the conversations that this text refuses, those with a system or
    // developer message after the first message among them. The turns of one conversation may then
    // come from either text, so the two have to write the same bytes for the same messages.
    void set_fallback(CompiledChatTemplate fallback);
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      ChatRenderOptions options         = {},
                                      const PreparationControl& control = {}) const;
    [[nodiscard]] ReasoningLayout reasoning_layout() const noexcept { return reasoning_layout_; }

private:
    CompiledChatTemplate(text::JinjaTemplate compiled, nlohmann::ordered_json special_tokens)
        : compiled_(std::move(compiled)), special_tokens_(std::move(special_tokens)) {}

    [[nodiscard]] RenderedChat render_as(const std::vector<ChatMessage>& messages,
                                         const ChatRenderOptions& options,
                                         const PreparationControl& control,
                                         bool developer_as_system) const;

    text::JinjaTemplate compiled_;
    nlohmann::ordered_json special_tokens_;
    // One bit per thinking effort, minimal through max, that the template renders without
    // raising, found by rendering each once at resolve. A rejected effort renders as the nearest
    // accepted one. Every bit is set until probing ends and whenever the probe cannot render.
    std::uint8_t accepted_efforts_ = 0x3f;
    DisableEffort disable_effort_ = DisableEffort::None;
    // Found by rendering a developer message first and after an answer at resolve.
    DeveloperRole developer_role_ = DeveloperRole::Own;
    // Found by rendering a one-message generation prompt with thinking off at resolve; spaced
    // when the probe cannot render.
    ReasoningLayout reasoning_layout_ = ReasoningLayout::Spaced;
    std::shared_ptr<const CompiledChatTemplate> fallback_;
};

} // namespace ninfer::models::qwen3_5::frontend
