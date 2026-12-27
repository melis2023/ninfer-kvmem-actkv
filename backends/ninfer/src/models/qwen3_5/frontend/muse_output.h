#pragma once

// Muse Glimmer's output markup in the shared frontend. An assistant turn is a list of messages,
// each `<|start|>assistant to=RECIPIENT<|message|>BODY` ended by `<|eom|>` (another message
// follows) or `<|eot|>` (the turn's end): recipient `self` is reasoning, `user` and `commentary`
// content, any other a call of that function, whose body is ATEM markup:
//
//   <atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="KEY">VALUE</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
//
// The generation prompt ends with `<|start|>assistant`, so the model writes its first message's
// recipient itself and decides whether it reasons. <|start|>, <|message|>, <|eom|> and <|eot|> are
// special tokens; the headers and the ATEM markup are text. Values are untyped: strings as they
// are, other values as JSON, read by the parameter's declared types.

#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "ninfer/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

class Tokenizer;
enum class CallBlockState : std::uint8_t;

inline constexpr std::string_view kMuseStart          = "<|start|>";
inline constexpr std::string_view kMuseMessage        = "<|message|>";
inline constexpr std::string_view kMuseEom            = "<|eom|>";
inline constexpr std::string_view kMuseEot            = "<|eot|>";
inline constexpr std::string_view kMuseAssistant      = "assistant";
inline constexpr std::string_view kMuseCallsOpen      = "<atem:function_calls>";
inline constexpr std::string_view kMuseCallsClose     = "</atem:function_calls>";
// The same without the colon, a slip of the model.
inline constexpr std::string_view kMuseCallsOpenSlip  = "<atemfunction_calls>";
inline constexpr std::string_view kMuseCallsCloseSlip = "</atemfunction_calls>";
inline constexpr std::string_view kMuseInvokeOpen     = "<atem:invoke name=\"";
inline constexpr std::string_view kMuseInvokeClose    = "</atem:invoke>";
inline constexpr std::string_view kMuseParameterOpen  = "<atem:parameter name=\"";
inline constexpr std::string_view kMuseParameterClose = "</atem:parameter>";
// The header the model writes before its response, after `<|start|>assistant`.
inline constexpr std::string_view kMuseResponseHeader = " to=user<|message|>";

// The message markers, single tokens of Muse Glimmer's vocabulary; -1 where the vocabulary lacks
// one.
struct MuseMarkers {
    std::int32_t start   = -1;
    std::int32_t message = -1;
    std::int32_t eom     = -1;
    std::int32_t eot     = -1;
    // The last token of the canonical ` to=self` header, which an early-closed response bans so it
    // cannot open another reasoning message; -1 when that header has no token of its own.
    std::int32_t self_recipient = -1;

    [[nodiscard]] static MuseMarkers from(const Tokenizer& tokenizer);
    [[nodiscard]] bool complete() const noexcept;
    [[nodiscard]] bool markup(std::int32_t token) const noexcept;
};

// What the message being read is: none, a header still naming its recipient, reasoning, content,
// or a call.
enum class MuseBlock : std::uint8_t { None, Header, Reasoning, Content, Call };

// The recipient a header names (`assistant to=self` names `self`), or empty when it names none.
[[nodiscard]] std::string_view muse_recipient(std::string_view header) noexcept;

// The block a header's recipient opens.
[[nodiscard]] MuseBlock muse_block_for(std::string_view recipient) noexcept;

// Whether `text`, written after a message's end without the `<|start|>` that opens the next one,
// may still become its header: `assistant` and ` to=RECIPIENT`, either or both, or their beginning.
[[nodiscard]] bool muse_header_begins(std::string_view text) noexcept;

// The ATEM markup of the call that an empty message to `recipient` stands for, how the model often
// calls a function without arguments; empty when no such function is declared or it requires a
// parameter.
[[nodiscard]] std::string muse_empty_call(std::string_view recipient,
                                          const ToolCallOutputContract& contract);

// `value` with the template's attribute escapes (&amp; &quot; &#39; &lt; &gt;) undone.
[[nodiscard]] std::string muse_unescape_attribute(std::string_view value);

// `value` escaped as the template escapes an attribute: & " ' < > as &amp; &quot; &#39; &lt; &gt;.
[[nodiscard]] std::string muse_escape_attribute(std::string_view value);

// The calls of one `<atem:function_calls>` block's body (what lies between its tags): each invoke's
// name and parameters, the values read by the declared parameters' types. Malformed when the body
// is anything else; `forced` names the function the prompt opened, which the first invoke has to
// name. An invoke that has every parameter that its function requires may lack its closing tag
// (ends_without_tag), and a tag the colon of its name (`</atemparameter>`), slips of the model.
// `cut_from`: read_call_block.
[[nodiscard]] CallBlockState parse_muse_calls(std::string_view body, std::string_view forced,
                                              const ToolCallOutputContract& contract,
                                              CallReading reading,
                                              std::vector<GeneratedToolCall>& out,
                                              ToolCallParseDiagnostics& diagnostics,
                                              std::size_t* cut_from = nullptr);

// Grammars of Muse Glimmer's calls, XGrammar structural-tag formats over the turn's text, its
// message markers included. Every `<atem:function_calls>` block that opens a message holds invokes
// of declared tools, each parameter written as the chat template writes it; a strict tool's
// parameters follow its JSON Schema (XGrammar's muse_atem_xml style). Other text (headers,
// reasoning and content, also a tag quoted in them) is free. A forced call starts the format inside
// its invoke, after the head the prompt ends with. A strict tool's schema that strict arguments
// cannot honor throws std::invalid_argument.
//
// A response without a structured final format: the turn's messages, calls as above.
[[nodiscard]] std::string muse_tool_call_text_format(const ToolCallOutputContract& contract);
// A structured final response beside tools, as the envelope's reasoning format: the messages before
// the response's header (kMuseResponseHeader), calls as above.
[[nodiscard]] std::string muse_messages_before_response_format(const ToolCallOutputContract& contract);
// A structured final response beside tools, as the envelope's response alternative: a turn of
// messages without the response's header and with at least one call.
[[nodiscard]] std::string muse_calls_turn_format(const ToolCallOutputContract& contract);

// Pulls Muse Glimmer's ATEM calls out of the content stream, in which the output session writes a
// call message's body: text outside `<atem:function_calls>` blocks is published as it arrives (a
// possible opener's prefix is held back), each complete block becomes structured calls, and an
// unterminated or unreadable block returns to content at the end.
//
// A forced call is one the prompt already opened: it ends with
// `<|start|>assistant to=NAME<|message|><atem:function_calls>\n<atem:invoke name="NAME">\n`, so
// generation resumes in the invoke and the decoder starts in that block. A failed forced call
// returns only the model's bytes.
class MuseToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit MuseToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    // The tool the current call message addresses (`to=NAME` in its header); a broken invoke
    // opener that lacks its name takes this one.
    void set_recipient(std::string_view recipient);

    [[nodiscard]] std::string feed(std::string_view text);

    // A message ended or another began: a call that is still open ended with it. Returns its text
    // when it could not be read.
    [[nodiscard]] std::string begin_message();
    // `ended_by_model`: the turn ended with the model's own stop token, not at a limit or one of
    // the caller's stop tokens or strings, which may have cut a value.
    [[nodiscard]] Terminal finish(bool ended_by_model);

    // The bytes a forced call's prompt ends with after `<atem:function_calls>`.
    [[nodiscard]] static std::string forced_invoke_head(std::string_view name);

private:
    // Reads `body` as a block's calls into calls_.
    [[nodiscard]] CallBlockState read_block(std::string_view body, CallReading reading,
                                            std::size_t* cut_from = nullptr);
    // The turn or the message ended inside a call: reads it, or adds its text to `content`.
    void end_call(bool ended_by_model, std::string& content);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string recipient_;
    CallText text_;
    std::string pending_;
    std::string region_;
    // Bytes of region_ that came from the prompt's forced opener rather than from the model.
    std::size_t seeded_bytes_ = 0;
    bool in_call_             = false;
    // Whether region_ holds a closing marker that a value still open may quote, and how the calls
    // are read: at the turn's end once more with fewer quotes, where that proved wrong.
    bool holds_close_    = false;
    ValueReading values_ = ValueReading::Json;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

} // namespace ninfer::models::qwen3_5::frontend
