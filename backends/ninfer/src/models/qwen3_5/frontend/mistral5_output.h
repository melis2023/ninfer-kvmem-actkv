#pragma once

// Mistral 5's output markup in the shared frontend (Tekken v15): a reasoning block
// `[THINK] ... [/THINK]` that the model opens itself, and tool calls `[TOOL_CALLS]NAME[ARGS]{...}`
// after the answer's text, each call with its own opener and its arguments as one JSON object.
// Nothing closes a call: its object ends it, and the calls run to the end of the turn. The markers
// are control tokens of the vocabulary. v11's `NAME[CALL_ID]ID[ARGS]` is read as the same call.

#include "ninfer/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

class Tokenizer;
struct ToolCallOutputContract;

// The control tokens of Mistral 5's output markup; -1 where the vocabulary lacks one.
struct Mistral5Markers {
    std::int32_t think_open  = -1; // [THINK]
    std::int32_t think_close = -1; // [/THINK]
    std::int32_t call_open   = -1; // [TOOL_CALLS]
    std::int32_t arguments   = -1; // [ARGS]
    std::int32_t call_id     = -1; // [CALL_ID]

    [[nodiscard]] static Mistral5Markers from(const Tokenizer& tokenizer);
    // Whether `token` is markup of a call: the opener, [ARGS] or [CALL_ID].
    [[nodiscard]] bool call_markup(std::int32_t token) const noexcept;
};

inline constexpr std::string_view kMistral5ThinkOpen  = "[THINK]";
inline constexpr std::string_view kMistral5ThinkClose = "[/THINK]";
inline constexpr std::string_view kMistral5CallOpen   = "[TOOL_CALLS]";
inline constexpr std::string_view kMistral5Arguments  = "[ARGS]";
inline constexpr std::string_view kMistral5CallId     = "[CALL_ID]";

// Pulls Mistral 5 tool calls out of the content stream. Text before the first call is published
// as it arrives (a possible opener's prefix is held back). A call is complete when its JSON object
// closes, and becomes a structured call; text after a call that opens no further call is the model
// predicting a tool result, and is dropped. A call whose arguments are not one JSON object, or that
// the turn cuts off, returns to content.
//
// A forced call is one the prompt already opened: it ends with `[TOOL_CALLS]NAME[ARGS]`, so
// generation resumes in its arguments. The model never emits those bytes, so they never join the
// content a failed call returns.
class Mistral5ToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit Mistral5ToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    [[nodiscard]] std::string feed(std::string_view text);
    [[nodiscard]] Terminal finish();

private:
    enum class Mode : std::uint8_t { Text, Name, CallId, Arguments, BetweenCalls };

    // The call read so far goes back to content as the model wrote it; the decoder reads text
    // again.
    void fail_call(std::string& published);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    Mode mode_ = Mode::Text;
    std::string pending_;
    // The current call's bytes after its opener, as the model wrote them; a forced call's start
    // came from the prompt and is not here.
    std::string region_;
    bool forced_ = false;
    std::string name_;
    std::string arguments_;
    // The arguments' JSON scan: the object's nesting depth (0 before its `{`), and string state.
    std::uint32_t depth_ = 0;
    bool in_string_      = false;
    bool escaped_        = false;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

// XGrammar structural-tag formats for Mistral 5's calls, after mistral-common's v15 grammar. A call
// is `[TOOL_CALLS]NAME[ARGS]` for a declared tool and an object under its parameters' JSON Schema
// when the tool is strict, any object otherwise.
//
// The turn without a structured final format: an optional reasoning block that opens no call, text,
// then any calls with nothing between or after them. Where the prompt opened a forced call, the
// rest of that call and any further calls.
[[nodiscard]] std::string mistral5_tool_call_text_format(const ToolCallOutputContract& contract);
// In place of a structured final response: one call or more, or the rest of the forced call and any
// further calls.
[[nodiscard]] std::string
mistral5_structured_tool_call_format(const ToolCallOutputContract& contract);

} // namespace ninfer::models::qwen3_5::frontend
