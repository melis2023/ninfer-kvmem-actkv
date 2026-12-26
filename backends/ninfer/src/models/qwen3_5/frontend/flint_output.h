#pragma once

// Flint's output markup in the shared frontend: a reasoning block `<think> ... </think>` that the
// model opens itself when it decides to reason (its chat template has no thinking switch), and
// GLM-4.7 tool calls `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...
// </tool_call>`, whose values are text: a string as it is, anything else as its JSON.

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

// The reasoning markers and the call opener, single tokens of Flint's vocabulary; -1 where the
// vocabulary lacks one.
struct FlintMarkers {
    std::int32_t think_open  = -1; // <think>
    std::int32_t think_close = -1; // </think>
    std::int32_t call_open   = -1; // <tool_call>

    [[nodiscard]] static FlintMarkers from(const Tokenizer& tokenizer);
};

inline constexpr std::string_view kFlintThinkOpen  = "<think>";
inline constexpr std::string_view kFlintThinkClose = "</think>";
inline constexpr std::string_view kFlintCallOpen   = "<tool_call>";
inline constexpr std::string_view kFlintCallClose  = "</tool_call>";
inline constexpr std::string_view kFlintKeyOpen    = "<arg_key>";
inline constexpr std::string_view kFlintKeyClose   = "</arg_key>";
inline constexpr std::string_view kFlintValueOpen  = "<arg_value>";
inline constexpr std::string_view kFlintValueClose = "</arg_value>";

// Pulls Flint tool calls out of the content stream: text outside calls is published as it arrives
// (a possible opener's prefix is held back), each complete call becomes a structured call whose
// arguments the request's declared parameter types read (as Qwen's untyped arguments are read).
// An unterminated or unreadable call returns to content at the end.
//
// A forced call is one the prompt already opened: it ends with `<tool_call>NAME`, and with
// `<arg_key>` after it for a function that requires a parameter, so generation resumes there and
// the decoder starts in that call. The model never emits those bytes, so they join the call but
// never the content a failed call returns. A call whose name the model continued into another one
// is a failed call.
class FlintToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit FlintToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    [[nodiscard]] std::string feed(std::string_view text);
    // `ended_by_model`: the turn ended with the model's own stop token, not at a limit or one of
    // the caller's stop tokens or strings, which may have cut a value.
    [[nodiscard]] Terminal finish(bool ended_by_model);

private:
    // The function of the call being read when the prompt opened it, else empty.
    [[nodiscard]] std::string_view forced_name() const noexcept;
    // Reads region_ into calls_.
    [[nodiscard]] CallBlockState read_region(CallReading reading);

    std::shared_ptr<const ToolCallOutputContract> contract_;
    CallText text_;
    std::string pending_;
    std::string region_;
    // Bytes at the head of region_ that came from the prompt rather than from the model; non-zero
    // only while the region being read is the forced call.
    std::size_t seeded_bytes_ = 0;
    bool in_call_             = false;
    // Whether region_ holds a closing marker that a value still open may quote, and how the calls
    // are read: at the turn's end once more with fewer quotes, where that proved wrong.
    bool holds_close_    = false;
    ValueReading values_ = ValueReading::Json;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

// `NAME<arg_key>...` (the text between the call markers) as a structured call, appended to `out`;
// malformed when unreadable, or when `forced` (empty for none) is another function. A call that has
// every argument that its function requires may lack its closing marker before the next call's
// opener (ends_without_tag), which `region` then holds; `out` gets each of them, or none.
[[nodiscard]] CallBlockState parse_flint_calls(std::string_view region, std::string_view forced,
                                               const ToolCallOutputContract& contract,
                                               CallReading reading,
                                               std::vector<GeneratedToolCall>& out,
                                               ToolCallParseDiagnostics& diagnostics);

} // namespace ninfer::models::qwen3_5::frontend
