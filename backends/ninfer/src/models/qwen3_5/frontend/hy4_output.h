#pragma once

// Tencent Hy4-Flash's output dialect in the shared frontend:
// - Reasoning: prompt opens `<think:opensource>` (unless `reasoning_effort == 'no_think'`, where
//   the prompt writes `<think:opensource></think:opensource>`), and the model closes reasoning with
//   the single token `</think:opensource>`.
// - Tool calls: wrapped in `<tool_calls:opensource>...</tool_calls:opensource>`, each call as
//   `<tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource>`.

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

inline constexpr std::string_view kHy4ThinkOpen  = "<think:opensource>";
inline constexpr std::string_view kHy4ThinkClose = "</think:opensource>";
inline constexpr std::string_view kHy4CallsOpen  = "<tool_calls:opensource>";
inline constexpr std::string_view kHy4CallsClose = "</tool_calls:opensource>";
inline constexpr std::string_view kHy4CallOpen   = "<tool_call:opensource>";
inline constexpr std::string_view kHy4CallClose  = "</tool_call:opensource>";
inline constexpr std::string_view kHy4KeyOpen    = "<arg_key:opensource>";
inline constexpr std::string_view kHy4KeyClose   = "</arg_key:opensource>";
inline constexpr std::string_view kHy4ValueOpen  = "<arg_value:opensource>";
inline constexpr std::string_view kHy4ValueClose = "</arg_value:opensource>";

struct Hy4Markers {
    std::int32_t think_open  = -1;
    std::int32_t think_close = -1;
    std::int32_t calls_open  = -1;

    [[nodiscard]] static Hy4Markers from(const Tokenizer& tokenizer);
};

// Parse one or more `<tool_call:opensource>...</tool_call:opensource>` inside a calls block;
// malformed when unreadable, or when `forced` (empty for none) is not the first call's function.
// A call that has every argument that its function requires may lack its closing tag
// (ends_without_tag). `cut_from`: read_call_block.
[[nodiscard]] CallBlockState parse_hy4_calls(std::string_view region, std::string_view forced,
                                             const ToolCallOutputContract& contract,
                                             CallReading reading,
                                             std::vector<GeneratedToolCall>& out,
                                             ToolCallParseDiagnostics& diagnostics,
                                             std::size_t* cut_from = nullptr);

// The calls block a structured final response may give instead (an XGrammar structural tag), or the
// rest of the block a forced call opened, from its name or its first argument's key on. Each
// declared parameter appears at most once, in declaration order, with its value as text. Hy4's
// markup has no form for strict arguments here.
[[nodiscard]] std::string hy4_structured_tool_call_format(const ToolCallOutputContract& contract);

// Pulls Hy4's calls blocks out of the content stream, as FlintToolCallDecoder does Flint's calls: a
// forced call's prompt ends with its name, and with `<arg_key:opensource>` after it for a function
// that requires a parameter.
class Hy4ToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit Hy4ToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    [[nodiscard]] std::string feed(std::string_view text);
    // `ended_by_model`: the turn ended with the model's own stop token, not at a limit or one of
    // the caller's stop tokens or strings, which may have cut a value.
    [[nodiscard]] Terminal finish(bool ended_by_model);

private:
    // The function of the block's first call when the prompt opened it, else empty.
    [[nodiscard]] std::string_view forced_name() const noexcept;
    // Reads `region` as a block's calls into calls_.
    [[nodiscard]] CallBlockState read_region(std::string_view region, CallReading reading,
                                             std::size_t* cut_from = nullptr);
    // Whether the turn ended inside a forced call that lacks no more than its closing tag.
    [[nodiscard]] bool forced_call_lacks_close() const noexcept;

    std::shared_ptr<const ToolCallOutputContract> contract_;
    CallText text_;
    std::string pending_;
    std::string region_;
    std::size_t seeded_bytes_ = 0;
    bool in_block_            = false;
    // Whether region_ holds a closing marker that a value still open may quote, and how the calls
    // are read: at the turn's end once more with fewer quotes, where that proved wrong.
    bool holds_close_    = false;
    ValueReading values_ = ValueReading::Json;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

} // namespace ninfer::models::qwen3_5::frontend
