#pragma once

// Tencent Hy4-Flash's output dialect in the shared frontend:
// - Reasoning: prompt opens `<think:opensource>` (unless `reasoning_effort == 'no_think'`, where
//   the prompt writes `<think:opensource></think:opensource>`), and the model closes reasoning with
//   the single token `</think:opensource>`.
// - Tool calls: wrapped in `<tool_calls:opensource>...</tool_calls:opensource>`, each call as
//   `<tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource>`.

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

// Parse one or more `<tool_call:opensource>...</tool_call:opensource>` inside a calls block.
[[nodiscard]] bool parse_hy4_calls(std::string_view region, const ToolCallOutputContract& contract,
                                   std::vector<GeneratedToolCall>& out,
                                   ToolCallParseDiagnostics& diagnostics);

// The calls block a structured final response may give instead (an XGrammar structural tag), or the
// rest of the block a forced call opened. Each declared parameter appears at most once, in
// declaration order, with its value as text. Hy4's markup has no form for strict arguments here.
[[nodiscard]] std::string hy4_structured_tool_call_format(const ToolCallOutputContract& contract);

class Hy4ToolCallDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit Hy4ToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract);

    [[nodiscard]] std::string feed(std::string_view text);
    [[nodiscard]] Terminal finish();

private:
    std::shared_ptr<const ToolCallOutputContract> contract_;
    std::string pending_;
    std::string region_;
    std::size_t seeded_bytes_ = 0;
    bool in_block_            = false;
    std::vector<GeneratedToolCall> calls_;
    ToolCallParseDiagnostics diagnostics_;
};

} // namespace ninfer::models::qwen3_5::frontend
