#pragma once

#include <optional>
#include <string_view>

namespace ninfer::models::qwen3_5::frontend {

// A chat template that is part of the binary.
struct MaintainedTemplate {
    std::string_view release; // the models it is written for
    std::string_view name;    // its file
    std::string_view source;
    // The stored text is an earlier state of this one, which renders everything in its place;
    // otherwise this text renders only the conversations that the stored one refuses.
    bool replaces = false;
};

// The maintained text for a stored one, which is recognized byte for byte; none for any other text.
//
// The DeepSeek-V4.1 converter stores NInfer's transcription of the release's encoder
// (tools/convert/templates/deepseek_v41). An artifact that stores an earlier state of it renders
// with the current one.
//
// Qwen's official texts have a counterpart in tools/chat_templates. An official text raises at a
// system message after the first message and at tool results whose user message is gone; the
// maintained text renders both. Where the two texts render the same conversation, they write the
// same prompt but for two cases: an assistant prefill, which the official text puts behind an empty
// reasoning block, and tool results in front of a conversation, whose user header the official text
// leaves out.
[[nodiscard]] std::optional<MaintainedTemplate> maintained_template(std::string_view stored);

} // namespace ninfer::models::qwen3_5::frontend
