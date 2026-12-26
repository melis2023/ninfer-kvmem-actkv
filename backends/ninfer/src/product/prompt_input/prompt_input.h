#pragma once

#include "ninfer/request.h"

#include <filesystem>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] PromptInput prompt_from_text(std::string text, std::optional<bool> enable_thinking);

// The conversation of a messages file (docs/cli.md#structured-messages), in the file's order except
// that the results of parallel tool calls take the order of the calls, as on the HTTP endpoints.
[[nodiscard]] PromptInput prompt_from_messages(const std::filesystem::path& path,
                                               std::optional<bool> enable_thinking,
                                               bool vision_enabled);
[[nodiscard]] PromptInput prompt_from_messages_json(std::string_view json,
                                                    std::optional<bool> enable_thinking,
                                                    bool vision_enabled);

// Make the requested final-response contract visible to the model before preparation.
// Grammar enforcement remains an execution responsibility.
void apply_structured_output_instruction(PromptInput& input,
                                         const StructuredOutputOptions& options);

// Give the chat template a requested JSON object or JSON Schema format, which Mistral 5 writes into
// its model settings as mistral-common does. The other formats have no template form.
void apply_response_format(PromptInput& input, const StructuredOutputOptions& options);

} // namespace ninfer::product
