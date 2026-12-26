#pragma once

#include "serve/request.h"
#include "serve/request_json.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

[[noreturn]] void bad_request(std::string message, std::string param = {}, std::string code = {});

// Refuses JSON text that nests more arrays and objects than text::kMaxJsonNesting.
void refuse_deep_json(std::string_view json, const std::string& what, const std::string& param);

// Refuses an image detail outside auto, low and high (`field`, under request parameter `param`)
// with image_detail_not_supported, unless the server reads such values as auto
// (--lenient-image-detail).
void settle_image_details(std::vector<ChatTurn>& turns, const RequestLimits& limits,
                          const std::string& param, const std::string& field);

std::optional<int> optional_int(const RequestJson& object, const char* key);
std::optional<double> optional_number(const RequestJson& object, const char* key);
bool optional_bool(const RequestJson& object, const char* key, bool fallback);

// The NInfer `graft` extension field: a graft name, "" for explicitly none, or absent/null (nullopt)
// to take the server's default graft. Whether the name is loaded is checked against the server's
// grafts during translation.
std::optional<std::string> parse_graft_field(const RequestJson& body);

// llama.cpp's `lora` field: [{"id": N, "scale": S}, ...], each loaded adapter listed running at
// its scale and every other at zero; absent or null (nullopt) runs each at the server's scale.
// Whether each id is loaded is checked during translation.
std::optional<std::vector<ninfer::LoraScale>> parse_lora_field(const RequestJson& body);

// vLLM's `bad_words`: an array of strings the generated text never contains (absent, null or empty
// is none). Each is checked and normalized by text::normalize_bad_words(); a malformed field fails
// with invalid_bad_words.
std::vector<std::string> parse_bad_words_field(const RequestJson& body);

// NInfer's `banned_scripts`: an array of Unicode script names whose letters the generated text
// never contains, normalized by text::normalize_banned_scripts(); absent or null (nullopt) takes
// the server's --banned-scripts, and an empty array bans none. A malformed field fails with
// invalid_banned_scripts.
std::optional<std::vector<std::string>> parse_banned_scripts_field(const RequestJson& body);

// The NInfer `thinking_budget` extension field: a positive cap on model-origin thinking tokens for
// this request, or absent/null (nullopt) to take the server default. Ignored when the request does
// not think. Anthropic Messages carries the same cap as `thinking.budget_tokens`.
std::optional<std::uint32_t> parse_thinking_budget_field(const RequestJson& body);

[[nodiscard]] bool valid_tool_name(std::string_view name, std::size_t maximum_length) noexcept;

// An optional `post_thinking` object: temperature, top_p, top_k, min_p, presence_penalty,
// frequency_penalty and seed, applied from the token after the reasoning block closes. Absent or
// null is nullopt; an empty object selects the post-thinking preset.
[[nodiscard]] std::optional<SamplingParams> parse_post_thinking(const RequestJson& body);

// Name of a JSON value's type for error messages ("string", "array", ...).
[[nodiscard]] const char* request_json_type_name(const RequestJson& value) noexcept;

// ASCII-safe, bounded preview of a client-supplied value for error messages. Every byte outside
// printable ASCII is escaped as \xNN, so the result can be embedded in the JSON error body and in
// logs without control characters or invalid UTF-8.
[[nodiscard]] std::string ascii_preview(std::string_view value, std::size_t limit = 64);

} // namespace ninfer::serve
