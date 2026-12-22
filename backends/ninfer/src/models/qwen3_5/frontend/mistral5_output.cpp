#include "models/qwen3_5/frontend/mistral5_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 && tokenizer.is_special_token(ids.front()) ? ids.front() : -1;
}

// The length of the longest suffix of `text` that begins `marker` (shorter than the marker).
std::size_t partial_suffix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

constexpr bool is_space(char byte) noexcept {
    return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r';
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && is_space(text.front())) { text.remove_prefix(1); }
    while (!text.empty() && is_space(text.back())) { text.remove_suffix(1); }
    return text;
}

Json literal(std::string_view text) {
    return Json{{"type", "const_string"}, {"value", std::string(text)}};
}

// A call's arguments: an object under the parameters' JSON Schema when the tool is strict, any
// object otherwise.
Json call_arguments(const ToolCallOutputContract::Tool& tool) {
    return Json{{"type", "json_schema"},
                {"json_schema", tool.strict ? Json::parse(strict_tool_parameters_schema(tool))
                                            : Json{{"type", "object"}}}};
}

std::string call_head(const ToolCallOutputContract::Tool& tool) {
    return std::string(kMistral5CallOpen) + tool.name + std::string(kMistral5Arguments);
}

// One call to any declared tool, from its opener on.
Json any_call(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { throw std::invalid_argument("no tools are declared"); }
    Json::array_t calls;
    for (const auto& tool : contract.tools) {
        calls.push_back(
            Json{{"type", "sequence"},
                 {"elements", Json::array({literal(call_head(tool)), call_arguments(tool)})}});
    }
    return Json{{"type", "or"}, {"elements", std::move(calls)}};
}

// The rest of the call the prompt opened (its arguments), then any further calls.
Json forced_calls(const ToolCallOutputContract& contract) {
    return Json{
        {"type", "sequence"},
        {"elements", Json::array({call_arguments(forced_tool(contract)),
                                  Json{{"type", "star"}, {"content", any_call(contract)}}})}};
}

} // namespace

Mistral5Markers Mistral5Markers::from(const Tokenizer& tokenizer) {
    Mistral5Markers out;
    out.think_open  = single_token(tokenizer, kMistral5ThinkOpen);
    out.think_close = single_token(tokenizer, kMistral5ThinkClose);
    out.call_open   = single_token(tokenizer, kMistral5CallOpen);
    out.arguments   = single_token(tokenizer, kMistral5Arguments);
    out.call_id     = single_token(tokenizer, kMistral5CallId);
    return out;
}

bool Mistral5Markers::call_markup(std::int32_t token) const noexcept {
    return token >= 0 && (token == call_open || token == arguments || token == call_id);
}

Mistral5ToolCallDecoder::Mistral5ToolCallDecoder(
    std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The generation prompt ends with `[TOOL_CALLS]NAME[ARGS]`: generation resumes in the call's
    // arguments.
    mode_                    = Mode::Arguments;
    forced_                  = true;
    name_                    = contract_->forced_tool_name;
    diagnostics_.marker_seen = true;
}

void Mistral5ToolCallDecoder::fail_call(std::string& published) {
    diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    // Only what the model produced: a forced call's opener and name came from the prompt.
    if (!forced_) { published.append(kMistral5CallOpen); }
    published.append(region_);
    region_.clear();
    forced_ = false;
    mode_   = Mode::Text;
}

std::string Mistral5ToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        switch (mode_) {
        case Mode::Text: {
            const std::size_t open = pending_.find(kMistral5CallOpen);
            if (open == std::string::npos) {
                const std::size_t hold = partial_suffix(pending_, kMistral5CallOpen);
                published.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            published.append(pending_, 0, open);
            pending_.erase(0, open + kMistral5CallOpen.size());
            mode_ = Mode::Name;
            break;
        }
        case Mode::BetweenCalls: {
            // Only a further call follows a call; the whitespace before it is not content.
            const auto first = std::find_if_not(pending_.begin(), pending_.end(), is_space);
            pending_.erase(pending_.begin(), first);
            if (pending_.starts_with(kMistral5CallOpen)) {
                pending_.erase(0, kMistral5CallOpen.size());
                mode_ = Mode::Name;
                break;
            }
            if (pending_.empty() || kMistral5CallOpen.starts_with(pending_)) { return published; }
            // Text after the calls is the model predicting a tool result: it is dropped, up to a
            // further call.
            diagnostics_.trailing_content_dropped = true;
            const std::size_t open                = pending_.find(kMistral5CallOpen);
            if (open == std::string::npos) {
                pending_.erase(0, pending_.size() - partial_suffix(pending_, kMistral5CallOpen));
                return published;
            }
            pending_.erase(0, open);
            break;
        }
        case Mode::Name: {
            const std::size_t arguments = pending_.find(kMistral5Arguments);
            const std::size_t call_id   = pending_.find(kMistral5CallId);
            const std::size_t end       = std::min(arguments, call_id);
            if (end == std::string::npos) {
                const std::size_t hold = std::max(partial_suffix(pending_, kMistral5Arguments),
                                                  partial_suffix(pending_, kMistral5CallId));
                name_.append(pending_, 0, pending_.size() - hold);
                region_.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            const bool id_follows        = call_id < arguments;
            const std::string_view after = id_follows ? kMistral5CallId : kMistral5Arguments;
            name_.append(pending_, 0, end);
            region_.append(pending_, 0, end + after.size());
            pending_.erase(0, end + after.size());
            mode_ = id_follows ? Mode::CallId : Mode::Arguments;
            break;
        }
        case Mode::CallId: {
            // v11 writes the call's id before its arguments; the response names calls itself.
            const std::size_t arguments = pending_.find(kMistral5Arguments);
            if (arguments == std::string::npos) {
                const std::size_t hold = partial_suffix(pending_, kMistral5Arguments);
                region_.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            region_.append(pending_, 0, arguments + kMistral5Arguments.size());
            pending_.erase(0, arguments + kMistral5Arguments.size());
            mode_ = Mode::Arguments;
            break;
        }
        case Mode::Arguments: {
            // The arguments are one JSON object; it ends where its braces balance outside strings.
            std::size_t at  = 0;
            bool closed     = false;
            bool not_object = false;
            for (; at < pending_.size() && !closed && !not_object; ++at) {
                const char byte = pending_[at];
                if (depth_ == 0) {
                    if (is_space(byte)) { continue; }
                    not_object = byte != '{';
                    if (!not_object) {
                        depth_ = 1;
                        arguments_.push_back(byte);
                    }
                    continue;
                }
                arguments_.push_back(byte);
                if (in_string_) {
                    if (escaped_) {
                        escaped_ = false;
                    } else if (byte == '\\') {
                        escaped_ = true;
                    } else if (byte == '"') {
                        in_string_ = false;
                    }
                } else if (byte == '"') {
                    in_string_ = true;
                } else if (byte == '{' || byte == '[') {
                    ++depth_;
                } else if (byte == '}' || byte == ']') {
                    closed = --depth_ == 0;
                }
            }
            region_.append(pending_, 0, at);
            pending_.erase(0, at);
            if (!closed && !not_object) { return published; }
            const Json arguments =
                not_object ? Json(nullptr) : Json::parse(arguments_, nullptr, false);
            const std::string name(trim(name_));
            name_.clear();
            arguments_.clear();
            depth_     = 0;
            in_string_ = false;
            escaped_   = false;
            if (!arguments.is_object() || name.empty()) {
                fail_call(published);
                break;
            }
            calls_.push_back(GeneratedToolCall{.name = name, .arguments_json = arguments.dump()});
            ++diagnostics_.structured_call_count;
            region_.clear();
            forced_ = false;
            mode_   = Mode::BetweenCalls;
            break;
        }
        }
        if (mode_ == Mode::Name) {
            diagnostics_.marker_seen = true;
            region_.clear();
            name_.clear();
        }
    }
}

Mistral5ToolCallDecoder::Terminal Mistral5ToolCallDecoder::finish() {
    Terminal out;
    switch (mode_) {
    case Mode::Text:
        out.content = pending_;
        break;
    case Mode::BetweenCalls:
        if (std::any_of(pending_.begin(), pending_.end(),
                        [](char byte) { return !is_space(byte); })) {
            diagnostics_.trailing_content_dropped = true;
        }
        break;
    case Mode::Name:
    case Mode::CallId:
    case Mode::Arguments:
        // The turn ended inside a call: its arguments are incomplete.
        region_.append(pending_);
        fail_call(out.content);
        break;
    }
    pending_.clear();
    region_.clear();
    name_.clear();
    arguments_.clear();
    depth_          = 0;
    in_string_      = false;
    escaped_        = false;
    forced_         = false;
    mode_           = Mode::Text;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

std::string mistral5_tool_call_text_format(const ToolCallOutputContract& contract) {
    if (!contract.forced_tool_name.empty()) { return forced_calls(contract).dump(); }
    // As mistral-common's grammar for v15: an optional reasoning block, then text, calls after
    // the text, or both; only further calls follow a call.
    const Json reasoning = Json{
        {"type", "sequence"},
        {"elements",
         Json::array({literal(kMistral5ThinkOpen),
                      Json{{"type", "any_text"},
                           {"excludes", Json::array({kMistral5ThinkClose, kMistral5CallOpen})}},
                      literal(kMistral5ThinkClose)})}};
    const Json body =
        Json{{"type", "sequence"},
             {"elements",
              Json::array({Json{{"type", "any_text"},
                                {"excludes", Json::array({kMistral5ThinkOpen, kMistral5CallOpen})}},
                           Json{{"type", "star"}, {"content", any_call(contract)}}})}};
    return Json{
        {"type", "sequence"},
        {"elements", Json::array({Json{{"type", "optional"}, {"content", reasoning}}, body})}}
        .dump();
}

std::string mistral5_structured_tool_call_format(const ToolCallOutputContract& contract) {
    if (!contract.forced_tool_name.empty()) { return forced_calls(contract).dump(); }
    return Json{{"type", "plus"}, {"content", any_call(contract)}}.dump();
}

} // namespace ninfer::models::qwen3_5::frontend
