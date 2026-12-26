#include "models/qwen3_5/frontend/mistral5_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/exact_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <optional>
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

constexpr std::size_t kMaxNameBytes = 256;
// The broken calls of a turn that give back the calls behind them; each reads the rest anew.
constexpr std::size_t kMaxSplits = 16;

// Whether `name`, the text behind an opener so far, can be the name of a function. The answer can
// name the tag in its prose too.
bool names_function(std::string_view name) {
    name = trim(name);
    return name.size() <= kMaxNameBytes && name.find_first_of("`\n") == std::string_view::npos &&
           name.find(kMistral5CallOpen) == std::string_view::npos;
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
    forced_                  = true;
    name_                    = contract_->forced_tool_name;
    diagnostics_.marker_seen = true;
    begin_arguments();
}

void Mistral5ToolCallDecoder::begin_arguments() {
    mode_         = Mode::Arguments;
    arguments_    = CallJson(declared_tool(trim(name_), contract_.get()));
    arguments_at_ = region_.size();
}

bool Mistral5ToolCallDecoder::read_call(bool ended) {
    Json arguments = text::parse_exact_json(arguments_.text());
    bool repaired  = arguments_.repaired();
    if (!arguments.is_object() && ended) {
        if (const auto closed = close_trailing_containers(arguments_.text())) {
            arguments = text::parse_exact_json(*closed);
            repaired  = true;
        }
    }
    const std::string name(trim(name_));
    if (!arguments.is_object() || name.empty()) { return false; }
    calls_.push_back(
        GeneratedToolCall{.name = name, .arguments_json = text::dump_exact_json(arguments)});
    ++diagnostics_.structured_call_count;
    if (repaired) { count_repaired_call(diagnostics_); }
    return true;
}

bool Mistral5ToolCallDecoder::split_call() {
    if (splits_ == kMaxSplits) { return false; }
    // Whether `text`, behind an opener, is a call to a declared tool and no part of an argument
    // that quotes one: JSON escapes the quotes of a call in a string, and more of the string
    // follows it.
    const auto begins_call = [&](std::string_view text) {
        const std::size_t name = text.find(kMistral5Arguments);
        if (name == std::string_view::npos) { return false; }
        const auto* tool = declared_tool(trim(text.substr(0, name)), contract_.get());
        text             = trim(text.substr(name + kMistral5Arguments.size()));
        if (tool == nullptr || !text.starts_with('{')) { return false; }
        const std::string_view first = trim(text.substr(1));
        if (first.empty() || first.front() == '\\' || first.front() == '}') { return false; }
        CallJson json(tool);
        const auto end =
            std::find_if(text.begin(), text.end(), [&](char byte) { return json.take(byte); });
        if (end == text.end()) { return true; }
        const std::string_view after = trim(std::string_view(end + 1, text.end()));
        return after.empty() || after.starts_with(kMistral5CallOpen);
    };
    const std::string_view region = region_;
    for (std::size_t at = region.find(kMistral5CallOpen, arguments_at_);
         at != std::string_view::npos;
         at = region.find(kMistral5CallOpen, at + kMistral5CallOpen.size())) {
        const std::string_view before = trim(region.substr(arguments_at_, at - arguments_at_));
        if ((!before.ends_with('}') && !before.ends_with(']')) ||
            !begins_call(region.substr(at + kMistral5CallOpen.size()))) {
            continue;
        }
        ++splits_;
        pending_.insert(0, region_, at);
        region_.resize(at);
        arguments_ = CallJson(declared_tool(trim(name_), contract_.get()));
        for (const char byte : trim(std::string_view(region_).substr(arguments_at_))) {
            (void)arguments_.take(byte);
        }
        return true;
    }
    return false;
}

void Mistral5ToolCallDecoder::close_call(bool read, std::string& published) {
    text_.close_call(read, region_, {}, pending_, {published, calls_, diagnostics_});
    region_.clear();
    name_.clear();
    forced_ = false;
    // Text after a call that the answer's Markdown code holds makes the call an example.
    mode_ = read && !text_.in_code() && !text_.holds_calls() ? Mode::BetweenCalls : Mode::Text;
}

std::string Mistral5ToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        switch (mode_) {
        case Mode::Text: {
            constexpr std::array opens{kMistral5CallOpen};
            bool behind_call = false;
            if (text_.take_opener(pending_, opens, {published, calls_, diagnostics_}, &behind_call)
                    .empty()) {
                if (!behind_call) { return published; }
                mode_ = Mode::BetweenCalls;
                break;
            }
            mode_ = Mode::Name;
            break;
        }
        case Mode::BetweenCalls: {
            // Only a further call follows a call; the whitespace before it is not content.
            const auto first = std::find_if_not(pending_.begin(), pending_.end(), is_space);
            pending_.erase(pending_.begin(), first);
            if (pending_.starts_with(kMistral5CallOpen)) {
                mode_ = Mode::Text;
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
                pending_.erase(0, pending_.size() - hold);
                if (names_function(name_)) { return published; }
            } else {
                name_.append(pending_, 0, end);
                pending_.erase(0, end);
            }
            if (!names_function(name_)) {
                text_.quote_opener(name_, pending_, {published, calls_, diagnostics_});
                name_.clear();
                forced_ = false;
                mode_   = Mode::Text;
                break;
            }
            const bool id_follows        = call_id < arguments;
            const std::string_view after = id_follows ? kMistral5CallId : kMistral5Arguments;
            region_.append(name_).append(after);
            pending_.erase(0, after.size());
            if (id_follows) {
                mode_ = Mode::CallId;
            } else {
                begin_arguments();
            }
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
            begin_arguments();
            break;
        }
        case Mode::Arguments: {
            // The arguments are one JSON object; it ends where its braces balance outside strings.
            std::size_t at  = 0;
            bool closed     = false;
            bool not_object = false;
            for (; at < pending_.size() && !closed && !not_object; ++at) {
                const char byte = pending_[at];
                if (!arguments_.open()) {
                    if (is_space(byte)) { continue; }
                    not_object = byte != '{';
                    if (not_object) { continue; }
                }
                closed = arguments_.take(byte);
            }
            region_.append(pending_, 0, at);
            pending_.erase(0, at);
            if (!closed && !not_object) { return published; }
            bool read = !not_object && read_call(false);
            if (!read && split_call()) { read = read_call(true); }
            close_call(read, published);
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

Mistral5ToolCallDecoder::Terminal Mistral5ToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    bool read = false;
    while (mode_ == Mode::Arguments && !(read = read_call(ended_by_model)) && ended_by_model &&
           split_call()) {
        close_call(read_call(true), out.content);
        out.content.append(feed({}));
    }
    switch (mode_) {
    case Mode::Text:
        text_.finish_text(pending_, ended_by_model, {out.content, calls_, diagnostics_});
        break;
    case Mode::BetweenCalls:
        if (std::any_of(pending_.begin(), pending_.end(),
                        [](char byte) { return !is_space(byte); })) {
            diagnostics_.trailing_content_dropped = true;
        }
        break;
    case Mode::Arguments:
        if (read) { break; }
        [[fallthrough]];
    case Mode::Name:
    case Mode::CallId:
        // The turn ended inside a call: its arguments are incomplete.
        if (mode_ == Mode::Name) { region_.append(name_); }
        region_.append(pending_);
        (void)text_.finish_call(false, region_, ended_by_model,
                                {out.content, calls_, diagnostics_});
        break;
    }
    pending_.clear();
    region_.clear();
    name_.clear();
    arguments_      = CallJson();
    splits_         = 0;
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
