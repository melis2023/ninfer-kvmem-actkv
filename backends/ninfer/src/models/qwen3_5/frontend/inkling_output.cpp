#include "models/qwen3_5/frontend/inkling_output.h"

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

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 ? ids.front() : -1;
}

using Json = nlohmann::ordered_json;

// Where a call's schema holds the parameters' own.
constexpr std::string_view kArgumentsPath = "/properties/args";

// A strict tool's parameters' schema as a part of its call's: its references start at that part,
// and its properties stand in the order in which the chat template writes a call's keys, sorted, so
// that the next prompt repeats the call's tokens.
void place_arguments_schema(Json& schema) {
    if (!schema.is_object()) { return; }
    for (auto& [key, value] : schema.items()) {
        if (key == "$ref" && value.is_string()) {
            value =
                "#" + std::string(kArgumentsPath) + value.get_ref<const std::string&>().substr(1);
        } else if (key == "properties" || key == "$defs" || key == "definitions") {
            if (!value.is_object()) { continue; }
            if (key == "properties") { value = nlohmann::json(value); }
            for (Json& part : value) { place_arguments_schema(part); }
        } else if (key == "anyOf" || key == "oneOf" || key == "allOf" || key == "prefixItems") {
            for (Json& part : value) { place_arguments_schema(part); }
        } else if (key == "items" || key == "additionalProperties") {
            place_arguments_schema(value);
        }
    }
}

// A call's JSON for `tool`: its name, then its arguments, under the parameters' schema when the
// tool is strict and any object otherwise.
Json call_json(const ToolCallOutputContract::Tool& tool) {
    Json arguments{{"type", "object"}};
    if (tool.strict) {
        arguments = Json::parse(strict_tool_parameters_schema(tool));
        place_arguments_schema(arguments);
    }
    Json schema{{"type", "object"},
                {"properties",
                 Json{{"name", Json{{"const", tool.name}}}, {"args", std::move(arguments)}}},
                {"required", Json::array({"name", "args"})},
                {"additionalProperties", false}};
    return Json{{"type", "json_schema"}, {"json_schema", std::move(schema)}};
}

Json literal(std::string_view text) {
    return Json{{"type", "const_string"}, {"value", std::string(text)}};
}

// Any declared tool's call JSON.
Json any_call_json(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { throw std::invalid_argument("no tools are declared"); }
    Json::array_t bodies;
    for (const auto& tool : contract.tools) { bodies.push_back(call_json(tool)); }
    return Json{{"type", "or"}, {"elements", std::move(bodies)}};
}

// Free text in which every JSON call block holds a declared tool's call, after the forced call's
// JSON and its end when the prompt opened one. The free text holds none of `excludes`.
Json calls_in_blocks(const ToolCallOutputContract& contract, Json::array_t excludes) {
    Json calls{{"type", "triggered_tags"},
               {"triggers", Json::array({kInklingCallOpen})},
               {"tags", Json::array({Json{{"type", "tag"},
                                          {"begin", kInklingCallOpen},
                                          {"content", any_call_json(contract)},
                                          {"end", kInklingEnd}}})},
               {"at_least_one", false},
               {"stop_after_first", false}};
    if (!excludes.empty()) { calls["excludes"] = std::move(excludes); }
    if (contract.forced_tool_name.empty()) { return calls; }
    const auto forced =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& tool) { return tool.name == contract.forced_tool_name; });
    if (forced == contract.tools.end()) {
        throw std::invalid_argument("the forced tool is not declared");
    }
    return Json{{"type", "sequence"},
                {"elements", Json::array({call_json(*forced), literal(kInklingEnd),
                                          std::move(calls)})}};
}

// `{"name":NAME,"args":{...}}` as a structured call; false when it is anything else.
bool read_call(const nlohmann::ordered_json& call, std::string_view forced,
               GeneratedToolCall& out) {
    if (call.is_discarded() || !call.is_object()) { return false; }
    const auto name = call.find("name");
    if (name == call.end() || !name->is_string() || name->get_ref<const std::string&>().empty()) {
        return false;
    }
    const auto arguments = call.find("args");
    if ((arguments != call.end() && !arguments->is_object()) ||
        call.size() != (arguments == call.end() ? 1U : 2U)) {
        return false;
    }
    if (!forced.empty() && name->get_ref<const std::string&>() != forced) { return false; }
    out = GeneratedToolCall{.name           = name->get<std::string>(),
                            .arguments_json = arguments == call.end()
                                                  ? std::string("{}")
                                                  : text::dump_exact_json(*arguments)};
    return true;
}

} // namespace

std::string inkling_tool_call_text_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {}).dump();
}

std::string inkling_blocks_before_text_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {kInklingText}).dump();
}

std::string inkling_calls_turn_format(const ToolCallOutputContract& contract) {
    // A forced call is the turn's first call. Otherwise the blocks before the first call, which
    // the triggered tags' at_least_one would not admit, then that call and the blocks after it.
    if (!contract.forced_tool_name.empty()) {
        return calls_in_blocks(contract, {kInklingText}).dump();
    }
    return Json{{"type", "sequence"},
                {"elements",
                 Json::array({Json{{"type", "any_text"},
                                   {"excludes", Json::array({kInklingCallOpen, kInklingText})}},
                              literal(kInklingCallOpen), any_call_json(contract),
                              literal(kInklingEnd), calls_in_blocks(contract, {kInklingText})})}}
        .dump();
}

InklingMarkers InklingMarkers::from(const Tokenizer& tokenizer) {
    InklingMarkers out;
    out.header     = single_token(tokenizer, kInklingHeader);
    out.thinking   = single_token(tokenizer, kInklingThinking);
    out.text       = single_token(tokenizer, kInklingText);
    out.tool_error = single_token(tokenizer, kInklingToolError);
    out.tool_text  = single_token(tokenizer, kInklingToolText);
    out.call       = single_token(tokenizer, kInklingCallOpen);
    out.end        = single_token(tokenizer, kInklingEnd);
    return out;
}

bool InklingMarkers::complete() const noexcept {
    return header >= 0 && thinking >= 0 && text >= 0 && tool_error >= 0 && tool_text >= 0 &&
           call >= 0 && end >= 0;
}

bool InklingMarkers::content(std::int32_t token) const noexcept {
    return token == thinking || token == text || token == tool_error || token == tool_text ||
           token == call;
}

bool parse_inkling_call(std::string_view region, std::string_view forced, GeneratedToolCall& out) {
    return read_call(text::parse_exact_json(region), forced, out);
}

bool parse_closed_inkling_call(std::string_view region, std::string_view forced,
                               const ToolCallOutputContract* contract, GeneratedToolCall& out,
                               bool& repaired) {
    repaired = false;
    if (parse_inkling_call(region, forced, out)) { return true; }
    // The call's name stands before its arguments, whose names lie one object deeper.
    constexpr std::string_view kArguments = "\"args\"";
    CallJson json;
    if (const std::size_t at = region.find(kArguments); at != std::string_view::npos) {
        GeneratedToolCall head;
        if (parse_inkling_call(std::string(region.substr(0, at)).append(kArguments).append(":{}}"),
                               forced, head)) {
            json = CallJson(declared_tool(head.name, contract), 2);
        }
    }
    for (const char byte : region) { (void)json.take(byte); }
    const std::optional<std::string> closed = close_trailing_containers(json.text());
    if (!read_call(text::parse_exact_json(closed ? *closed : json.text()), forced, out)) {
        return false;
    }
    repaired = true;
    return true;
}

InklingToolCallDecoder::InklingToolCallDecoder(
    std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The generation prompt ends with the call's opener, so generation resumes in its JSON.
    in_call_                 = true;
    forced_                  = true;
    diagnostics_.marker_seen = true;
}

std::string InklingToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            constexpr std::array opens{kInklingCallOpen};
            if (text_.take_opener(pending_, opens, {published, calls_, diagnostics_}).empty()) {
                return published;
            }
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
        }
        const std::size_t close = pending_.find(kInklingEnd);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kInklingEnd);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kInklingEnd.size());
        in_call_ = false;
        text_.close_call(read_call(true), region_, kInklingEnd, pending_,
                         {published, calls_, diagnostics_});
        region_.clear();
        forced_ = false;
    }
}

// Where the model ended the call itself, a JSON that lacks only the closers after its last whole
// value, or a quote before a parameter's name, is read with them supplied. A call that was cut
// stays strict: its arguments may be incomplete.
bool InklingToolCallDecoder::read_call(bool ended) {
    const std::string_view forced =
        forced_ ? std::string_view(contract_->forced_tool_name) : std::string_view{};
    GeneratedToolCall call;
    bool repaired = false;
    if (!(ended ? parse_closed_inkling_call(region_, forced, contract_.get(), call, repaired)
                : parse_inkling_call(region_, forced, call))) {
        return false;
    }
    calls_.push_back(std::move(call));
    ++diagnostics_.structured_call_count;
    if (repaired) { count_repaired_call(diagnostics_); }
    return true;
}

void InklingToolCallDecoder::end_call(bool ended_by_model, std::string& content) {
    region_.append(std::exchange(pending_, {}));
    const bool read = read_call(ended_by_model);
    // A forced turn that ends after its JSON is a complete call missing only its closing marker;
    // anything less complete does not parse and stays text.
    if (text_.finish_call(read, region_, ended_by_model, {content, calls_, diagnostics_}) &&
        forced_) {
        diagnostics_.forced_call_closed = true;
    }
    region_.clear();
    forced_  = false;
    in_call_ = false;
}

std::string InklingToolCallDecoder::begin_message() {
    std::string content;
    if (in_call_) { end_call(true, content); }
    text_.begin_message({content, calls_, diagnostics_});
    return content;
}

InklingToolCallDecoder::Terminal InklingToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) { end_call(ended_by_model, out.content); }
    text_.finish_text(std::exchange(pending_, {}), ended_by_model,
                      {out.content, calls_, diagnostics_});
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
