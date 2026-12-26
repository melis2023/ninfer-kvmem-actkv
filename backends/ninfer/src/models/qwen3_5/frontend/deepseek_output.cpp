#include "models/qwen3_5/frontend/deepseek_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/exact_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at])) != 0) { ++at; }
}

bool consume(std::string_view text, std::size_t& at, std::string_view marker) {
    if (!text.substr(at).starts_with(marker)) { return false; }
    at += marker.size();
    return true;
}

// The text from `at` to the next `close`, moving `at` past the close.
bool take_until(std::string_view text, std::size_t& at, std::string_view close,
                std::string_view& out) {
    const std::size_t end = text.find(close, at);
    if (end == std::string_view::npos) { return false; }
    out = text.substr(at, end - at);
    at  = end + close.size();
    return true;
}

const std::string kSeparatedOpen =
    std::string(kDeepSeekCallsSeparator) + std::string(kDeepSeekCallsOpen);

constexpr std::array kParameterOpens{kDeepSeekParameterOpen};
constexpr std::array kParameterCloses{kDeepSeekParameterClose};
constexpr std::array<std::string_view, 2> kBeforeParameters{"\">", kDeepSeekParameterClose};
constexpr std::array kInvokeCloses{kDeepSeekInvokeClose};
constexpr std::array kInvokeOpens{kDeepSeekInvokeOpen};
constexpr ArgumentValueTags kValueTags{.open       = kParameterOpens,
                                       .before     = kBeforeParameters,
                                       .close      = kParameterCloses,
                                       .next       = kParameterOpens,
                                       .call_close = kInvokeCloses,
                                       .call_open  = kInvokeOpens};

// One `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` at `at` as a call.
CallBlockState parse_invoke(std::string_view region, std::size_t& at,
                            const ToolCallOutputContract& contract, CallReading reading,
                            GeneratedToolCall& out, ToolCallParseDiagnostics& diagnostics) {
    std::string_view name;
    if (!consume(region, at, kDeepSeekInvokeOpen) || !take_until(region, at, "\">", name) ||
        name.empty() || name.find_first_of("<\"\n") != std::string_view::npos) {
        return CallBlockState::Malformed;
    }
    const auto* tool                 = declared_tool(name, &contract);
    bool repaired                    = false;
    bool json                        = true; // no value is open to doubt (ends_without_tag)
    nlohmann::ordered_json arguments = nlohmann::ordered_json::object();
    for (;;) {
        skip_space(region, at);
        if (consume(region, at, kDeepSeekInvokeClose)) { break; }
        if (ends_without_tag(region, at, kValueTags, reading, json) &&
            has_required_arguments(tool, [&](std::string_view parameter) {
                return arguments.contains(std::string(parameter));
            })) {
            repaired = true;
            break;
        }
        std::string_view key, flag;
        if (!consume(region, at, kDeepSeekParameterOpen) || !take_until(region, at, "\"", key) ||
            key.empty() || !consume(region, at, " string=\"") ||
            !take_until(region, at, "\">", flag) || (flag != "true" && flag != "false")) {
            return CallBlockState::Malformed;
        }
        // DSML types its values itself.
        const auto end = find_argument_value_end(
            region, at, kValueTags, reading, flag == "false" ? JsonForms{"[{", true} : JsonForms{});
        if (!end) { return CallBlockState::Open; }
        const std::string_view value = region.substr(at, end->at - at);
        at                           = end->at + end->closer;
        repaired                     = repaired || end->closer == 0;
        json                         = end->json;
        nlohmann::ordered_json parsed;
        if (flag == "true") {
            parsed = std::string(value);
        } else {
            parsed = text::parse_exact_json(value);
            if (parsed.is_discarded()) {
                // Not the JSON the flag promises: kept as the text it is.
                parsed = std::string(value);
                ++diagnostics.schema_mismatch_arguments;
            }
        }
        const std::string field(key);
        if (arguments.contains(field)) {
            arguments.erase(field);
            ++diagnostics.duplicate_parameters_repaired;
        }
        arguments[field] = std::move(parsed);
    }
    if (repaired) { count_repaired_call(diagnostics); }
    out = GeneratedToolCall{.name           = std::string(name),
                            .arguments_json = text::dump_exact_json(arguments)};
    return CallBlockState::Read;
}

using Json = nlohmann::ordered_json;

Json whitespace_format() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json literal(std::string text) { return Json{{"type", "const_string"}, {"value", std::move(text)}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

// One invoke of `tool` after its opener `<｜DSML｜ invoke name="NAME">`: its parameters, the
// invoke close and the whitespace after it.
Json::array_t invoke_after_opener(const ToolCallOutputContract::Tool& tool) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    Json::array_t elements = {whitespace_format()};
    if (tool.strict) {
        elements.push_back(Json{{"type", "json_schema"},
                                {"json_schema", Json::parse(strict_tool_parameters_schema(tool))},
                                {"style", "deepseek_v4_1_xml"}});
        elements.push_back(whitespace_format());
    } else {
        for (const auto& parameter : tool.parameters) {
            if (parameter.name.empty() || parameter.name.find_first_of("\"<\n") != std::string::npos) {
                throw std::invalid_argument("tool parameter cannot be represented in DSML");
            }
            const Json value{{"type", "any_text"},
                             {"excludes",
                              Json::array({kDeepSeekParameterClose, kDeepSeekParameterOpen,
                                           kDeepSeekInvokeClose, kDeepSeekCallsClose})}};
            Json::array_t flags;
            for (const std::string_view flag : {"true", "false"}) {
                flags.push_back(Json{{"type", "tag"},
                                     {"begin", std::string(kDeepSeekParameterOpen) + parameter.name +
                                                   "\" string=\"" + std::string(flag) + "\">"},
                                     {"content", value},
                                     {"end", kDeepSeekParameterClose}});
            }
            elements.push_back(Json{
                {"type", "optional"},
                {"content", sequence({Json{{"type", "or"}, {"elements", std::move(flags)}},
                                      whitespace_format()})}});
        }
    }
    elements.push_back(literal(std::string(kDeepSeekInvokeClose)));
    elements.push_back(whitespace_format());
    return elements;
}

// Any declared tool's invoke, from its opener on.
Json any_invoke(const ToolCallOutputContract& contract) {
    Json::array_t alternatives;
    for (const auto& tool : contract.tools) {
        Json::array_t elements = {
            literal(std::string(kDeepSeekInvokeOpen) + tool.name + "\">")};
        for (Json& element : invoke_after_opener(tool)) { elements.push_back(std::move(element)); }
        alternatives.push_back(sequence(std::move(elements)));
    }
    return Json{{"type", "or"}, {"elements", std::move(alternatives)}};
}

} // namespace

DeepSeekMarkers DeepSeekMarkers::from(const Tokenizer& tokenizer) {
    const std::vector<int> ids = tokenizer.encode("</think>");
    DeepSeekMarkers out;
    out.think_close = ids.size() == 1 ? ids.front() : -1;
    return out;
}

CallBlockState parse_deepseek_calls(std::string_view region, const ToolCallOutputContract& contract,
                                    CallReading reading, std::vector<GeneratedToolCall>& out,
                                    ToolCallParseDiagnostics& diagnostics, std::size_t* cut_from) {
    return read_call_block(
        region, out, diagnostics, cut_from,
        [&](std::size_t& at, bool, GeneratedToolCall& call, ToolCallParseDiagnostics& counted) {
            return parse_invoke(region, at, contract, reading, call, counted);
        });
}

DeepSeekToolCallDecoder::DeepSeekToolCallDecoder(
    std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The generation prompt ends with the block's opener and the forced call's invoke tag, so
    // generation resumes in its parameters and the region the reader sees begins at that tag.
    region_       = std::string(kDeepSeekInvokeOpen) + contract_->forced_tool_name + "\">\n";
    seeded_bytes_ = region_.size();
    in_block_     = true;
    diagnostics_.marker_seen = true;
}

std::string DeepSeekToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_block_) {
            // The separator before the opener belongs to the block.
            const std::array<std::string_view, 2> opens{kSeparatedOpen, kDeepSeekCallsOpen};
            if (text_.take_opener(pending_, opens, {published, calls_, diagnostics_}).empty()) {
                return published;
            }
            in_block_                = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kDeepSeekCallsClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kDeepSeekCallsClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kDeepSeekCallsClose.size());
        const bool cut_short =
            values_ == ValueReading::First && text_.cuts_value(region_, pending_, kValueTags.close);
        const CallBlockState state =
            cut_short ? CallBlockState::Malformed
                      : parse_deepseek_calls(region_, *contract_, {values_, CallTextEnd::Block},
                                             calls_, diagnostics_);
        if (state == CallBlockState::Open && values_ != ValueReading::First) {
            region_.append(kDeepSeekCallsClose);
            holds_close_ = true;
            continue;
        }
        in_block_    = false;
        holds_close_ = false;
        text_.close_call(state == CallBlockState::Read,
                         std::string_view(region_).substr(seeded_bytes_), kDeepSeekCallsClose,
                         pending_, {published, calls_, diagnostics_});
        region_.clear();
        seeded_bytes_ = 0;
    }
}

DeepSeekToolCallDecoder::Terminal DeepSeekToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_block_) {
        const auto read_region = [&](ValueReading values, std::size_t* cut_from = nullptr) {
            return parse_deepseek_calls(
                       region_, *contract_,
                       {values, ended_by_model ? CallTextEnd::Message : CallTextEnd::Cut}, calls_,
                       diagnostics_, cut_from) == CallBlockState::Read;
        };
        // After a cut, `pending_` begins the block's closing tag and is no text of its calls.
        if (ended_by_model) { region_.append(std::exchange(pending_, {})); }
        // No quote after all: the text is read again from the block that a closing marker left
        // open.
        const auto read_again = [&](ValueReading values) {
            const std::string text = region_.substr(seeded_bytes_);
            region_.resize(seeded_bytes_);
            holds_close_ = false;
            values_      = values;
            out.content.append(feed(text));
            if (in_block_ && ended_by_model) { region_.append(std::exchange(pending_, {})); }
        };
        bool read = read_region(ValueReading::Json);
        if (!read) {
            if (holds_close_) { read_again(ValueReading::Arguments); }
            read = !in_block_ || read_region(ValueReading::Arguments);
        }
        if (!read && holds_close_ && ended_by_model) { read_again(ValueReading::First); }
        read = read || !in_block_ ||
               (ended_by_model && !text_.holds_opener(region_) && read_region(ValueReading::First));
        // Of a turn cut in a later call, the calls that closed before it are whole.
        std::size_t cut_from = std::string::npos;
        if (!read && !ended_by_model) {
            read = read_region(ValueReading::Json, &cut_from) ||
                   read_region(ValueReading::Arguments, &cut_from);
        }
        const bool cut_call = cut_from < region_.size();
        if (in_block_) { region_.append(std::exchange(pending_, {})); }
        const std::string_view region = region_;
        // A turn that ends after its last invoke is a complete block missing only its closing
        // marker. Supplying that marker invents no argument byte; a less complete invoke does
        // not parse and stays text.
        if (in_block_ &&
            text_.finish_call(read, region.substr(seeded_bytes_), ended_by_model,
                              {out.content, calls_, diagnostics_},
                              cut_call ? region.substr(cut_from) : std::string_view{}) &&
            seeded_bytes_ != 0) {
            diagnostics_.forced_call_closed = true;
        }
    }
    if (!in_block_) {
        text_.finish_text(pending_, ended_by_model, {out.content, calls_, diagnostics_});
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_block_       = false;
    holds_close_    = false;
    values_         = ValueReading::Json;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

std::string deepseek_structured_tool_call_format(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { return {}; }
    if (!contract.forced_tool_name.empty()) {
        // The prompt ends inside the forced call's block, after its invoke opener.
        Json::array_t elements = invoke_after_opener(forced_tool(contract));
        elements.push_back(Json{{"type", "star"}, {"content", any_invoke(contract)}});
        elements.push_back(literal(std::string(kDeepSeekCallsClose)));
        elements.push_back(whitespace_format());
        return sequence(std::move(elements)).dump();
    }
    return sequence({whitespace_format(), literal(std::string(kDeepSeekCallsOpen)),
                     whitespace_format(), Json{{"type", "plus"}, {"content", any_invoke(contract)}},
                     literal(std::string(kDeepSeekCallsClose)), whitespace_format()})
        .dump();
}

std::string deepseek_tool_call_text_format(const ToolCallOutputContract& contract) {
    // A block is one tag opened by its marker and holding one or more invokes; the text around
    // blocks is free.
    const Json invoke = any_invoke(contract);
    Json blocks{{"type", "triggered_tags"},
                {"triggers", Json::array({kDeepSeekCallsOpen})},
                {"tags", Json::array({Json{{"type", "tag"},
                                           {"begin", kDeepSeekCallsOpen},
                                           {"content", sequence({whitespace_format(),
                                                                 Json{{"type", "plus"},
                                                                      {"content", invoke}}})},
                                           {"end", kDeepSeekCallsClose}}})},
                {"at_least_one", false},
                {"stop_after_first", false}};
    if (contract.forced_tool_name.empty()) { return blocks.dump(); }
    // The prompt ends inside the forced call's block, after its invoke opener.
    Json::array_t elements = invoke_after_opener(forced_tool(contract));
    elements.push_back(Json{{"type", "star"}, {"content", invoke}});
    elements.push_back(literal(std::string(kDeepSeekCallsClose)));
    elements.push_back(std::move(blocks));
    return sequence(std::move(elements)).dump();
}

} // namespace ninfer::models::qwen3_5::frontend
