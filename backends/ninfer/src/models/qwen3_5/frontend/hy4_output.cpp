#include "models/qwen3_5/frontend/hy4_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 ? ids.front() : -1;
}

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at])) != 0) { ++at; }
}

bool take_tagged(std::string_view text, std::size_t& at, std::string_view open,
                 std::string_view close, std::string_view& out) {
    skip_space(text, at);
    if (!text.substr(at).starts_with(open)) { return false; }
    const std::size_t begin = at + open.size();
    const std::size_t end   = text.find(close, begin);
    if (end == std::string_view::npos) { return false; }
    out = text.substr(begin, end - begin);
    at  = end + close.size();
    return true;
}

constexpr std::array kBlockOpens{kHy4CallsOpen};
constexpr std::array kValueOpens{kHy4ValueOpen};
constexpr std::array kBeforeValues{kHy4KeyClose};
constexpr std::array kValueCloses{kHy4ValueClose};
constexpr std::array kNextArguments{kHy4KeyOpen};
constexpr std::array kCallCloses{kHy4CallClose};
constexpr std::array kCallOpens{kHy4CallOpen};
constexpr ArgumentValueTags kValueTags{.open       = kValueOpens,
                                       .before     = kBeforeValues,
                                       .close      = kValueCloses,
                                       .next       = kNextArguments,
                                       .call_close = kCallCloses,
                                       .call_open  = kCallOpens};

// One call at `at`, moving `at` past its close.
CallBlockState parse_one_call(std::string_view region, std::size_t& at, std::string_view forced,
                              const ToolCallOutputContract& contract, CallReading reading,
                              GeneratedToolCall& out, ToolCallParseDiagnostics& diagnostics) {
    if (!region.substr(at).starts_with(kHy4CallOpen)) { return CallBlockState::Malformed; }
    at += kHy4CallOpen.size();
    // The name runs to the first argument, or to the end of the call, which may lack its close.
    std::size_t name_end = std::min({region.find(kHy4KeyOpen, at), region.find(kHy4CallClose, at),
                                     region.find(kHy4CallOpen, at)});
    if (name_end == std::string_view::npos && reading.end != CallTextEnd::Cut) {
        name_end = region.size();
    }
    if (name_end == std::string_view::npos) { return CallBlockState::Malformed; }
    std::string_view name = region.substr(at, name_end - at);
    at                    = name_end;
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front())) != 0) {
        name.remove_prefix(1);
    }
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())) != 0) {
        name.remove_suffix(1);
    }
    if (name.empty() || name.find('<') != std::string_view::npos ||
        (!forced.empty() && name != forced)) {
        return CallBlockState::Malformed;
    }
    const auto* tool = declared_tool(name, &contract);
    bool repaired    = false;
    bool json        = true; // no value is open to doubt (ends_without_tag)
    std::vector<std::pair<std::string_view, std::string_view>> arguments;
    for (;;) {
        skip_space(region, at);
        if (region.substr(at).starts_with(kHy4CallClose)) {
            at += kHy4CallClose.size();
            break;
        }
        if (ends_without_tag(region, at, kValueTags, reading, json) &&
            has_required_arguments(tool, [&](std::string_view parameter) {
                return std::any_of(arguments.begin(), arguments.end(), [&](const auto& argument) {
                    return argument.first == parameter;
                });
            })) {
            repaired = true;
            break;
        }
        std::string_view key;
        if (!take_tagged(region, at, kHy4KeyOpen, kHy4KeyClose, key) || key.empty()) {
            return CallBlockState::Malformed;
        }
        skip_space(region, at);
        if (!region.substr(at).starts_with(kHy4ValueOpen)) { return CallBlockState::Malformed; }
        at += kHy4ValueOpen.size();
        const auto end = find_argument_value_end(region, at, kValueTags, reading,
                                                 declared_json_forms(tool, key));
        if (!end) { return CallBlockState::Open; }
        arguments.emplace_back(key, region.substr(at, end->at - at));
        at       = end->at + end->closer;
        repaired = repaired || end->closer == 0;
        json     = end->json;
    }
    if (repaired) { count_repaired_call(diagnostics); }
    out = normalize_untyped_tool_call(name, arguments, contract, diagnostics);
    return CallBlockState::Read;
}

using Json = nlohmann::ordered_json;

Json whitespace_format() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json literal(std::string_view text) { return Json{{"type", "const_string"}, {"value", text}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

// One argument from its key on, after `<arg_key:opensource>` when `key_opened`, and the whitespace
// after it.
Json argument_format(const ToolCallOutputContract::Parameter& parameter, bool key_opened) {
    if (parameter.name.empty() || parameter.name.find('<') != std::string::npos) {
        throw std::invalid_argument("tool parameter cannot be represented in Hy4 markup");
    }
    const Json value{{"type", "any_text"},
                     {"excludes", Json::array({kHy4ValueClose, kHy4ValueOpen, kHy4KeyOpen,
                                               kHy4CallClose, kHy4CallsClose})}};
    return sequence({literal((key_opened ? std::string() : std::string(kHy4KeyOpen)) +
                             parameter.name + std::string(kHy4KeyClose)),
                     whitespace_format(), literal(kHy4ValueOpen), value, literal(kHy4ValueClose),
                     whitespace_format()});
}

// What one call to `tool` holds after its opener and name, and after its first argument's
// `<arg_key:opensource>` when `key_opened`: its arguments, the call close and the whitespace after
// it.
Json::array_t call_after_name(const ToolCallOutputContract::Tool& tool, bool key_opened = false) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    const auto arguments_from = [&](std::size_t first) {
        Json::array_t arguments;
        for (std::size_t i = first; i < tool.parameters.size(); ++i) {
            arguments.push_back(Json{{"type", "optional"},
                                     {"content", argument_format(tool.parameters[i], false)}});
        }
        return arguments;
    };
    Json::array_t elements;
    if (key_opened) {
        // Any parameter may be the first, then those declared after it.
        Json::array_t starts;
        for (std::size_t i = 0; i < tool.parameters.size(); ++i) {
            Json::array_t start = {argument_format(tool.parameters[i], true)};
            for (Json& argument : arguments_from(i + 1)) { start.push_back(std::move(argument)); }
            starts.push_back(sequence(std::move(start)));
        }
        if (starts.empty()) {
            throw std::invalid_argument("a tool requires a parameter that it does not declare");
        }
        elements.push_back(Json{{"type", "or"}, {"elements", std::move(starts)}});
    } else {
        elements.push_back(whitespace_format());
        for (Json& argument : arguments_from(0)) { elements.push_back(std::move(argument)); }
    }
    elements.push_back(literal(kHy4CallClose));
    elements.push_back(whitespace_format());
    return elements;
}

} // namespace

std::string hy4_structured_tool_call_format(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { return {}; }
    Json::array_t alternatives;
    for (const auto& tool : contract.tools) {
        Json::array_t call = {literal(std::string(kHy4CallOpen) + tool.name)};
        for (Json& element : call_after_name(tool)) { call.push_back(std::move(element)); }
        alternatives.push_back(sequence(std::move(call)));
    }
    const Json call{{"type", "or"}, {"elements", std::move(alternatives)}};
    Json::array_t elements;
    if (contract.forced_tool_name.empty()) {
        elements = {whitespace_format(), literal(kHy4CallsOpen), whitespace_format(),
                    Json{{"type", "plus"}, {"content", call}}};
    } else {
        // The prompt ends inside the forced call.
        elements = call_after_name(forced_tool(contract), forced_call_opens_argument(contract));
        elements.push_back(Json{{"type", "star"}, {"content", call}});
    }
    elements.push_back(literal(kHy4CallsClose));
    elements.push_back(whitespace_format());
    return sequence(std::move(elements)).dump();
}

Hy4Markers Hy4Markers::from(const Tokenizer& tokenizer) {
    Hy4Markers out;
    out.think_open  = single_token(tokenizer, kHy4ThinkOpen);
    out.think_close = single_token(tokenizer, kHy4ThinkClose);
    out.calls_open  = single_token(tokenizer, kHy4CallsOpen);
    return out;
}

CallBlockState parse_hy4_calls(std::string_view region, std::string_view forced,
                               const ToolCallOutputContract& contract, CallReading reading,
                               std::vector<GeneratedToolCall>& out,
                               ToolCallParseDiagnostics& diagnostics, std::size_t* cut_from) {
    return read_call_block(region, out, diagnostics, cut_from,
                           [&](std::size_t& at, bool first, GeneratedToolCall& call,
                               ToolCallParseDiagnostics& counted) {
                               return parse_one_call(region, at,
                                                     first ? forced : std::string_view{}, contract,
                                                     reading, call, counted);
                           });
}

Hy4ToolCallDecoder::Hy4ToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    region_ = std::string(kHy4CallOpen) + contract_->forced_tool_name;
    if (forced_call_opens_argument(*contract_)) { region_.append(kHy4KeyOpen); }
    seeded_bytes_            = region_.size();
    in_block_                = true;
    diagnostics_.marker_seen = true;
}

std::string_view Hy4ToolCallDecoder::forced_name() const noexcept {
    return seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name) : std::string_view{};
}

CallBlockState Hy4ToolCallDecoder::read_region(std::string_view region, CallReading reading,
                                               std::size_t* cut_from) {
    return parse_hy4_calls(region, forced_name(), *contract_, reading, calls_, diagnostics_,
                           cut_from);
}

bool Hy4ToolCallDecoder::forced_call_lacks_close() const noexcept {
    if (seeded_bytes_ == 0 || region_.find(kHy4CallClose) != std::string::npos ||
        region_.find(kHy4CallOpen, kHy4CallOpen.size()) != std::string::npos) {
        return false;
    }
    // It stands behind its name or behind an argument.
    std::size_t end = region_.size();
    while (end > seeded_bytes_ && std::isspace(static_cast<unsigned char>(region_[end - 1])) != 0) {
        --end;
    }
    return end == seeded_bytes_ ||
           std::string_view(region_).substr(0, end).ends_with(kHy4ValueClose);
}

std::string Hy4ToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_block_) {
            if (text_.take_opener(pending_, kBlockOpens, {published, calls_, diagnostics_})
                    .empty()) {
                return published;
            }
            in_block_                = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kHy4CallsClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kHy4CallsClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kHy4CallsClose.size());
        const bool cut_short =
            values_ == ValueReading::First && text_.cuts_value(region_, pending_, kValueTags.close);
        const CallBlockState state = cut_short
                                         ? CallBlockState::Malformed
                                         : read_region(region_, {values_, CallTextEnd::Block});
        if (state == CallBlockState::Open && values_ != ValueReading::First) {
            region_.append(kHy4CallsClose);
            holds_close_ = true;
            continue;
        }
        in_block_    = false;
        holds_close_ = false;
        text_.close_call(state == CallBlockState::Read,
                         std::string_view(region_).substr(seeded_bytes_), kHy4CallsClose, pending_,
                         {published, calls_, diagnostics_});
        region_.clear();
        seeded_bytes_ = 0;
    }
}

Hy4ToolCallDecoder::Terminal Hy4ToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_block_) {
        const auto read_unclosed = [&](ValueReading values, std::size_t* cut_from = nullptr) {
            if (!ended_by_model) {
                return read_region(region_, {values, CallTextEnd::Cut}, cut_from) ==
                       CallBlockState::Read;
            }
            std::string closed = region_;
            if (forced_call_lacks_close()) { closed.append(kHy4CallClose); }
            return read_region(closed, {values, CallTextEnd::Message}) == CallBlockState::Read;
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
        bool read = read_unclosed(ValueReading::Json);
        if (!read) {
            if (holds_close_) { read_again(ValueReading::Arguments); }
            read = !in_block_ || read_unclosed(ValueReading::Arguments);
        }
        if (!read && holds_close_ && ended_by_model) { read_again(ValueReading::First); }
        read =
            read || !in_block_ ||
            (ended_by_model && !text_.holds_opener(region_) && read_unclosed(ValueReading::First));
        // Of a turn cut in a later call, the calls that closed before it are whole.
        std::size_t cut_from = std::string::npos;
        if (!read && !ended_by_model) {
            read = read_unclosed(ValueReading::Json, &cut_from) ||
                   read_unclosed(ValueReading::Arguments, &cut_from);
        }
        const bool cut_call = cut_from < region_.size();
        if (in_block_) { region_.append(std::exchange(pending_, {})); }
        const std::string_view region = region_;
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

} // namespace ninfer::models::qwen3_5::frontend
