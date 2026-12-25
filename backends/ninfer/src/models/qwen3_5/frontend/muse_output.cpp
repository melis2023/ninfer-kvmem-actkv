#include "models/qwen3_5/frontend/muse_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text, {.parse_added_tokens = true});
    return ids.size() == 1 ? ids.front() : -1;
}

bool space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }

void skip_space(std::string_view text, std::size_t& at) {
    while (at < text.size() && space(text[at])) { ++at; }
}

// The length of the longest suffix of `text` that begins `marker` (shorter than the marker).
std::size_t partial_suffix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

constexpr std::string_view kAtemOpenPrefix  = "<atem:";
constexpr std::string_view kAtemClosePrefix = "</atem:";

std::size_t atem_partial_suffix(std::string_view text) {
    return std::max(partial_suffix(text, kAtemOpenPrefix),
                    partial_suffix(text, kAtemClosePrefix));
}

using Json = nlohmann::ordered_json;

bool trigger_inside_text(std::string_view markup) {
    return markup.find(kMuseInvokeClose) == std::string_view::npos;
}

GeneratedToolCall malformed_muse_call(std::string_view markup) {
    Json arguments = Json::object();
    const std::size_t invoke = markup.find(kMuseInvokeOpen);
    if (invoke != std::string_view::npos) {
        const std::size_t begin = invoke + kMuseInvokeOpen.size();
        const std::size_t end   = markup.find("\">", begin);
        if (end != std::string_view::npos) {
            arguments["intended_function"] =
                std::string(markup.substr(begin, end - begin));
        }
    }
    arguments["error"] =
        trigger_inside_text(markup)
            ? "The output ended before the tool call was closed, so nothing was executed. Issue "
              "the call again; if it was long, split the work into smaller calls."
            : "The tool call markup was malformed, so nothing was executed. Issue the call again "
              "with a <atem:function_calls> block, each <atem:invoke name=\"...\"> opened and "
              "closed, and every parameter inside its own <atem:parameter> tags.";
    return GeneratedToolCall{.name          = "malformed_tool_call",
                             .arguments_json = arguments.dump()};
}

// `open` at `at` (after white space), an attribute value up to `">`, moving `at` past it.
bool take_name(std::string_view text, std::size_t& at, std::string_view open, std::string& out) {
    skip_space(text, at);
    if (!text.substr(at).starts_with(open)) { return false; }
    const std::size_t begin = at + open.size();
    const std::size_t end   = text.find("\">", begin);
    if (end == std::string_view::npos) { return false; }
    out = muse_unescape_attribute(text.substr(begin, end - begin));
    at  = end + 2;
    return !out.empty();
}

Json literal(std::string_view text) {
    return Json{{"type", "const_string"}, {"value", std::string(text)}};
}

Json whitespace() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

// What one invoke of `tool` holds after its opener `<atem:invoke name="NAME">`: its parameters, the
// invoke close and the whitespace after it.
Json::array_t invoke_after_opener(const ToolCallOutputContract::Tool& tool) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    Json::array_t elements = {whitespace()};
    if (tool.strict) {
        elements.push_back(Json{{"type", "json_schema"},
                                {"json_schema", Json::parse(strict_tool_parameters_schema(tool))},
                                {"style", "muse_atem_xml"}});
        elements.push_back(whitespace());
    } else {
        for (const auto& parameter : tool.parameters) {
            if (parameter.name.empty()) {
                throw std::invalid_argument("tool parameter cannot be represented in ATEM");
            }
            const Json value{{"type", "any_text"},
                             {"excludes", Json::array({kMuseParameterClose, kMuseParameterOpen,
                                                       kMuseInvokeClose, kMuseCallsClose})}};
            const Json tagged{{"type", "tag"},
                              {"begin", std::string(kMuseParameterOpen) +
                                            muse_escape_attribute(parameter.name) + "\">"},
                              {"content", value},
                              {"end", kMuseParameterClose}};
            elements.push_back(
                Json{{"type", "optional"}, {"content", sequence({tagged, whitespace()})}});
        }
    }
    elements.push_back(literal(kMuseInvokeClose));
    elements.push_back(whitespace());
    return elements;
}

// Any declared tool's invoke, from its opener on.
Json any_invoke(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { throw std::invalid_argument("no tools are declared"); }
    Json::array_t invokes;
    for (const auto& tool : contract.tools) {
        Json::array_t elements = {literal(std::string(kMuseInvokeOpen) +
                                          muse_escape_attribute(tool.name) + "\">")};
        for (Json& element : invoke_after_opener(tool)) { elements.push_back(std::move(element)); }
        invokes.push_back(sequence(std::move(elements)));
    }
    return Json{{"type", "or"}, {"elements", std::move(invokes)}};
}

// A block's content after `<atem:function_calls>`, up to its close.
Json block_content(const ToolCallOutputContract& contract) {
    return sequence({whitespace(), Json{{"type", "plus"}, {"content", any_invoke(contract)}}});
}

// Free text in which every `<atem:function_calls>` block holds declared tools' invokes, after the
// forced call's invoke and its block's close when the prompt opened one. The free text holds none
// of `excludes`.
Json calls_in_blocks(const ToolCallOutputContract& contract, Json::array_t excludes) {
    Json blocks{{"type", "triggered_tags"},
                {"triggers", Json::array({kMuseCallsOpen})},
                {"tags", Json::array({Json{{"type", "tag"},
                                           {"begin", kMuseCallsOpen},
                                           {"content", block_content(contract)},
                                           {"end", kMuseCallsClose}}})},
                {"at_least_one", false},
                {"stop_after_first", false}};
    if (!excludes.empty()) { blocks["excludes"] = std::move(excludes); }
    if (contract.forced_tool_name.empty()) { return blocks; }
    // The prompt ends inside the forced call's invoke, after its head.
    Json::array_t elements = invoke_after_opener(forced_tool(contract));
    elements.push_back(Json{{"type", "star"}, {"content", any_invoke(contract)}});
    elements.push_back(literal(kMuseCallsClose));
    elements.push_back(std::move(blocks));
    return sequence(std::move(elements));
}

} // namespace

std::string muse_escape_attribute(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char c : value) {
        switch (c) {
        case '&': out.append("&amp;"); break;
        case '"': out.append("&quot;"); break;
        case '\'': out.append("&#39;"); break;
        case '<': out.append("&lt;"); break;
        case '>': out.append("&gt;"); break;
        default: out.push_back(c);
        }
    }
    return out;
}

std::string muse_tool_call_text_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {}).dump();
}

std::string muse_messages_before_response_format(const ToolCallOutputContract& contract) {
    return calls_in_blocks(contract, {kMuseResponseHeader}).dump();
}

std::string muse_calls_turn_format(const ToolCallOutputContract& contract) {
    // A forced call is the turn's first call. Otherwise the messages before the first block, which
    // the triggered tags' at_least_one would not admit, then that block and the messages after it.
    if (!contract.forced_tool_name.empty()) {
        return calls_in_blocks(contract, {kMuseResponseHeader}).dump();
    }
    return sequence({Json{{"type", "any_text"},
                          {"excludes", Json::array({kMuseCallsOpen, kMuseResponseHeader})}},
                     Json{{"type", "tag"},
                          {"begin", kMuseCallsOpen},
                          {"content", block_content(contract)},
                          {"end", kMuseCallsClose}},
                     calls_in_blocks(contract, {kMuseResponseHeader})})
        .dump();
}

MuseMarkers MuseMarkers::from(const Tokenizer& tokenizer) {
    MuseMarkers out;
    out.start   = single_token(tokenizer, kMuseStart);
    out.message = single_token(tokenizer, kMuseMessage);
    out.eom     = single_token(tokenizer, kMuseEom);
    out.eot     = single_token(tokenizer, kMuseEot);
    // ` to=self` and ` to=user` part where the recipient begins; a reasoning header is banned by
    // the token that names `self`, when the recipient is one token of its own.
    const std::vector<int> self = tokenizer.encode(" to=self");
    const std::vector<int> user = tokenizer.encode(" to=user");
    if (self.size() == user.size() && self.size() >= 2 &&
        std::equal(self.begin(), self.end() - 1, user.begin()) && self.back() != user.back()) {
        out.self_recipient = self.back();
    }
    return out;
}

bool MuseMarkers::complete() const noexcept {
    return start >= 0 && message >= 0 && eom >= 0 && eot >= 0;
}

bool MuseMarkers::markup(std::int32_t token) const noexcept {
    return token == start || token == message || token == eom;
}

std::string_view muse_recipient(std::string_view header) noexcept {
    const std::size_t to = header.find("to=");
    if (to == std::string_view::npos) { return {}; }
    std::string_view recipient = header.substr(to + 3);
    while (!recipient.empty() && space(recipient.front())) { recipient.remove_prefix(1); }
    const std::size_t end = std::find_if(recipient.begin(), recipient.end(), space) - recipient.begin();
    return recipient.substr(0, end);
}

MuseBlock muse_block_for(std::string_view recipient) noexcept {
    if (recipient == "self") { return MuseBlock::Reasoning; }
    if (recipient.empty() || recipient == "user" || recipient == "commentary") {
        return MuseBlock::Content;
    }
    return MuseBlock::Call;
}

std::string muse_unescape_attribute(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (std::size_t at = 0; at < value.size();) {
        bool replaced = false;
        for (const auto& [entity, byte] :
             {std::pair<std::string_view, char>{"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''},
              {"&lt;", '<'}, {"&gt;", '>'}}) {
            if (value.substr(at).starts_with(entity)) {
                out.push_back(byte);
                at += entity.size();
                replaced = true;
                break;
            }
        }
        if (!replaced) { out.push_back(value[at++]); }
    }
    return out;
}

bool parse_muse_calls(std::string_view body, std::string_view forced,
                      const ToolCallOutputContract& contract, std::vector<GeneratedToolCall>& out,
                      ToolCallParseDiagnostics& diagnostics) {
    std::vector<GeneratedToolCall> calls;
    std::size_t at = 0;
    for (;;) {
        skip_space(body, at);
        if (at == body.size()) { break; }
        std::string name;
        if (!take_name(body, at, kMuseInvokeOpen, name)) { return false; }
        if (calls.empty() && !forced.empty() && declared_tool_name(name, contract) != forced) {
            return false;
        }
        std::vector<std::string> keys;
        std::vector<std::pair<std::string_view, std::string_view>> arguments;
        for (;;) {
            skip_space(body, at);
            if (body.substr(at).starts_with(kMuseInvokeClose)) {
                at += kMuseInvokeClose.size();
                break;
            }
            std::string key;
            if (!take_name(body, at, kMuseParameterOpen, key)) { return false; }
            // Spaces of a value are its own: it runs to the parameter's close as written.
            const std::size_t end = body.find(kMuseParameterClose, at);
            if (end == std::string_view::npos) { return false; }
            keys.push_back(std::move(key));
            arguments.emplace_back(std::string_view{}, body.substr(at, end - at));
            at = end + kMuseParameterClose.size();
        }
        for (std::size_t i = 0; i < keys.size(); ++i) { arguments[i].first = keys[i]; }
        calls.push_back(normalize_untyped_tool_call(name, arguments, contract, diagnostics));
    }
    if (calls.empty()) { return false; }
    for (auto& call : calls) { out.push_back(std::move(call)); }
    return true;
}

std::string MuseToolCallDecoder::forced_invoke_head(std::string_view name) {
    std::string head("\n");
    head.append(kMuseInvokeOpen);
    head.append(muse_escape_attribute(name));
    head.append("\">\n");
    return head;
}

MuseToolCallDecoder::MuseToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The generation prompt ends inside the forced call's invoke, after its name.
    region_                  = forced_invoke_head(contract_->forced_tool_name);
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

std::string MuseToolCallDecoder::feed(std::string_view text) {
    std::string published;
    if (dropping_) { return published; }
    pending_.append(text);
    const auto publish = [&](std::string_view bytes) {
        published.append(bytes);
        code_.feed(bytes);
    };
    for (;;) {
        if (in_call_) {
            if (malformed_) {
                region_.append(pending_);
                pending_.clear();
                return published;
            }
            const std::size_t close = pending_.find(kMuseCallsClose);
            if (close == std::string::npos) {
                const std::size_t hold = partial_suffix(pending_, kMuseCallsClose);
                region_.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            region_.append(pending_, 0, close);
            pending_.erase(0, close + kMuseCallsClose.size());
            in_call_                 = false;
            const std::size_t before = calls_.size();
            const std::string_view forced =
                seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name)
                                   : std::string_view{};
            if (parse_muse_calls(region_, forced, *contract_, calls_, diagnostics_)) {
                diagnostics_.structured_call_count +=
                    static_cast<std::uint32_t>(calls_.size() - before);
            } else {
                diagnostics_.fallback_reason          = ToolCallParseFallbackReason::MalformedStructure;
                diagnostics_.malformed_call_reported  = true;
                diagnostics_.recovered                = true;
                diagnostics_.trailing_content_dropped = true;
                calls_.push_back(malformed_muse_call(region_));
                dropping_ = true;
                pending_.clear();
                region_.clear();
                seeded_bytes_ = 0;
                return published;
            }
            region_.clear();
            seeded_bytes_ = 0;
            continue;
        }
        const std::size_t open = std::min(pending_.find(kAtemOpenPrefix),
                                          pending_.find(kAtemClosePrefix));
        if (open == std::string::npos) {
            const std::size_t hold = atem_partial_suffix(pending_);
            publish(std::string_view(pending_).substr(0, pending_.size() - hold));
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        MarkdownCodeTracker before = code_;
        before.feed(std::string_view(pending_).substr(0, open));
        if (before.in_code()) {
            publish(std::string_view(pending_).substr(0, open + 1));
            pending_.erase(0, open + 1);
            continue;
        }
        publish(std::string_view(pending_).substr(0, open));
        pending_.erase(0, open);
        diagnostics_.marker_seen = true;
        if (pending_.size() < kMuseCallsOpen.size() &&
            kMuseCallsOpen.starts_with(std::string_view(pending_))) {
            // A valid call opener is still arriving; a marker is only malformed once it differs.
            return published;
        }
        if (pending_.starts_with(kMuseCallsOpen)) {
            pending_.erase(0, kMuseCallsOpen.size());
            in_call_ = true;
            region_.clear();
            seeded_bytes_ = 0;
            continue;
        }
        malformed_                   = true;
        in_call_                     = true;
        diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
        region_.append(pending_);
        pending_.clear();
        return published;
    }
}

MuseToolCallDecoder::Terminal MuseToolCallDecoder::finish() {
    Terminal out;
    if (!dropping_ && in_call_) {
        region_.append(pending_);
        if (malformed_) {
            diagnostics_.malformed_call_reported  = true;
            diagnostics_.recovered                = true;
            diagnostics_.trailing_content_dropped = true;
            calls_.push_back(malformed_muse_call(region_));
        } else {
            // A call ended without its closing tags is read only when its invoke is whole: a forced
            // turn that ends after `</atem:invoke>` misses only the block's close.
            const std::size_t before = calls_.size();
            const std::string_view forced =
                seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name)
                                   : std::string_view{};
            std::string_view body(region_);
            while (!body.empty() && space(body.back())) { body.remove_suffix(1); }
            if (body.ends_with(kMuseInvokeClose) &&
                parse_muse_calls(body, forced, *contract_, calls_, diagnostics_)) {
                diagnostics_.structured_call_count +=
                    static_cast<std::uint32_t>(calls_.size() - before);
                if (seeded_bytes_ != 0) { diagnostics_.forced_call_closed = true; }
            } else {
                diagnostics_.malformed_call_reported  = true;
                diagnostics_.fallback_reason          = ToolCallParseFallbackReason::MalformedStructure;
                diagnostics_.recovered                = true;
                diagnostics_.trailing_content_dropped = true;
                calls_.push_back(malformed_muse_call(region_));
            }
        }
    } else if (!dropping_) {
        out.content = pending_;
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_call_        = false;
    malformed_      = false;
    dropping_       = false;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
