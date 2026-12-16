#include "models/qwen3_5/frontend/hy4_output.h"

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

std::size_t partial_suffix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

bool parse_one_call(std::string_view region, const ToolCallOutputContract& contract,
                    GeneratedToolCall& out, ToolCallParseDiagnostics& diagnostics) {
    const std::size_t first = region.find(kHy4KeyOpen);
    std::string_view name   = region.substr(0, first);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.front())) != 0) {
        name.remove_prefix(1);
    }
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())) != 0) {
        name.remove_suffix(1);
    }
    if (name.empty() || name.find('<') != std::string_view::npos) { return false; }
    std::vector<std::pair<std::string_view, std::string_view>> arguments;
    std::size_t at = first == std::string_view::npos ? region.size() : first;
    for (;;) {
        skip_space(region, at);
        if (at == region.size()) { break; }
        std::string_view key, value;
        if (!take_tagged(region, at, kHy4KeyOpen, kHy4KeyClose, key) ||
            !take_tagged(region, at, kHy4ValueOpen, kHy4ValueClose, value) || key.empty()) {
            return false;
        }
        arguments.emplace_back(key, value);
    }
    out = normalize_untyped_tool_call(name, arguments, contract, diagnostics);
    return true;
}

using Json = nlohmann::ordered_json;

Json whitespace_format() { return Json{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}}; }

Json literal(std::string_view text) { return Json{{"type", "const_string"}, {"value", text}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

// What one call to `tool` holds after its opener and name: its arguments, the call close and the
// whitespace after it.
Json::array_t call_after_name(const ToolCallOutputContract::Tool& tool) {
    if (!tool.unambiguous) {
        throw std::invalid_argument("structured output requires unambiguous tool definitions");
    }
    const Json value{{"type", "any_text"},
                     {"excludes", Json::array({kHy4ValueClose, kHy4ValueOpen, kHy4KeyOpen,
                                               kHy4CallClose, kHy4CallsClose})}};
    Json::array_t elements = {whitespace_format()};
    for (const auto& parameter : tool.parameters) {
        if (parameter.name.empty() || parameter.name.find('<') != std::string::npos) {
            throw std::invalid_argument("tool parameter cannot be represented in Hy4 markup");
        }
        elements.push_back(
            Json{{"type", "optional"},
                 {"content", sequence({literal(std::string(kHy4KeyOpen) + parameter.name +
                                               std::string(kHy4KeyClose)),
                                       whitespace_format(), literal(kHy4ValueOpen), value,
                                       literal(kHy4ValueClose), whitespace_format()})}});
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
        // The prompt ends inside the forced call, after its name.
        elements = call_after_name(forced_tool(contract));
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

bool parse_hy4_calls(std::string_view region, const ToolCallOutputContract& contract,
                     std::vector<GeneratedToolCall>& out, ToolCallParseDiagnostics& diagnostics) {
    std::vector<GeneratedToolCall> parsed;
    std::size_t at = 0;
    for (;;) {
        skip_space(region, at);
        if (at == region.size()) { break; }
        std::string_view body;
        if (!take_tagged(region, at, kHy4CallOpen, kHy4CallClose, body)) { return false; }
        GeneratedToolCall call;
        if (!parse_one_call(body, contract, call, diagnostics)) { return false; }
        parsed.push_back(std::move(call));
    }
    if (parsed.empty()) { return false; }
    for (auto& call : parsed) { out.push_back(std::move(call)); }
    return true;
}

Hy4ToolCallDecoder::Hy4ToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    region_                  = std::string(kHy4CallOpen) + contract_->forced_tool_name;
    seeded_bytes_            = region_.size();
    in_block_                = true;
    diagnostics_.marker_seen = true;
}

std::string Hy4ToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_block_) {
            const std::size_t open = pending_.find(kHy4CallsOpen);
            if (open == std::string::npos) {
                const std::size_t hold = partial_suffix(pending_, kHy4CallsOpen);
                published.append(pending_, 0, pending_.size() - hold);
                pending_.erase(0, pending_.size() - hold);
                return published;
            }
            published.append(pending_, 0, open);
            pending_.erase(0, open + kHy4CallsOpen.size());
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
        in_block_ = false;
        const std::size_t before = calls_.size();
        if (parse_hy4_calls(region_, *contract_, calls_, diagnostics_)) {
            diagnostics_.structured_call_count += calls_.size() - before;
        } else {
            diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            if (seeded_bytes_ == 0) { published.append(kHy4CallsOpen); }
            published.append(region_, seeded_bytes_, std::string::npos);
            published.append(kHy4CallsClose);
        }
        region_.clear();
        seeded_bytes_ = 0;
    }
}

Hy4ToolCallDecoder::Terminal Hy4ToolCallDecoder::finish() {
    Terminal out;
    if (in_block_) {
        region_.append(pending_);
        std::string closed_region = region_;
        if (seeded_bytes_ != 0 && closed_region.find(kHy4CallClose) == std::string::npos) {
            closed_region.append(kHy4CallClose);
        }
        const std::size_t before = calls_.size();
        if (parse_hy4_calls(closed_region, *contract_, calls_, diagnostics_)) {
            diagnostics_.structured_call_count += calls_.size() - before;
            if (seeded_bytes_ != 0) { diagnostics_.forced_call_closed = true; }
        } else {
            diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
            if (seeded_bytes_ == 0) { out.content.append(kHy4CallsOpen); }
            out.content.append(region_, seeded_bytes_, std::string::npos);
        }
    } else {
        out.content = pending_;
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_block_       = false;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
