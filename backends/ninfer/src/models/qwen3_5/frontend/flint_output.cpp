#include "models/qwen3_5/frontend/flint_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <array>
#include <cctype>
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

// The text between `open` at `at` and the next `close`, moving `at` past the close.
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

constexpr std::array kCallOpens{kFlintCallOpen};
constexpr std::array kValueOpens{kFlintValueOpen};
constexpr std::array kBeforeValues{kFlintKeyClose};
constexpr std::array kValueCloses{kFlintValueClose};
constexpr std::array kNextArguments{kFlintKeyOpen};
constexpr ArgumentValueTags kValueTags{.open       = kValueOpens,
                                       .before     = kBeforeValues,
                                       .close      = kValueCloses,
                                       .next       = kNextArguments,
                                       .call_close = {},
                                       .call_open  = kCallOpens};

// One call at `at`, moving `at` to the end of the region or to the next call's opener. `later`: a
// call stands before it in the region without its closing tag, and prose may name the tag there.
CallBlockState parse_one_call(std::string_view region, std::size_t& at, std::string_view forced,
                              bool later, const ToolCallOutputContract& contract,
                              CallReading reading, GeneratedToolCall& out,
                              ToolCallParseDiagnostics& diagnostics) {
    // The name runs to the first argument (whitespace before it is not the name's), or to the end.
    const std::size_t name_end =
        std::min({region.find(kFlintKeyOpen, at), region.find(kFlintCallOpen, at), region.size()});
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
        const auto whole = [&] {
            return has_required_arguments(tool, [&](std::string_view parameter) {
                return std::any_of(arguments.begin(), arguments.end(), [&](const auto& argument) {
                    return argument.first == parameter;
                });
            });
        };
        if (at == region.size()) {
            if (later && reading.end != CallTextEnd::Block && !whole()) {
                return CallBlockState::Malformed;
            }
            break;
        }
        if (ends_without_tag(region, at, kValueTags, reading, json) && whole()) {
            repaired = true;
            break;
        }
        std::string_view key;
        if (!take_tagged(region, at, kFlintKeyOpen, kFlintKeyClose, key) || key.empty()) {
            return CallBlockState::Malformed;
        }
        skip_space(region, at);
        if (!region.substr(at).starts_with(kFlintValueOpen)) { return CallBlockState::Malformed; }
        at += kFlintValueOpen.size();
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

} // namespace

FlintMarkers FlintMarkers::from(const Tokenizer& tokenizer) {
    FlintMarkers out;
    out.think_open  = single_token(tokenizer, kFlintThinkOpen);
    out.think_close = single_token(tokenizer, kFlintThinkClose);
    out.call_open   = single_token(tokenizer, kFlintCallOpen);
    return out;
}

CallBlockState parse_flint_calls(std::string_view region, std::string_view forced,
                                 const ToolCallOutputContract& contract, CallReading reading,
                                 std::vector<GeneratedToolCall>& out,
                                 ToolCallParseDiagnostics& diagnostics) {
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics counted = diagnostics;
    std::size_t at                   = 0;
    for (;;) {
        GeneratedToolCall call;
        const CallBlockState state =
            parse_one_call(region, at, calls.empty() ? forced : std::string_view{}, !calls.empty(),
                           contract, reading, call, counted);
        if (state != CallBlockState::Read) { return state; }
        calls.push_back(std::move(call));
        if (at == region.size()) { break; }
        at += kFlintCallOpen.size();
    }
    diagnostics = counted;
    diagnostics.structured_call_count += static_cast<std::uint32_t>(calls.size());
    for (auto& call : calls) { out.push_back(std::move(call)); }
    return CallBlockState::Read;
}

FlintToolCallDecoder::FlintToolCallDecoder(std::shared_ptr<const ToolCallOutputContract> contract)
    : contract_(std::move(contract)) {
    if (contract_ == nullptr || contract_->forced_tool_name.empty()) { return; }
    // The region the reader sees has to begin where the prompt left off.
    region_ = contract_->forced_tool_name;
    if (forced_call_opens_argument(*contract_)) { region_.append(kFlintKeyOpen); }
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

std::string_view FlintToolCallDecoder::forced_name() const noexcept {
    return seeded_bytes_ != 0 ? std::string_view(contract_->forced_tool_name) : std::string_view{};
}

CallBlockState FlintToolCallDecoder::read_region(CallReading reading) {
    return parse_flint_calls(region_, forced_name(), *contract_, reading, calls_, diagnostics_);
}

std::string FlintToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            if (text_.take_opener(pending_, kCallOpens, {published, calls_, diagnostics_})
                    .empty()) {
                return published;
            }
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kFlintCallClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kFlintCallClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kFlintCallClose.size());
        const bool cut_short =
            values_ == ValueReading::First && text_.cuts_value(region_, pending_, kValueTags.close);
        const CallBlockState state =
            cut_short ? CallBlockState::Malformed : read_region({values_, CallTextEnd::Block});
        if (state == CallBlockState::Open && values_ != ValueReading::First) {
            region_.append(kFlintCallClose);
            holds_close_ = true;
            continue;
        }
        in_call_     = false;
        holds_close_ = false;
        text_.close_call(state == CallBlockState::Read,
                         std::string_view(region_).substr(seeded_bytes_), kFlintCallClose, pending_,
                         {published, calls_, diagnostics_});
        region_.clear();
        seeded_bytes_ = 0;
    }
}

FlintToolCallDecoder::Terminal FlintToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) {
        region_.append(std::exchange(pending_, {}));
        // A turn cut inside a call leaves the beginning of its name or a part of its arguments,
        // also where the last of them has its closing tag.
        const auto read_unclosed = [&](ValueReading values) {
            return ended_by_model &&
                   read_region({values, CallTextEnd::Message}) == CallBlockState::Read;
        };
        // No quote after all: the text is read again from the call that a closing marker left open.
        const auto read_again = [&](ValueReading values) {
            const std::string text = region_.substr(seeded_bytes_);
            region_.resize(seeded_bytes_);
            holds_close_ = false;
            values_      = values;
            out.content.append(feed(text));
            if (in_call_) { region_.append(std::exchange(pending_, {})); }
        };
        bool read = read_unclosed(ValueReading::Json);
        if (!read) {
            if (holds_close_) { read_again(ValueReading::Arguments); }
            read = !in_call_ || read_unclosed(ValueReading::Arguments);
        }
        if (!read && holds_close_ && ended_by_model) { read_again(ValueReading::First); }
        read =
            read || !in_call_ ||
            (ended_by_model && !text_.holds_opener(region_) && read_unclosed(ValueReading::First));
        // A forced turn that ends after its last argument is a complete call missing only its
        // closing marker. Supplying that marker invents no argument byte; anything less
        // complete does not parse and stays text.
        if (in_call_ &&
            text_.finish_call(read, std::string_view(region_).substr(seeded_bytes_), ended_by_model,
                              {out.content, calls_, diagnostics_}) &&
            seeded_bytes_ != 0) {
            diagnostics_.forced_call_closed = true;
        }
    }
    if (!in_call_) {
        text_.finish_text(pending_, ended_by_model, {out.content, calls_, diagnostics_});
    }
    pending_.clear();
    region_.clear();
    seeded_bytes_   = 0;
    in_call_        = false;
    holds_close_    = false;
    values_         = ValueReading::Json;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
