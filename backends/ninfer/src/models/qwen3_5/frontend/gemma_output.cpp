#include "models/qwen3_5/frontend/gemma_output.h"

#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/exact_json.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <optional>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::ordered_json;

std::int32_t single_token(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    return ids.size() == 1 ? ids.front() : -1;
}

struct Reader {
    std::string_view text;
    std::size_t at = 0;
    // Whether the model ended the call, or its message, with `text`, and whether close() supplied a
    // bracket there.
    bool ended    = false;
    bool supplied = false;
    // Whether a string's end is a guess: the brackets read behind it may be its own.
    bool guessed = false;
    // Arrays and objects open at `at`: value() and object() call each other for each of them.
    std::size_t depth = 0;

    void skip() {
        while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at])) != 0) { ++at; }
    }
    bool take(std::string_view token) {
        skip();
        if (text.substr(at).starts_with(token)) {
            at += token.size();
            return true;
        }
        return false;
    }
    [[nodiscard]] bool peek(std::string_view token) {
        skip();
        return text.substr(at).starts_with(token);
    }

    // The bracket that ends an array or object behind its item `last`. The model leaves out the
    // brackets at a call's end; behind an array or object nothing else can be missing, unless a
    // string that is still open lent it its bracket.
    [[nodiscard]] bool close(std::string_view bracket, const Json& last) {
        if (take(bracket)) { return true; }
        if (!ended || guessed || at != text.size() || !last.is_structured()) { return false; }
        supplied = true;
        return true;
    }

    // Whether a value that ends at `end` is followed by a separator or the end of the region.
    [[nodiscard]] bool separates(std::size_t end) const {
        while (end < text.size() && std::isspace(static_cast<unsigned char>(text[end])) != 0) {
            ++end;
        }
        return end >= text.size() ||
               std::string_view(",}]:").find(text[end]) != std::string_view::npos;
    }

    std::optional<std::string> quoted() {
        if (!take(kGemmaQuote)) { return std::nullopt; }
        const std::size_t end = text.find(kGemmaQuote, at);
        if (end != std::string_view::npos && separates(end + kGemmaQuote.size())) {
            std::string out(text.substr(at, end - at));
            at = end + kGemmaQuote.size();
            return out;
        }
        return closed_otherwise(end);
    }

    // The model sometimes closes a string it opened with the quote token by a plain `"` or a stray
    // HTML closing tag. The next quote token then opens the following argument's value, so the text
    // before it ends with `,NAME:`; after the last argument only the closing brackets follow.
    std::optional<std::string> closed_otherwise(std::size_t end) {
        std::string_view body = text.substr(at, end == std::string_view::npos ? end : end - at);
        const auto trim       = [&body] {
            while (!body.empty() && std::isspace(static_cast<unsigned char>(body.back())) != 0) {
                body.remove_suffix(1);
            }
        };
        trim();
        if (end != std::string_view::npos) {
            if (!body.ends_with(':')) { return std::nullopt; }
            body.remove_suffix(1);
            trim();
            const std::size_t named = body.size();
            while (!body.empty() && (std::isalnum(static_cast<unsigned char>(body.back())) != 0 ||
                                     body.back() == '_' || body.back() == '-')) {
                body.remove_suffix(1);
            }
            if (body.size() == named) { return std::nullopt; }
            trim();
            if (!body.ends_with(',')) { return std::nullopt; }
            body.remove_suffix(1);
        } else {
            const std::size_t open = body.size();
            while (!body.empty() && (body.back() == '}' || body.back() == ']')) {
                body.remove_suffix(1);
                trim();
            }
            if (body.size() == open) { return std::nullopt; }
        }
        trim();
        const std::size_t next = at + body.size();
        if (body.ends_with('"')) {
            body.remove_suffix(1);
        } else if (const std::size_t tag = body.rfind("</");
                   body.ends_with('>') && tag != std::string_view::npos) {
            const std::string_view name = body.substr(tag + 2, body.size() - tag - 3);
            if (name.empty() || name.find_first_of("<> \t\r\n") != std::string_view::npos ||
                body.find("<" + std::string(name)) != std::string_view::npos) {
                return std::nullopt;
            }
            body = body.substr(0, tag);
        } else {
            return std::nullopt;
        }
        at      = next;
        guessed = true;
        return std::string(body);
    }

    // A value in plain double quotes, as JSON writes one, up to the first unescaped quote that a
    // separator follows. Text that is no JSON string (a raw line break) is taken as it stands.
    std::optional<std::string> plain_quoted() {
        for (std::size_t close = at + 1; close < text.size(); ++close) {
            if (text[close] == '\\') {
                ++close;
                continue;
            }
            if (text[close] != '"' || !separates(close + 1)) { continue; }
            const std::string_view whole = text.substr(at, close + 1 - at);
            at                           = close + 1;
            const Json parsed            = Json::parse(whole, nullptr, false);
            if (parsed.is_string()) { return parsed.get<std::string>(); }
            guessed = true;
            return std::string(whole.substr(1, whole.size() - 2));
        }
        return std::nullopt;
    }

    std::optional<std::string> key() {
        if (peek(kGemmaQuote)) { return quoted(); }
        skip();
        // The template writes keys bare; the model sometimes puts one in plain quotes.
        if (at < text.size() && (text[at] == '"' || text[at] == '\'')) {
            const std::size_t close = text.find(text[at], at + 1);
            if (close == std::string_view::npos || close == at + 1) { return std::nullopt; }
            std::string out(text.substr(at + 1, close - at - 1));
            at = close + 1;
            return out;
        }
        const std::size_t end = text.find(':', at);
        if (end == std::string_view::npos) { return std::nullopt; }
        std::string_view raw = text.substr(at, end - at);
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back())) != 0) {
            raw.remove_suffix(1);
        }
        if (raw.empty() || raw.find(kGemmaCallClose) != std::string_view::npos) {
            return std::nullopt;
        }
        at = end;
        return std::string(raw);
    }

    std::optional<Json> value() {
        skip();
        if (peek(kGemmaQuote)) {
            auto s = quoted();
            if (!s) { return std::nullopt; }
            return Json(std::move(*s));
        }
        if (at >= text.size()) { return std::nullopt; }
        if (text[at] == '"') {
            if (auto s = plain_quoted()) { return Json(std::move(*s)); }
        }
        if (text[at] == '{') { return object(); }
        if (text[at] == '[') {
            if (depth == text::kMaxJsonNesting) { return std::nullopt; }
            ++at;
            ++depth;
            Json array = Json::array();
            if (take("]")) {
                --depth;
                return array;
            }
            for (;;) {
                auto item = value();
                if (!item) { return std::nullopt; }
                array.push_back(std::move(*item));
                if (take(",")) { continue; }
                if (!close("]", array.back())) { return std::nullopt; }
                --depth;
                return array;
            }
        }
        // A bare scalar up to the next separator.
        std::size_t end = at;
        while (end < text.size() && text[end] != ',' && text[end] != '}' && text[end] != ']') {
            ++end;
        }
        std::string_view raw = text.substr(at, end - at);
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back())) != 0) {
            raw.remove_suffix(1);
        }
        // Only a quoted string holds a closing marker.
        if (raw.find(kGemmaCallClose) != std::string_view::npos) { return std::nullopt; }
        at = end;
        if (raw == "true") { return Json(true); }
        if (raw == "false") { return Json(false); }
        if (raw == "null") { return Json(nullptr); }
        std::int64_t integer = 0;
        auto [iend, ierr]    = std::from_chars(raw.data(), raw.data() + raw.size(), integer);
        if (ierr == std::errc{} && iend == raw.data() + raw.size() && !raw.empty()) {
            return Json(integer);
        }
        Json number = text::parse_exact_json(raw);
        if (number.is_number() || text::exact_number(number)) { return number; }
        // A number in another spelling (`.5`), and no JSON value for `nan`.
        try {
            std::size_t used = 0;
            const double read = std::stod(std::string(raw), &used);
            if (used == raw.size() && !raw.empty() && std::isfinite(read)) { return Json(read); }
        } catch (const std::exception&) {}
        guessed = true;
        return Json(std::string(raw));
    }

    std::optional<Json> object() {
        if (depth == text::kMaxJsonNesting || !take("{")) { return std::nullopt; }
        ++depth;
        Json out = Json::object();
        if (take("}")) {
            --depth;
            return out;
        }
        for (;;) {
            auto k = key();
            if (!k || !take(":")) { return std::nullopt; }
            auto v = value();
            if (!v) { return std::nullopt; }
            const Json& last = out[*k] = std::move(*v);
            if (take(",")) { continue; }
            if (!close("}", last)) { return std::nullopt; }
            --depth;
            return out;
        }
    }
};

// Whether a call's text ends inside a string, whose quote token has no partner yet.
bool in_string(std::string_view region) {
    bool open = false;
    for (std::size_t at = region.find(kGemmaQuote); at != std::string_view::npos;
         at             = region.find(kGemmaQuote, at + kGemmaQuote.size())) {
        open = !open;
    }
    return open;
}

Json literal(std::string_view text) { return Json{{"type", "const_string"}, {"value", text}}; }

Json sequence(Json::array_t elements) {
    return Json{{"type", "sequence"}, {"elements", std::move(elements)}};
}

} // namespace

std::string gemma_structured_tool_call_format(const ToolCallOutputContract& contract) {
    if (contract.tools.empty()) { return {}; }
    const Json whitespace{{"type", "regex"}, {"pattern", "[ \\t\\r\\n]{0,8}"}};
    // What a call holds after `call:NAME{`.
    const Json arguments = sequence(
        {Json{{"type", "any_text"}, {"excludes", Json::array({kGemmaCallOpen, kGemmaCallClose})}},
         literal("}"), literal(kGemmaCallClose), whitespace});
    Json::array_t names;
    for (const auto& tool : contract.tools) { names.push_back(literal(tool.name)); }
    const Json call = sequence({literal(std::string(kGemmaCallOpen) + std::string(kGemmaCallHead)),
                                Json{{"type", "or"}, {"elements", std::move(names)}},
                                literal(kGemmaArgumentsOpen), arguments});
    if (contract.forced_tool_name.empty()) {
        return sequence({whitespace, Json{{"type", "plus"}, {"content", call}}}).dump();
    }
    return sequence({arguments, Json{{"type", "star"}, {"content", call}}}).dump();
}

GemmaMarkers GemmaMarkers::from(const Tokenizer& tokenizer) {
    GemmaMarkers out;
    out.channel_open  = single_token(tokenizer, kGemmaChannelOpen);
    out.channel_close = single_token(tokenizer, "<channel|>");
    out.call_open     = single_token(tokenizer, kGemmaCallOpen);
    out.call_close    = single_token(tokenizer, kGemmaCallClose);
    out.quote         = single_token(tokenizer, kGemmaQuote);
    return out;
}

bool parse_gemma_call(std::string_view region, GeneratedToolCall& out, bool* repaired) {
    Reader reader{region};
    reader.ended = repaired != nullptr;
    if (!reader.take(kGemmaCallHead)) { return false; }
    const std::size_t brace = region.find('{', reader.at);
    if (brace == std::string_view::npos) { return false; }
    std::string_view name = region.substr(reader.at, brace - reader.at);
    while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())) != 0) {
        name.remove_suffix(1);
    }
    if (name.empty()) { return false; }
    reader.at = brace;
    auto arguments = reader.object();
    if (!arguments) { return false; }
    reader.skip();
    if (reader.at != region.size()) { return false; }
    out.name           = std::string(name);
    out.arguments_json = text::dump_exact_json(*arguments);
    if (repaired != nullptr) { *repaired = reader.supplied; }
    return true;
}

GemmaToolCallDecoder::GemmaToolCallDecoder(std::string_view forced_tool_name) {
    if (forced_tool_name.empty()) { return; }
    // The generation prompt ends with exactly this head, so generation resumes inside the call's
    // arguments and the region the reader sees has to begin where the prompt left off.
    region_.append(kGemmaCallHead);
    region_.append(forced_tool_name);
    region_.append(kGemmaArgumentsOpen);
    seeded_bytes_            = region_.size();
    in_call_                 = true;
    diagnostics_.marker_seen = true;
}

std::string GemmaToolCallDecoder::feed(std::string_view text) {
    std::string published;
    pending_.append(text);
    for (;;) {
        if (!in_call_) {
            constexpr std::array opens{kGemmaCallOpen};
            if (text_.take_opener(pending_, opens, {published, calls_, diagnostics_}).empty()) {
                return published;
            }
            in_call_                 = true;
            diagnostics_.marker_seen = true;
            region_.clear();
            seeded_bytes_ = 0;
        }
        const std::size_t close = pending_.find(kGemmaCallClose);
        if (close == std::string::npos) {
            const std::size_t hold = partial_suffix(pending_, kGemmaCallClose);
            region_.append(pending_, 0, pending_.size() - hold);
            pending_.erase(0, pending_.size() - hold);
            return published;
        }
        region_.append(pending_, 0, close);
        pending_.erase(0, close + kGemmaCallClose.size());
        const bool read = read_call(true);
        if (!read && quotes_ && in_string(region_)) {
            region_.append(kGemmaCallClose);
            holds_close_ = true;
            continue;
        }
        if (!read && holds_close_) {
            region_.append(kGemmaCallClose);
            read_without_quotes();
            continue;
        }
        in_call_     = false;
        holds_close_ = false;
        // A marker pair with nothing in it is dropped: it names no call and holds no text.
        if (seeded_bytes_ != 0 || text_.in_code() ||
            region_.find_first_not_of(" \t\r\n") != std::string::npos) {
            text_.close_call(read, std::string_view(region_).substr(seeded_bytes_), kGemmaCallClose,
                             pending_, {published, calls_, diagnostics_});
        }
        region_.clear();
        seeded_bytes_ = 0;
    }
}

bool GemmaToolCallDecoder::read_call(bool ended) {
    GeneratedToolCall call;
    bool repaired = false;
    if (!parse_gemma_call(region_, call, ended ? &repaired : nullptr)) { return false; }
    calls_.push_back(std::move(call));
    ++diagnostics_.structured_call_count;
    if (repaired) { count_repaired_call(diagnostics_); }
    return true;
}

void GemmaToolCallDecoder::read_without_quotes() {
    pending_.insert(0, region_, seeded_bytes_);
    region_.resize(seeded_bytes_);
    holds_close_ = false;
    quotes_      = false;
}

GemmaToolCallDecoder::Terminal GemmaToolCallDecoder::finish(bool ended_by_model) {
    Terminal out;
    if (in_call_) {
        region_.append(std::exchange(pending_, {}));
        bool read = read_call(ended_by_model);
        if (!read && holds_close_ && ended_by_model) {
            read_without_quotes();
            out.content = feed({});
            if (in_call_) {
                region_.append(std::exchange(pending_, {}));
                read = read_call(ended_by_model);
            }
        }
        // A forced turn that ends after the arguments closed is a complete call missing only its
        // closing marker. Supplying that marker invents no argument byte; anything less complete
        // does not parse and stays text.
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
    quotes_         = true;
    out.tool_calls  = std::move(calls_);
    out.diagnostics = diagnostics_;
    return out;
}

} // namespace ninfer::models::qwen3_5::frontend
