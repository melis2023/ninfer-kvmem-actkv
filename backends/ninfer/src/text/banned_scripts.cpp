#include "text/banned_scripts.h"

#include "text/unicode_scripts.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace ninfer::text {
namespace {

namespace us = unicode_scripts;

// Lower case, with spaces and hyphens as underscores.
std::string fold(std::string_view name) {
    std::string out(name);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
        if (c == ' ' || c == '-') { c = '_'; }
    }
    return out;
}

// The id of the script whose long name is `name`.
std::uint8_t id_of(std::string_view name) {
    for (std::size_t id = 0; id < std::size(us::scripts); ++id) {
        if (us::scripts[id].name == name) { return static_cast<std::uint8_t>(id); }
    }
    throw std::logic_error("script missing from the Unicode table: " + std::string(name));
}

// The long names an entry stands for; empty for an unknown entry.
std::vector<std::string_view> names_of(std::string_view entry) {
    const std::string folded = fold(entry);
    if (folded == "cjk") { return {"Bopomofo", "Han", "Hangul", "Hiragana", "Katakana"}; }
    if (folded == "hrkt" || folded == "katakana_or_hiragana") { return {"Hiragana", "Katakana"}; }
    for (const us::Script& script : us::scripts) {
        if (fold(script.code) == folded || fold(script.name) == folded) { return {script.name}; }
    }
    for (const us::Alias& alias : us::aliases) {
        if (fold(alias.alias) == folded) { return {us::scripts[alias.script].name}; }
    }
    return {};
}

// The script of a code point.
std::uint8_t script_of(std::int32_t codepoint) noexcept {
    static const std::uint8_t unknown = id_of("Unknown");
    const auto* const end = std::end(us::ranges);
    const auto* const at  = std::lower_bound(
        std::begin(us::ranges), end, codepoint,
        [](const us::Range& range, std::int32_t value) { return range.last < value; });
    return at != end && at->first <= codepoint ? at->script : unknown;
}

// Whether a code point in [first, last] belongs to a banned script.
bool any_banned(std::int32_t first, std::int32_t last, const ScriptSet& scripts) noexcept {
    const auto* const end = std::end(us::ranges);
    for (const auto* at = std::lower_bound(
             std::begin(us::ranges), end, first,
             [](const us::Range& range, std::int32_t value) { return range.last < value; });
         at != end && at->first <= last; ++at) {
        if (scripts[at->script]) { return true; }
    }
    return false;
}

bool continuation(unsigned char byte) noexcept { return (byte & 0xC0U) == 0x80U; }

// The bytes of the UTF-8 sequence a lead byte begins, or 0 for a byte that begins none.
std::size_t sequence_bytes(unsigned char lead) noexcept {
    if (lead < 0x80U) { return 1; }
    if ((lead & 0xE0U) == 0xC0U) { return 2; }
    if ((lead & 0xF0U) == 0xE0U) { return 3; }
    if ((lead & 0xF8U) == 0xF0U) { return 4; }
    return 0;
}

} // namespace

std::vector<std::string> normalize_banned_scripts(std::span<const std::string> names) {
    if (names.size() > kMaximumBannedScripts) {
        throw std::invalid_argument("banned_scripts holds more than " +
                                    std::to_string(kMaximumBannedScripts) + " entries");
    }
    std::vector<std::string> out;
    for (const std::string& entry : names) {
        const std::vector<std::string_view> found = names_of(entry);
        if (found.empty()) {
            throw std::invalid_argument("banned_scripts names an unknown script: '" + entry + "'");
        }
        for (const std::string_view name : found) {
            if (name == "Common" || name == "Inherited" || name == "Unknown") {
                throw std::invalid_argument("banned_scripts cannot ban " + std::string(name) +
                                            ": its signs belong to no one script");
            }
            out.emplace_back(name);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

ScriptSet script_set(std::span<const std::string> scripts) {
    ScriptSet set{};
    for (const std::string& name : scripts) { set[id_of(name)] = true; }
    return set;
}

bool writes_banned_script(std::string_view bytes, const ScriptSet& scripts) noexcept {
    const std::size_t n = bytes.size();
    std::size_t i       = 0;
    // A byte that begins no sequence, such as one that ends a code point an earlier token began,
    // writes nothing.
    while (i < n) {
        const auto lead         = static_cast<unsigned char>(bytes[i]);
        const std::size_t total = sequence_bytes(lead);
        if (total == 0) {
            ++i;
            continue;
        }
        std::size_t have = 1;
        while (have < total && i + have < n &&
               continuation(static_cast<unsigned char>(bytes[i + have]))) {
            ++have;
        }
        if (have < total && i + have < n) {
            // A broken sequence writes no code point.
            i += have;
            continue;
        }
        // The code point, or with the token ending inside it the range of those it can become.
        static constexpr std::uint32_t kLeadMask[] = {0, 0x7FU, 0x1FU, 0x0FU, 0x07U};
        std::uint32_t low = lead & kLeadMask[total], high = low;
        for (std::size_t k = 1; k < total; ++k) {
            const std::uint32_t next =
                k < have ? static_cast<unsigned char>(bytes[i + k]) & 0x3FU : 0x00U;
            low  = low << 6U | next;
            high = high << 6U | (k < have ? next : 0x3FU);
        }
        static constexpr std::uint32_t kFirst[] = {0, 0, 0x80U, 0x800U, 0x10000U};
        low  = std::max(low, kFirst[total]);
        high = std::min(high, 0x10FFFFU);
        if (low <= high && (low == high ? scripts[script_of(static_cast<std::int32_t>(low))]
                                        : any_banned(static_cast<std::int32_t>(low),
                                                     static_cast<std::int32_t>(high), scripts))) {
            return true;
        }
        i += have;
    }
    return false;
}

std::shared_ptr<const BannedTokens>
BannedScriptsVocabulary::tokens(const std::vector<std::string>& scripts) const {
    std::lock_guard lock(mutex_);
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if ((*it)->scripts() == scripts) {
            std::rotate(cache_.begin(), it, it + 1);
            return cache_.front();
        }
    }
    const ScriptSet set = script_set(scripts);
    std::vector<std::uint32_t> bits((text_.size() + 31) / 32, 0);
    for (std::size_t token = 0; token < text_.size(); ++token) {
        if (!text_[token].empty() && writes_banned_script(text_[token], set)) {
            bits[token / 32] |= 1U << (token % 32);
        }
    }
    auto made = std::make_shared<const BannedTokens>(scripts, std::move(bits), text_.size());
    cache_.insert(cache_.begin(), made);
    if (cache_.size() > kCachedMasks) { cache_.pop_back(); }
    return made;
}

} // namespace ninfer::text
