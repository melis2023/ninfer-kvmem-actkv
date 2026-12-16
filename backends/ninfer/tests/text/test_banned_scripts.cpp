// Banned scripts (banned_scripts) as token masks. Oracles: the Script property of known code points
// from the Unicode charts; for every code point, its script read from a table filled by one sweep
// over the generated ranges (not the lookup under test), so that a token of exactly that code
// point is banned when its script is; and for every proper prefix of a UTF-8 sequence, a token
// ending in it is banned exactly when some valid code point it begins, decoded here, is of a
// banned script. Then the masks of a request: every column keeps the banned tokens out, a banned
// draft leaves the columns after it unrestricted, accept() refuses a banned token, and banned words
// add to the bans.

#include "text/bad_words.h"
#include "text/banned_scripts.h"
#include "text/structured_output.h"
#include "text/unicode_scripts.h"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ninfer::TokenId;
using namespace ninfer::text;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string utf8(std::uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return out;
}

std::vector<std::string> names(std::initializer_list<const char*> list) {
    return {list.begin(), list.end()};
}

// The script id of every code point, by one sweep over the ranges.
std::vector<std::uint8_t> script_table() {
    namespace us = unicode_scripts;
    std::uint8_t unknown = 0;
    for (std::size_t id = 0; id < std::size(us::scripts); ++id) {
        if (us::scripts[id].name == "Unknown") { unknown = static_cast<std::uint8_t>(id); }
    }
    std::vector<std::uint8_t> table(0x110000, unknown);
    for (const us::Range& range : us::ranges) {
        for (std::int32_t cp = range.first; cp <= range.last; ++cp) { table[cp] = range.script; }
    }
    return table;
}

void test_normalize() {
    expect(normalize_banned_scripts(names({"han"})) == names({"Han"}), "a long name in lower case");
    expect(normalize_banned_scripts(names({"HANI", "Cyrl"})) == names({"Cyrillic", "Han"}),
           "four-letter codes, sorted");
    expect(normalize_banned_scripts(names({"CJK"})) ==
               names({"Bopomofo", "Han", "Hangul", "Hiragana", "Katakana"}),
           "CJK");
    expect(normalize_banned_scripts(names({"katakana-or-hiragana", "Hiragana"})) ==
               names({"Hiragana", "Katakana"}),
           "Katakana_Or_Hiragana, repeats once");
    expect(normalize_banned_scripts(names({"old italic"})) == names({"Old_Italic"}),
           "spaces for underscores");
    expect(normalize_banned_scripts(names({"Qaac"})) == names({"Coptic"}), "an older alias");
    for (const char* bad : {"Common", "zyyy", "Inherited", "Qaai", "Unknown", "Klingon", ""}) {
        bool refused = false;
        try {
            (void)normalize_banned_scripts(names({bad}));
        } catch (const std::invalid_argument&) { refused = true; }
        expect(refused, std::string("refused: '") + bad + "'");
    }
    bool refused = false;
    try {
        (void)normalize_banned_scripts(std::vector<std::string>(33, "Han"));
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "more than 32 entries refused");
}

void test_known_code_points() {
    const ScriptSet cjk      = script_set(normalize_banned_scripts(names({"CJK"})));
    const ScriptSet cyrillic = script_set(normalize_banned_scripts(names({"Cyrillic"})));
    struct Known {
        std::uint32_t cp;
        bool in_cjk, in_cyrillic;
    };
    for (const Known& k : {Known{0x4E2D, true, false},   // 中 Han
                           Known{0x3005, true, false},   // 々 Han
                           Known{0x20000, true, false},  // CJK Ext B
                           Known{0x3042, true, false},   // あ Hiragana
                           Known{0x30A2, true, false},   // ア Katakana
                           Known{0xAC00, true, false},   // 가 Hangul
                           Known{0x3105, true, false},   // ㄅ Bopomofo
                           Known{0x30FC, false, false},  // ー Common
                           Known{0x3001, false, false},  // 、 Common
                           Known{0xFF01, false, false},  // ！ Common
                           Known{0x1F600, false, false}, // 😀 Common
                           Known{0x0416, false, true},   // Ж Cyrillic
                           Known{0x0436, false, true},   // ж Cyrillic
                           Known{0x0301, false, false},  // combining acute, Inherited
                           Known{0x0041, false, false}}) {
        const std::string bytes = utf8(k.cp);
        expect(writes_banned_script(bytes, cjk) == k.in_cjk, "CJK ban of U+" + std::to_string(k.cp));
        expect(writes_banned_script(bytes, cyrillic) == k.in_cyrillic,
               "Cyrillic ban of U+" + std::to_string(k.cp));
    }
}

void test_every_code_point_and_prefix() {
    const std::vector<std::uint8_t> table = script_table();
    for (const auto& list : {names({"CJK"}), names({"Cyrillic"}), names({"Han"}),
                             names({"Hiragana"}), names({"Arabic", "Greek"})}) {
        const ScriptSet set = script_set(normalize_banned_scripts(list));
        const std::string label = list.front();
        std::size_t wrong = 0;
        for (std::uint32_t cp = 0; cp < 0x110000; ++cp) {
            if (cp >= 0xD800 && cp <= 0xDFFF) { continue; }
            wrong += writes_banned_script(utf8(cp), set) != set[table[cp]];
        }
        expect(wrong == 0, label + ": " + std::to_string(wrong) + " code points misjudged");
        // Every proper prefix of a sequence: banned when a valid code point it begins is.
        wrong = 0;
        static constexpr std::uint32_t kFirst[] = {0, 0, 0x80, 0x800, 0x10000};
        for (std::uint32_t lead = 0xC2; lead <= 0xF4; ++lead) {
            const std::size_t total = lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
            for (std::size_t have = 1; have < total; ++have) {
                const std::size_t given = have - 1, rest = total - have;
                for (std::uint32_t head = 0; head < (1U << (6 * given)); ++head) {
                    std::string prefix(1, static_cast<char>(lead));
                    for (std::size_t k = 0; k < given; ++k) {
                        prefix += static_cast<char>(0x80 | ((head >> (6 * (given - 1 - k))) & 0x3F));
                    }
                    bool any = false;
                    for (std::uint32_t tail = 0; tail < (1U << (6 * rest)) && !any; ++tail) {
                        std::uint32_t cp = lead & (total == 2 ? 0x1F : total == 3 ? 0x0F : 0x07);
                        cp = (cp << (6 * given)) | head;
                        cp = (cp << (6 * rest)) | tail;
                        if (cp < kFirst[total] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                            continue;
                        }
                        any = set[table[cp]];
                    }
                    wrong += writes_banned_script(prefix, set) != any;
                    // After text, and after a code point an earlier token began.
                    wrong += writes_banned_script("a" + prefix, set) != any;
                    wrong += writes_banned_script("\x80\x80" + prefix, set) != any;
                }
            }
        }
        expect(wrong == 0, label + ": " + std::to_string(wrong) + " prefixes misjudged");
    }
}

void test_tokens() {
    const ScriptSet han = script_set(normalize_banned_scripts(names({"Han"})));
    expect(writes_banned_script("a\xE4\xB8\xAD" "b", han), "a Han letter inside a token");
    expect(writes_banned_script("ok\xE4", han), "a token ending where a Han letter may follow");
    expect(!writes_banned_script("\xB8\xAD", han), "bytes ending an earlier token's code point");
    expect(writes_banned_script("\xAD\xE4\xB8\xAD", han), "a Han letter after those bytes");
    expect(!writes_banned_script("\xE4" "a", han), "a broken sequence writes nothing");
    expect(!writes_banned_script("\xD0\xBF\xD1\x80\xD0\xB8", han), "Cyrillic under a Han ban");
    expect(!writes_banned_script("\xE3\x81", han), "a Hiragana-only prefix under a Han ban");
    expect(!writes_banned_script("", han), "no text");
}

// Tokens: 0 "a", 1 "中", 2 "\xE4", 3 "\xB8\xAD", 4 "ア", 5 "ー", 6 "<b", 7 "ad", 8 special.
std::vector<std::string> vocabulary() {
    return {"a", "\xE4\xB8\xAD", "\xE4", "\xB8\xAD", "\xE3\x82\xA2", "\xE3\x83\xBC", "<b", "ad",
            ""};
}

bool allowed(const std::vector<std::uint32_t>& masks, std::size_t column, TokenId token) {
    return (masks[column] >> token) & 1U;
}

void test_masks() {
    const BannedScriptsVocabulary vocabulary_masks(vocabulary());
    const auto cjk = vocabulary_masks.tokens(normalize_banned_scripts(names({"CJK"})));
    expect(vocabulary_masks.tokens(normalize_banned_scripts(names({"CJK"}))) == cjk,
           "the same list's mask is kept");
    for (TokenId t = 0; t < 9; ++t) {
        expect(cjk->banned(t) == (t == 1 || t == 2 || t == 4), "CJK mask of token " + std::to_string(t));
    }
    auto state = GrammarState::with_banned_tokens(nullptr, cjk);
    expect(!state->has_grammar(), "a state that only bans scripts has no grammar");
    // Drafts: "a", "ア" (banned), "a": the columns after the banned draft are unrestricted.
    std::vector<std::uint32_t> masks(4);
    state->fill_masks(masks, std::vector<TokenId>{0, 4, 0});
    for (std::size_t column = 0; column < 2; ++column) {
        expect(!allowed(masks, column, 1) && !allowed(masks, column, 2) &&
                   !allowed(masks, column, 4) && allowed(masks, column, 3) &&
                   allowed(masks, column, 5) && allowed(masks, column, 8),
               "column " + std::to_string(column) + " keeps the banned tokens out");
    }
    expect(allowed(masks, 2, 1) && allowed(masks, 3, 4), "columns after a banned draft are free");
    state->accept(std::vector<TokenId>{0, 5, 3});
    bool refused = false;
    try {
        state->accept(std::vector<TokenId>{1});
    } catch (const GrammarViolation&) { refused = true; }
    expect(refused, "accept() refuses a banned token");
    expect(state->accepted_tokens() == 3, "a refused token is not accepted");

    // Banned words add to the bans: "<bad" is written by "<b" then "ad".
    const BadWordsVocabulary words(vocabulary());
    auto both = GrammarState::with_bad_words(
        GrammarState::with_banned_tokens(nullptr, cjk),
        words.filter(normalize_bad_words(std::vector<std::string>{"<bad"})));
    both->accept(std::vector<TokenId>{6});
    std::vector<std::uint32_t> one(1);
    both->fill_masks(one, {});
    expect(!allowed(one, 0, 7) && !allowed(one, 0, 1) && allowed(one, 0, 0),
           "banned words and scripts mask together");
}

} // namespace

int main() {
    try {
        test_normalize();
        test_known_code_points();
        test_every_code_point_and_prefix();
        test_tokens();
        test_masks();
    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "PASS banned_scripts\n"; }
    return failures == 0 ? 0 : 1;
}
