#pragma once

#include "ninfer/base.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// The tokens of decimal digits, by token and by text. A tokenizer writes a number as single digits
// (Qwen, Gemma), or in groups of three counted from its left end (o200k, DeepSeek, Flint) or from
// its right one (Tekken v15).
class DigitTokens {
public:
    DigitTokens() = default;

    // `bytes(id)` gives a token's text, empty for an id the vocabulary skips, `encode(text)` a
    // text's tokens, and `vocabulary` is one past the last token. The tokens of "1000" show the
    // grouping; one of another kind leaves no digit tokens. Of several tokens with one text
    // (Gemma's byte tokens come before its digits) the tokenizer writes the one `encode` gives.
    template<class Bytes, class Encode>
    DigitTokens(TokenId vocabulary, Bytes&& bytes, Encode&& encode) {
        const std::vector<TokenId> thousand = encode(std::string_view("1000"));
        const auto size = [&](std::size_t i) { return std::string_view(bytes(thousand[i])).size(); };
        if (thousand.size() == 4) {
            group_ = 1;
        } else if (thousand.size() == 2 && size(0) + size(1) == 4 && size(0) != 2) {
            group_ = 3;
            right_ = size(0) == 1;
        } else {
            return;
        }
        for (TokenId id = 0; id < vocabulary; ++id) {
            const std::string digits(bytes(id));
            if (digits.empty() || digits.size() > group_ ||
                !std::all_of(digits.begin(), digits.end(),
                             [](char c) { return c >= '0' && c <= '9'; })) {
                continue;
            }
            TokenId& known = tokens_[slot(digits)];
            if (known != kNone) {
                const std::vector<TokenId> written = encode(std::string_view(digits));
                if (written.size() != 1 || written.front() != id) { continue; }
                texts_[std::size_t(known)] = {};
            }
            known = id;
            if (texts_.size() <= std::size_t(id)) { texts_.resize(std::size_t(id) + 1); }
            Text& entry = texts_[std::size_t(id)];
            entry.size  = std::uint8_t(digits.size());
            std::copy(digits.begin(), digits.end(), entry.digits.begin());
        }
    }

    // A token's digits, empty for any other token.
    [[nodiscard]] std::string_view digits(TokenId id) const noexcept {
        if (id < 0 || std::size_t(id) >= texts_.size()) { return {}; }
        const Text& entry = texts_[std::size_t(id)];
        return {entry.digits.data(), entry.size};
    }

    // The tokens of a number, as the tokenizer writes it; none where the vocabulary lacks one.
    void write(std::string_view number, std::vector<TokenId>& out) const {
        out.clear();
        std::size_t head = right_ && group_ != 0 ? number.size() % group_ : 0;
        while (!number.empty() && group_ != 0) {
            const std::string_view part = number.substr(0, head != 0 ? head : group_);
            const TokenId token         = tokens_[slot(part)];
            if (token == kNone) {
                out.clear();
                return;
            }
            out.push_back(token);
            number.remove_prefix(part.size());
            head = 0;
        }
    }

private:
    static constexpr TokenId kNone       = -1;
    static constexpr std::size_t kDigits = 3;

    struct Text {
        std::array<char, kDigits> digits{};
        std::uint8_t size = 0;
    };

    // One digit at 0, two at 10, three at 110.
    static std::size_t slot(std::string_view digits) noexcept {
        std::size_t value = 0;
        for (const char c : digits) { value = 10 * value + std::size_t(c - '0'); }
        return value + (digits.size() == 1 ? 0 : digits.size() == 2 ? 10 : 110);
    }

    std::array<TokenId, 1110> tokens_ = [] {
        std::array<TokenId, 1110> none{};
        none.fill(kNone);
        return none;
    }();
    std::vector<Text> texts_;
    std::size_t group_ = 0;
    bool right_        = false;
};

// Drafting of a table's next rows. Generated tables, numbered lists and JSON arrays repeat a row
// whose numbers count on (ids, multiples), whose words come round (alpha, beta, alpha, beta) and
// whose other tokens stay. A context lookup proposes the row before with its old numbers and loses
// the round at the first of them; this reads the tail as columns and continues each.
//
// The tail is cut into items: a run of digit tokens is one number, any other token is itself, so a
// column keeps its place when 99 becomes 100. A row length holds when the last item and every other
// one of the last row, at least kRight of them, are what the rows before them predict; a column
// that they do not predict (free text) may take up to half of the row and ends the proposal. The
// proposal is one-hot and verified like a lookup's, so a wrong one costs time and never a token.
class SeriesDraft {
public:
    // Up to `most` tokens after `ledger`'s last one; 0 without a row that holds or when the
    // proposal would end before `least` tokens. `*length`: the tokens of the ledger's last row.
    static std::uint32_t propose(std::span<const TokenId> ledger, const DigitTokens& digits,
                                 std::uint32_t least, std::uint32_t most, TokenId* out,
                                 std::size_t* length = nullptr) {
        if (most == 0 || out == nullptr || ledger.size() < 4 * kRight) { return 0; }
        std::array<Item, kItems> items;
        const auto [count, last] = read(ledger, digits, items);
        // A number at the end may still be growing: it is predicted, not counted on.
        const bool open        = count != 0 && items[count - 1].number;
        const std::size_t done = count - (open ? 1 : 0);
        const auto begun = open ? ledger.last(last) : std::span<const TokenId>();
        // The row that goes on the longest: a shorter one may hold for a few tokens within it.
        std::vector<TokenId> longest, rows;
        std::size_t held = 0;
        for (std::size_t row = 1;
             row <= kRow && 3 * row + kRight <= done && longest.size() < most; ++row) {
            if (!holds(std::span(items).first(done), row)) { continue; }
            write(std::span(items).first(done), row, digits, begun, most, rows);
            if (rows.size() > longest.size()) {
                longest.swap(rows);
                held = row;
            }
        }
        if (longest.empty() || longest.size() < std::min(least, most)) { return 0; }
        if (length != nullptr) {
            *length = 0;
            for (const Item& item : std::span(items).first(count).last(held)) {
                *length += item.tokens;
            }
        }
        std::copy(longest.begin(), longest.end(), out);
        return static_cast<std::uint32_t>(longest.size());
    }

private:
    static constexpr std::size_t kItems  = 1024; // the tail read, in items and in tokens
    static constexpr std::size_t kRow    = 256;  // the longest row, in items
    static constexpr std::size_t kRight  = 8;    // predictions that must have been right
    static constexpr std::size_t kCycle  = 4;    // the longest cycle of a column's words, in rows
    static constexpr std::size_t kPlaces = 18;   // the digits of the longest number

    struct Item {
        std::int64_t value   = 0; // the number, else the token
        std::uint16_t tokens = 1;
        std::uint8_t width   = 0; // the digits of a number that starts with a zero, else 0
        bool number          = false;
        bool known           = true; // false: nothing predicts it, and it predicts nothing

        [[nodiscard]] bool operator==(const Item& other) const noexcept {
            return known && other.known && value == other.value && width == other.width &&
                   number == other.number;
        }
    };

    // The items of the ledger's tail and the tokens of the last one.
    static std::pair<std::size_t, std::size_t> read(std::span<const TokenId> ledger,
                                                    const DigitTokens& digits,
                                                    std::array<Item, kItems>& items) {
        auto tail = ledger.last(std::min(ledger.size(), kItems));
        // Not from the middle of a number.
        while (!tail.empty() && tail.size() < ledger.size() && !digits.digits(tail[0]).empty()) {
            tail = tail.subspan(1);
        }
        std::size_t count = 0, begin = 0;
        for (std::size_t i = 0; i < tail.size();) {
            begin                 = i;
            std::string_view part = digits.digits(tail[i]);
            Item item;
            if (part.empty()) {
                item.value = tail[i++];
            } else {
                item.number       = true;
                const bool padded = part.front() == '0';
                std::size_t places = 0;
                for (; !part.empty(); part = ++i < tail.size() ? digits.digits(tail[i])
                                                               : std::string_view()) {
                    places += part.size();
                    if (places > kPlaces) {
                        item.known = false;
                        continue;
                    }
                    for (const char c : part) { item.value = 10 * item.value + (c - '0'); }
                }
                if (padded && places > 1 && item.known) { item.width = std::uint8_t(places); }
                item.tokens = std::uint16_t(i - begin);
            }
            items[count++] = item;
        }
        return {count, tail.size() - begin};
    }

    // Item k of a sequence whose rows have `row` items, from the rows before it.
    static Item predict(std::span<const Item> items, std::size_t k, std::size_t row) {
        const auto above = [&](std::size_t rows) -> const Item& { return items[k - rows * row]; };
        const std::size_t rows = k / row;
        if (rows >= 2 && above(1) == above(2)) {
            if (rows < 3 || above(3) == above(1)) { return above(1); }
        }
        if (rows >= 3 && above(1).number && above(2).number && above(3).number && above(1).known &&
            above(2).known && above(3).known) {
            const std::int64_t step = above(1).value - above(2).value;
            if (step == above(2).value - above(3).value && above(1).value + step >= 0) {
                Item next = above(1);
                next.value += step;
                return next;
            }
        }
        for (std::size_t cycle = 2; cycle <= kCycle && 2 * cycle <= rows; ++cycle) {
            std::size_t same = 1;
            while (same <= cycle && above(same) == above(same + cycle)) { ++same; }
            if (same > cycle) { return above(cycle); }
        }
        return {.known = false};
    }

    static bool holds(std::span<const Item> items, std::size_t row) {
        const std::size_t checked = std::max(row, kRight);
        std::size_t right = 0, unknown = 0;
        for (std::size_t i = 1; i <= checked; ++i) {
            const Item next = predict(items, items.size() - i, row);
            if (!next.known) {
                if (i == 1 || 2 * ++unknown > row) { return false; }
            } else if (next == items[items.size() - i]) {
                ++right;
            } else {
                return false;
            }
        }
        return right >= kRight;
    }

    // The items after `read`, a predicted one standing for the rows above the next. A number whose
    // first tokens are `begun` goes on where they begin the predicted one.
    static void write(std::span<const Item> read, std::size_t row, const DigitTokens& digits,
                      std::span<const TokenId> begun, std::uint32_t most,
                      std::vector<TokenId>& out) {
        out.clear();
        std::vector<Item> items(read.begin(), read.end());
        std::vector<TokenId> number;
        while (out.size() < most) {
            const Item next = predict(items, items.size(), row);
            if (!next.known || (!next.number && !begun.empty())) { break; }
            items.push_back(next);
            if (!next.number) {
                out.push_back(static_cast<TokenId>(next.value));
                continue;
            }
            std::array<char, 24> text{};
            const auto end = std::to_chars(text.data(), text.data() + text.size(), next.value);
            std::string whole(text.data(), end.ptr);
            if (whole.size() < next.width) { whole.insert(0, next.width - whole.size(), '0'); }
            digits.write(whole, number);
            std::span<const TokenId> rest(number);
            if (rest.empty() || rest.size() < begun.size() ||
                !std::equal(begun.begin(), begun.end(), rest.begin())) {
                break;
            }
            rest  = rest.subspan(begun.size());
            begun = {};
            rest  = rest.first(std::min<std::size_t>(rest.size(), most - out.size()));
            out.insert(out.end(), rest.begin(), rest.end());
        }
    }
};

} // namespace ninfer::runtime
