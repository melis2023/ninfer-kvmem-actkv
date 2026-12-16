#pragma once

// Banned scripts: Unicode scripts whose letters the generated text never contains.
//
// A code point belongs to the script its Script property names (Unicode 17, Scripts.txt), so the
// signs that several scripts share (Common: digits, punctuation, CJK punctuation, the long vowel
// mark ー; Inherited: combining marks) belong to none and stay allowed. The text of a generation
// is the bytes of its tokens in order; a special token has none. A token is banned when its bytes
// hold a code point of a banned script, or end inside a code point that bytes after them could
// make one of a banned script (a byte-level piece of a character). Bytes at a token's start that
// end a code point an earlier token began need no check: that token was allowed, so no way of
// ending its code point gives a banned one. The bans therefore do not depend on the text before a
// token, and one mask serves every position.

#include "ninfer/base.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

inline constexpr std::size_t kMaximumBannedScripts = 32;

// The scripts a request bans, by their Unicode long names (Han, Hiragana, Cyrillic), ascending and
// without repeats. Each entry is a Script value's long name or four-letter code in any case, with
// spaces or hyphens for underscores; `Katakana_Or_Hiragana` (Hrkt) names Hiragana and Katakana, and
// `CJK` names Han, Hiragana, Katakana, Hangul and Bopomofo. Throws std::invalid_argument for an
// unknown name, Common, Inherited or Unknown, or more than kMaximumBannedScripts entries.
[[nodiscard]] std::vector<std::string> normalize_banned_scripts(std::span<const std::string> names);

// A set of scripts by their ids in the Unicode table.
using ScriptSet = std::array<bool, 256>;

// The set of scripts that normalize_banned_scripts() returned.
[[nodiscard]] ScriptSet script_set(std::span<const std::string> scripts);

// Whether a token of these bytes is banned (see the file comment).
[[nodiscard]] bool writes_banned_script(std::string_view bytes, const ScriptSet& scripts) noexcept;

// The tokens a list of scripts bans: a mask of the vocabulary, bit t % 32 of word t / 32 set for
// a banned token t.
class BannedTokens {
public:
    BannedTokens(std::vector<std::string> scripts, std::vector<std::uint32_t> bits,
                 std::size_t vocab_size)
        : scripts_(std::move(scripts)), bits_(std::move(bits)), vocab_size_(vocab_size) {}

    [[nodiscard]] bool banned(TokenId token) const noexcept {
        return token >= 0 && static_cast<std::size_t>(token) < vocab_size_ &&
               ((bits_[static_cast<std::size_t>(token) / 32] >> (token % 32)) & 1U) != 0;
    }
    // Clears the bit of every banned token in a mask of at least vocab_size() bits.
    void clear_banned(std::span<std::uint32_t> mask) const noexcept {
        for (std::size_t word = 0; word < bits_.size() && word < mask.size(); ++word) {
            mask[word] &= ~bits_[word];
        }
    }
    [[nodiscard]] std::size_t vocab_size() const noexcept { return vocab_size_; }
    [[nodiscard]] const std::vector<std::string>& scripts() const noexcept { return scripts_; }

private:
    std::vector<std::string> scripts_;
    std::vector<std::uint32_t> bits_;
    std::size_t vocab_size_ = 0;
};

// A vocabulary's tokens as text, and the masks of the script lists its requests ban: the last few
// lists are kept, since a client or the server's default sends the same list with every request.
class BannedScriptsVocabulary {
public:
    // One entry per token id: its bytes, or empty for a token without text.
    explicit BannedScriptsVocabulary(std::vector<std::string> token_text)
        : text_(std::move(token_text)) {}

    // The mask of scripts that normalize_banned_scripts() returned.
    [[nodiscard]] std::shared_ptr<const BannedTokens>
    tokens(const std::vector<std::string>& scripts) const;

private:
    static constexpr std::size_t kCachedMasks = 8;
    std::vector<std::string> text_;
    mutable std::mutex mutex_;
    mutable std::vector<std::shared_ptr<const BannedTokens>> cache_; // most recent first
};

} // namespace ninfer::text
