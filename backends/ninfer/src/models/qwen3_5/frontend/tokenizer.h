#pragma once

#include "models/qwen3_5/frontend/sampled_runs.h"
#include "text/byte_span.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
    // Replies whose own tokens stand in for the tokenizer's where the text is theirs. With it a
    // complete encoding also reports its last run (BoundaryEncodedText::open_run).
    SampledRuns* sampled = nullptr;
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

struct BpeMergeRule {
    int rank   = 0;
    int result = -1;
};

struct BpeMergeEntry {
    std::uint64_t key = 0;
    int rank          = 0;
    int result        = -1;
};

// Merge table of the BPE encoder, open addressed with linear probing.
//
// Pairs outside the initial ASCII index use the general merge table. It stores
// one power-of-two array of 16-byte entries instead of a bucket array plus one heap node
// per rule. A hit reads a single cache line rather than following a pointer chase.
// The whole structure is smaller than the
// equivalent std::unordered_map even at a load factor below one half.
//
// The invariant that makes an empty slot recognisable is result < 0. Token ids come from
// parse_token_id, which rejects anything negative, so a stored rule always has result >= 0.
class BpeMergeTable {
public:
    // Sizes the table for rule_count rules. Capacity is the smallest power of two above
    // twice that count, so at least half of the slots stay empty and every probe chain ends.
    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2U) { capacity <<= 1U; }
        slots_.assign(capacity, BpeMergeEntry{});
        ascii_pairs_.clear();
        mask_ = capacity - 1U;
    }

    // Returns false when the key is already present, which is how the loader detects a
    // duplicate pair in model.merges.
    bool insert(std::uint64_t key, BpeMergeRule rule) {
        std::uint64_t index = mix(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) { return false; }
            index = (index + 1U) & mask_;
        }
        slots_[index] = BpeMergeEntry{.key = key, .rank = rule.rank, .result = rule.result};
        return true;
    }

    [[nodiscard]] const BpeMergeEntry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = mix(key) & mask_;
        while (true) {
            const BpeMergeEntry& entry = slots_[index];
            if (entry.result < 0) { return nullptr; }
            if (entry.key == key) { return &entry; }
            index = (index + 1U) & mask_;
        }
    }

    // First-round pairs of ASCII bytes are dense enough to index directly.
    // Entries describe candidates only. Their rank still competes with all
    // other pairs, including those created by earlier merges.
    void index_ascii(const std::array<int, 256>& byte_ids);

    [[nodiscard]] const BpeMergeRule& ascii_pair(unsigned char left, unsigned char right) const {
        return ascii_pairs_[left * 128 + right];
    }

private:
    // splitmix64 finalizer. A key is two token ids packed into one word, so its low bits
    // alone would cluster badly across a power-of-two slot count.
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    std::vector<BpeMergeRule> ascii_pairs_;
    // One empty slot by default, so find() on a default-constructed table terminates.
    std::vector<BpeMergeEntry> slots_ = std::vector<BpeMergeEntry>(1);
    std::uint64_t mask_               = 0;
};

struct TokenBoundaryResult {
    // exact_frontier is present when the byte marker is also a boundary in the complete token
    // stream. stable_frontier retains only a normalization- and pre-tokenization-complete prefix.
    std::optional<std::size_t> exact_frontier;
    std::size_t stable_frontier = 0;
};

struct BoundaryEncodedText {
    std::vector<int> input_ids;
    std::vector<TokenBoundaryResult> boundaries;
    std::optional<OpenRun> open_run;
    // The tokens taken from EncodeOptions::sampled.
    std::size_t sampled_tokens = 0;
};

class OrdinaryRunCache;
struct TokenizerVocabulary;

// The pre-tokenizer of a byte-level tokenizer: Qwen's one split, Flint's or DeepSeek's three
// (digits in groups of up to three, CJK runs, then o200k's words or DeepSeek's), or o200k_base's
// one (Inkling 2: its words, digits in groups of up to three).
enum class ByteLevelSplit : std::uint8_t { Qwen, Flint, DeepSeek, O200k, Tekken };

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    // Literal spans suppress added-token recognition without splitting ordinary NFC/BPE runs.
    BoundaryEncodedText
    encode_with_boundaries(std::string_view text, std::span<const std::size_t> byte_boundaries,
                           EncodeOptions options                         = {},
                           std::span<const text::ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept;

    [[nodiscard]] std::size_t vocab_size() const noexcept;

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    // Whether encoding text can produce this token as an added token, special or not.
    [[nodiscard]] bool is_added_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

    // SentencePiece-style BPE (Gemma 4): spaces become U+2581, the whole text between added tokens
    // is one BPE word over code points, and a code point outside the vocabulary falls back to its
    // <0xXX> byte tokens. False for the byte-level Qwen tokenizer.
    [[nodiscard]] bool sentencepiece() const noexcept;

private:
    std::shared_ptr<const TokenizerVocabulary> vocabulary_;
    // Keep prompt text local to this tokenizer and its copies. The vocabulary cache
    // outlives model unload and must never retain these runs.
    std::shared_ptr<OrdinaryRunCache> run_cache_;
};

} // namespace ninfer::models::qwen3_5::frontend
