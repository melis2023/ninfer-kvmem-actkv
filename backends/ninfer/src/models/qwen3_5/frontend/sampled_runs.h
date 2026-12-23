#pragma once

#include "ninfer/base.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

class Tokenizer;

// FNV-1a over a text that grows: the pieces it was added in do not matter.
class TextHash {
public:
    void add(std::string_view text) noexcept {
        for (const char byte : text) {
            value_ = (value_ ^ static_cast<unsigned char>(byte)) * 0x100000001b3ULL;
        }
    }
    [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
    std::uint64_t value_ = 0xcbf29ce484222325ULL;
};

// A model can spell a text in other tokens than the tokenizer does. The next turn's prompt holds
// the reply as text, so encoding it again would end the match with the tokens the context cache
// holds there. This keeps those replies' tokens: per run of ordinary text (between two added
// tokens), only where they differ from the tokenizer's, under everything the prompt and the reply
// say up to the run's end. The encoder takes a run's tokens from here when their bytes are the
// run's text (EncodeOptions::sampled), so a prompt's text never changes. The least recently used
// runs go past `capacity_bytes`.
class SampledRuns {
public:
    static constexpr std::size_t kDefaultBytes = 16ULL << 20;

    explicit SampledRuns(std::size_t capacity_bytes = kDefaultBytes) : capacity_(capacity_bytes) {}

    // `end` is the hash of the text up to the run's end, `bytes` the run's length.
    [[nodiscard]] std::shared_ptr<const std::vector<int>> find(TextHash end, std::size_t bytes);
    void keep(TextHash end, std::size_t bytes, std::vector<int> tokens);
    void forget(TextHash end, std::size_t bytes);
    void clear();
    [[nodiscard]] std::size_t size() const;

private:
    struct Key {
        std::uint64_t end          = 0;
        std::size_t bytes          = 0;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept {
            return static_cast<std::size_t>(key.end ^ (key.bytes * 0x9e3779b97f4a7c15ULL));
        }
    };
    struct Entry {
        Key key;
        std::shared_ptr<const std::vector<int>> tokens;
    };
    using Entries = std::list<Entry>;

    [[nodiscard]] static std::size_t cost(const Entry& entry) noexcept;
    void drop(Entries::iterator entry);

    std::size_t capacity_, bytes_ = 0;
    mutable std::mutex mutex_;
    Entries entries_; // most recently used first
    std::unordered_map<Key, Entries::iterator, KeyHash> index_;
};

// Where a prompt's last run of ordinary text begins, which the reply continues.
struct OpenRun {
    TextHash before;             // the text ahead of the run
    std::size_t first_token = 0; // the run's first token in the prompt
};

// Keeps the runs of `reply` in `runs`. `open` holds the tokens of the prompt's last run, whose
// text the reply continues, and `before` the text ahead of it.
void remember_reply(const Tokenizer& tokenizer, SampledRuns& runs, TextHash before,
                    std::span<const int> open, std::span<const TokenId> reply);

} // namespace ninfer::models::qwen3_5::frontend
