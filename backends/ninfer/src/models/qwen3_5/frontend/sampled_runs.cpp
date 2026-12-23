#include "models/qwen3_5/frontend/sampled_runs.h"

#include "models/qwen3_5/frontend/tokenizer.h"

#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {

std::size_t SampledRuns::cost(const Entry& entry) noexcept {
    // The list node, the index node and the shared vector beside its tokens: about 200 bytes.
    return 200 + entry.tokens->capacity() * sizeof(int);
}

void SampledRuns::drop(Entries::iterator entry) {
    bytes_ -= cost(*entry);
    index_.erase(entry->key);
    entries_.erase(entry);
}

std::shared_ptr<const std::vector<int>> SampledRuns::find(TextHash end, std::size_t bytes) {
    const std::lock_guard lock(mutex_);
    const auto found = index_.find(Key{end.value(), bytes});
    if (found == index_.end()) { return nullptr; }
    entries_.splice(entries_.begin(), entries_, found->second);
    return found->second->tokens;
}

void SampledRuns::keep(TextHash end, std::size_t bytes, std::vector<int> tokens) {
    const Key key{end.value(), bytes};
    Entry entry{key, std::make_shared<const std::vector<int>>(std::move(tokens))};
    const std::size_t size = cost(entry);
    const std::lock_guard lock(mutex_);
    if (const auto found = index_.find(key); found != index_.end()) { drop(found->second); }
    if (size > capacity_) { return; }
    while (bytes_ + size > capacity_) { drop(std::prev(entries_.end())); }
    entries_.push_front(std::move(entry));
    index_.emplace(key, entries_.begin());
    bytes_ += size;
}

void SampledRuns::forget(TextHash end, std::size_t bytes) {
    const std::lock_guard lock(mutex_);
    if (const auto found = index_.find(Key{end.value(), bytes}); found != index_.end()) {
        drop(found->second);
    }
}

void SampledRuns::clear() {
    const std::lock_guard lock(mutex_);
    index_.clear();
    entries_.clear();
    bytes_ = 0;
}

std::size_t SampledRuns::size() const {
    const std::lock_guard lock(mutex_);
    return entries_.size();
}

void remember_reply(const Tokenizer& tokenizer, SampledRuns& runs, TextHash before,
                    std::span<const int> open, std::span<const TokenId> reply) {
    std::vector<int> tokens(open.begin(), open.end());
    std::string text;
    for (const int token : open) { text += tokenizer.decode_token_bytes(token); }
    TextHash hash    = before;
    const auto close = [&] {
        hash.add(text);
        if (!tokens.empty()) {
            try {
                if (tokenizer.encode(text, {.parse_added_tokens = false}) == tokens) {
                    runs.forget(hash, text.size());
                } else {
                    runs.keep(hash, text.size(), std::move(tokens));
                }
            } catch (const std::invalid_argument&) {
                // Bytes that are not UTF-8 reach no client as they are, so no prompt repeats them.
            }
        }
        tokens.clear();
        text.clear();
    };
    for (const TokenId token : reply) {
        if (!tokenizer.is_valid_token(token)) { return; }
        const std::string_view bytes = tokenizer.decode_token_bytes(token);
        if (tokenizer.is_added_token(token)) {
            close();
            hash.add(bytes);
            continue;
        }
        tokens.push_back(token);
        text += bytes;
    }
    close();
}

} // namespace ninfer::models::qwen3_5::frontend
