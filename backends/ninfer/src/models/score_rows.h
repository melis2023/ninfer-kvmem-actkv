#pragma once

// What an executor's score() hands its caller: the logits of a prompt's rows from one on, in
// pieces.

#include "core/tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace ninfer::models {

// Takes the logits [vocab, n] (BF16, on the executor's head stream) of rows [row, row + n) of the
// tokens a score() call was given; the next rows' logits take their place once it returns.
using LogitRows = std::function<void(std::size_t row, const Tensor& logits)>;

// The rows whose logits a prompt call of score() reads: those of the scored tokens from `first` on,
// where the call's own rows begin at `base` of them. Reads none without `take`.
struct ScoreRows {
    const LogitRows* take = nullptr;
    std::size_t first     = 0;
    std::size_t base      = 0;

    // Whether it reads a row of the call before its row `end`.
    [[nodiscard]] bool before(std::size_t end) const {
        return take != nullptr && base + end > first;
    }
    // The widest chunk of a prompt call whose chunks are `prompt` tokens otherwise and whose head
    // calls take `head` rows: a span that reads logits runs the chunks score_chunks() would, for
    // the same bits.
    [[nodiscard]] std::uint32_t chunk(std::uint32_t prompt, std::uint32_t head) const {
        return take != nullptr ? std::min(prompt, head) : prompt;
    }
    // The same rows for a later call that begins at this one's row `at`.
    [[nodiscard]] ScoreRows from(std::size_t at) const { return {take, first, base + at}; }
    // Hands over the rows it reads of a head call's logits, the call's rows from `row` on.
    void hand(std::size_t row, const Tensor& logits) const {
        const std::size_t at = base + row;
        const auto skip      = static_cast<std::int32_t>(first > at ? first - at : 0);
        (*take)(at + std::size_t(skip), logits.slice(1, skip, logits.ne[1] - skip));
    }
};

// score() chunk by chunk: `tokens` in prompt calls of up to `chunk` tokens, at most a head call's
// rows. forward(part, rows) runs one, leaves the logits of its last `rows` rows, all or none, and
// returns the tensor of them all. A chunk before the first row read only extends the context.
template <typename Forward>
void score_chunks(std::span<const std::int32_t> tokens, std::size_t chunk, const ScoreRows& rows,
                  Forward&& forward) {
    for (std::size_t at = 0; at < tokens.size(); at += chunk) {
        const auto part     = tokens.subspan(at, std::min(chunk, tokens.size() - at));
        const bool read     = rows.before(at + part.size());
        const Tensor logits = forward(part, read ? static_cast<std::uint32_t>(part.size()) : 0U);
        if (read) { rows.hand(at, logits); }
    }
}

} // namespace ninfer::models
