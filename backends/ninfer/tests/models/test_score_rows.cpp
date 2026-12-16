#include "models/score_rows.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// A score() call reads every row from the first one on exactly once and in order, whatever the
// prompt calls it runs, asks no call before that row for logits, and cuts a span into the chunks
// it runs without spans.
int main() {
    using namespace ninfer;
    constexpr std::int32_t kVocab = 4;
    std::vector<std::int32_t> tokens(23);
    for (std::size_t i = 0; i < tokens.size(); ++i) { tokens[i] = static_cast<std::int32_t>(i); }
    // A call writes the logits of its rows from 0 on; row r of the tokens holds r.
    std::vector<std::uint16_t> logits(tokens.size() * kVocab);
    const auto run = [&](std::span<const std::int32_t> part) {
        for (std::size_t c = 0; c < part.size(); ++c) {
            logits[c * kVocab] = static_cast<std::uint16_t>(part[c]);
        }
        return Tensor(logits.data(), DType::BF16,
                      {kVocab, static_cast<std::int32_t>(part.size())});
    };
    try {
        for (const std::size_t step : {std::size_t{23}, std::size_t{10}, std::size_t{7}}) {
            for (const std::uint32_t head : {1U, 4U, 32U}) {
                for (std::size_t first = 0; first < tokens.size(); ++first) {
                    std::size_t next = first;
                    const models::LogitRows take = [&](std::size_t row, const Tensor& piece) {
                        if (row != next || piece.ne[0] != kVocab || piece.ne[1] <= 0) {
                            throw std::runtime_error("rows out of order");
                        }
                        const auto* at = static_cast<const std::uint16_t*>(piece.data);
                        for (std::int32_t c = 0; c < piece.ne[1]; ++c) {
                            if (at[c * kVocab] != row + std::size_t(c)) {
                                throw std::runtime_error("a row holds another row's logits");
                            }
                        }
                        next += std::size_t(piece.ne[1]);
                    };
                    const models::ScoreRows rows{.take = &take, .first = first};
                    const std::uint32_t chunk = rows.chunk(16, head);
                    if (chunk != std::min(16U, head)) {
                        throw std::runtime_error("a chunk holds more rows than a head call");
                    }
                    for (std::size_t at = 0; at < tokens.size(); at += step) {
                        const auto part = std::span<const std::int32_t>(tokens).subspan(
                            at, std::min(step, tokens.size() - at));
                        models::score_chunks(
                            part, chunk, rows.from(at),
                            [&](std::span<const std::int32_t> call, std::uint32_t read) {
                                const bool scored = std::size_t(call.back()) >= first;
                                if (read != (scored ? call.size() : 0)) {
                                    throw std::runtime_error("a call reads the wrong rows");
                                }
                                return run(call);
                            });
                    }
                    if (next != tokens.size()) { throw std::runtime_error("rows are missing"); }
                }
            }
        }
        // Without a taker nothing is read and the chunks keep their width.
        models::score_chunks(tokens, 4, models::ScoreRows{},
                             [&](std::span<const std::int32_t> call, std::uint32_t read) {
                                 if (read != 0) { throw std::runtime_error("read without a taker"); }
                                 return run(call);
                             });
        if (models::ScoreRows{}.chunk(16, 4) != 16) {
            throw std::runtime_error("a prompt's chunk shrank");
        }
    } catch (const std::exception& error) {
        std::cerr << "score rows: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
