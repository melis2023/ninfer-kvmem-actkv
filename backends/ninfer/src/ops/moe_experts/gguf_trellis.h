#pragma once

// The step states of Agention's trellis blocks (QType::GGUF_TQ2_T .. GGUF_TQP7) on the CPU, after
// ggml-common.h's definitions. A block's 128 values are 64 pairs, each a point of tq_lut_i8.

#include "core/qtype.h"

#include <cstdint>

namespace ninfer::ops {

struct TrellisShape {
    int bits  = 0; // a step's new bits
    int pairs = 0; // the value pairs a step gives
};

[[nodiscard]] constexpr TrellisShape trellis_shape(QType format) {
    switch (format) {
    case QType::GGUF_TQ2_T: return {8, 2};
    case QType::GGUF_TQK6: return {6, 2};
    case QType::GGUF_TQK7: return {7, 2};
    case QType::GGUF_TQP5: return {5, 1};
    case QType::GGUF_TQP6: return {6, 1};
    case QType::GGUF_TQP7: return {7, 1};
    default: return {};
    }
}

inline constexpr std::uint32_t kTrellisHash = 0x9e3779b1U;

// The point of value pair `pair` (0..63) of the block whose stream starts at qs. TQ2_T's step t has
// the state qs[t] with qs[t - 1] above it; the others' the bits from (steps - 1 - t) * bits, both
// circular. The low 15 bits count.
[[nodiscard]] inline std::uint32_t trellis_index(QType format, const std::uint8_t* qs, int pair) {
    const TrellisShape shape = trellis_shape(format);
    const int steps = 64 / shape.pairs, t = pair / shape.pairs;
    std::uint32_t state = 0;
    if (format == QType::GGUF_TQ2_T) {
        state = (std::uint32_t(qs[(t + 31) % 32]) << 8) | qs[t];
    } else {
        const int total = steps * shape.bits, first = (steps - 1 - t) * shape.bits;
        for (int b = 0; b < 15; ++b) {
            const int bit = (first + b) % total;
            state |= std::uint32_t((qs[bit / 8] >> (bit % 8)) & 1U) << b;
        }
    }
    const std::uint32_t x = (state & 0x7FFFU) * kTrellisHash;
    return pair % shape.pairs == 0 ? x >> 21 : (x >> 10) & 2047U;
}

} // namespace ninfer::ops
