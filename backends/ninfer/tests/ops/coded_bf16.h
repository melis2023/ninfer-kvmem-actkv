#pragma once

// The 12-bit form of BF16 words (QType::BF16_C12_*, core/qtype.h), written from its documentation
// and independent of the converter (tools/convert/coded_bf16.py) and of the kernels.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::test {

// Row-major `words` in blocks of `block` values. Refuses a block with more than seven values below
// its base's range.
inline std::vector<std::uint8_t> encode_coded_bf16(const std::vector<std::uint16_t>& words,
                                                   int block) {
    const std::size_t bytes = std::size_t(block) / 2 * 3 + 16;
    std::vector<std::uint8_t> out(words.size() / block * bytes);
    for (std::size_t b = 0; b < words.size() / block; ++b) {
        const std::uint16_t* w = &words[b * block];
        std::uint8_t* p        = &out[b * bytes];
        std::uint8_t* tail     = p + block / 2 * 3;
        int top                = 0;
        for (int i = 0; i < block; ++i) { top = std::max(top, w[i] >> 8 & 127); }
        const int base = std::max(top - 7, 0);
        int count      = 0;
        for (int i = 0; i < block; ++i) {
            const int upper = w[i] >> 8 & 127;
            int code        = w[i] >> 15 << 3;
            if (upper >= base) {
                code |= upper - base;
            } else {
                if (count == 7) { throw std::runtime_error("a block has no 12-bit form"); }
                const int word          = i | upper << 9;
                tail[2 + 2 * count]     = static_cast<std::uint8_t>(word);
                tail[2 + 2 * count + 1] = static_cast<std::uint8_t>(word >> 8);
                ++count;
            }
            p[i] = static_cast<std::uint8_t>(w[i]);
            p[block + i / 8 * 4 + i % 4] |= static_cast<std::uint8_t>(i % 8 < 4 ? code : code << 4);
        }
        tail[0] = static_cast<std::uint8_t>(base);
        tail[1] = static_cast<std::uint8_t>(count);
    }
    return out;
}

} // namespace ninfer::test
