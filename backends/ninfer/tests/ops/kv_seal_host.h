#pragma once

// Host replica of the SealKV seal3/seal4 decoder (ops/kv_cache/seal_layout.h): the block mean, the
// row scales, the CPTC codebook and the per-row trellis walk, plus the D256 Hadamard the encoder
// applies. The test decodes the same bytes on both sides and compares.

#include "ops/kv_cache/seal_layout.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace ninfer::test::seal_host {

inline float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign = (bits & 0x8000U) != 0 ? 0x80000000U : 0U;
    const std::uint32_t e    = (bits >> 10) & 0x1FU;
    const std::uint32_t m    = bits & 0x3FFU;
    if (e == 0) {
        if (m == 0) { return sign != 0 ? -0.0f : 0.0f; }
        const float value = std::ldexp(static_cast<float>(m), -24);
        return sign != 0 ? -value : value;
    }
    if (e == 31) {
        const std::uint32_t out = sign | 0x7F800000U | (m << 13);
        float value;
        std::memcpy(&value, &out, 4);
        return value;
    }
    const std::uint32_t out = sign | ((e + 112U) << 23) | (m << 13);
    float value;
    std::memcpy(&value, &out, 4);
    return value;
}

inline float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t out = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &out, 4);
    return value;
}

inline std::uint16_t load16(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// Round to binary16 the way the encoder's __float2half_rn does (ties to even).
inline float round_bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16) & 1U);
    u                           = rounded & 0xFFFF0000U;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

template <int Bits>
unsigned unpack(const std::uint8_t* codes, int t) {
    const int bit = t * Bits;
    const std::uint8_t* p = codes + (bit >> 5) * 4;
    std::uint64_t w = 0;
    for (int i = 0; i < 8; ++i) { w |= static_cast<std::uint64_t>(p[i]) << (8 * i); }
    return static_cast<unsigned>((w >> (bit & 31)) & ((1U << Bits) - 1));
}

template <int Bits>
void decode(const std::uint8_t* block, float* rows) {
    using L = ops::SealBlockLayout<Bits>;
    float mean[ops::kSealDim];
    const float mean_scale = bf16_to_float(load16(block + L::kMeanScaleOffset));
    const auto* nibbles    = block + L::kMeanOffset;
    for (int d = 0; d < ops::kSealDim; ++d) {
        const int byte = nibbles[d >> 1];
        const int u    = (d & 1) != 0 ? (byte >> 4) : (byte & 0xF);
        mean[d]        = static_cast<float>(u - 8) * mean_scale;
    }
    for (int row = 0; row < L::kRows; ++row) {
        const std::uint8_t* codes = block + L::code_offset(row);
        const float scale         = bf16_to_float(load16(block + L::scale_offset(row)));
        int state                 = block[L::init_offset(row)];
        float* out                = rows + row * ops::kSealDim;
        for (int t = 0; t < ops::kSealDim; ++t) {
            const unsigned code = unpack<Bits>(codes, t);
            const int w         = (state << Bits) | static_cast<int>(code);
            out[t]              = ops::seal_level(static_cast<std::uint32_t>(w)) * scale + mean[t];
            state               = w & (L::kStates - 1);
        }
    }
}

// The normalized D256 Hadamard: H / 16. Applying it twice is the identity.
inline void rotate(float* x) {
    for (int span = 1; span < ops::kSealDim; span <<= 1) {
        for (int base = 0; base < ops::kSealDim; base += 2 * span) {
            for (int off = 0; off < span; ++off) {
                const float a = x[base + off];
                const float b = x[base + off + span];
                x[base + off]        = a + b;
                x[base + off + span] = a - b;
            }
        }
    }
    for (int d = 0; d < ops::kSealDim; ++d) { x[d] *= 1.0f / 16.0f; }
}

} // namespace ninfer::test::seal_host
