#include "ops/moe_experts/gguf_expert_cpu.h"

#include "core/qtype.h"
#include "ops/common/silu.h"
#include "ops/moe_experts/gguf_cpu_tables.h"
#include "ops/moe_experts/gguf_expert_cpu_slice_rows.h"
#include "ops/moe_experts/gguf_trellis.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(NINFER_CPU_EXPERT_X86) && (defined(__GNUC__) || defined(__clang__))
#    include <cpuid.h>
#endif
#if defined(_MSC_VER) && defined(NINFER_CPU_EXPERT_X86)
#    include <intrin.h>
#endif

namespace ninfer::ops {
namespace gguf_cpu_detail {

float half_to_float(std::uint16_t bits) noexcept {
    unsigned exponent = (bits >> 10) & 31U, mantissa = bits & 1023U;
    const auto sign   = std::uint32_t(bits & 0x8000U) << 16;
    if (exponent == 0) {
        if (mantissa == 0) { return std::bit_cast<float>(sign); }
        int shift = 0;
        while ((mantissa & 1024U) == 0) {
            mantissa <<= 1;
            ++shift;
        }
        return std::bit_cast<float>(sign | (std::uint32_t(113 - shift) << 23) |
                                    ((mantissa & 1023U) << 13));
    }
    return std::bit_cast<float>(sign | ((exponent == 31 ? 255U : exponent + 112U) << 23) |
                                (mantissa << 13));
}

float round_to_half(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = bits & 0x80000000U, magnitude = bits & 0x7FFFFFFFU;
    if (magnitude >= 0x7F800000U) { return value; } // infinity or NaN
    if (magnitude < 0x38800000U) {
        // Below binary16's smallest normal 2^-14 the spacing is 2^-24 (exact scalings).
        return std::nearbyint(value * 0x1p24F) * 0x1p-24F;
    }
    // Ten of the 23 mantissa bits, rounded to nearest, ties to even; a carry may raise the exponent.
    const std::uint32_t rounded = (magnitude + 0xFFFU + ((magnitude >> 13) & 1U)) & ~0x1FFFU;
    if (rounded > 0x477FE000U) { return std::bit_cast<float>(sign | 0x7F800000U); } // past 65504
    return std::bit_cast<float>(sign | rounded);
}

float ue4m3_half(std::uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) { return 0.0F; }
    const unsigned exponent = (x >> 3) & 15U, mantissa = x & 7U;
    if (exponent == 0) { return float(mantissa) * 0x1p-10F; }
    return std::bit_cast<float>(((exponent + 119U) << 23) | (mantissa << 20));
}

std::uint16_t float_to_bf16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) { return std::uint16_t((bits >> 16) | 0x40U); } // NaN
    return std::uint16_t((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

namespace {
std::uint16_t load16(const std::uint8_t* p) {
    std::uint16_t value;
    std::memcpy(&value, p, 2);
    return value;
}

std::uint32_t load32(const std::uint8_t* p) {
    std::uint32_t value;
    std::memcpy(&value, p, 4);
    return value;
}

// Digit `place` of a byte that holds base-3 digits as a fraction of 256, the first the most
// significant.
unsigned base3_digit(unsigned byte, int place) {
    constexpr unsigned kPow3[5] = {1, 3, 9, 27, 81};
    return ((byte * kPow3[place] & 0xFFU) * 3U) >> 8;
}

std::int8_t signed_by(int value, unsigned negative) {
    return static_cast<std::int8_t>(negative ? -value : value);
}
} // namespace

// ggml's dequantize_row_* (ggml-quants.c) for one 32-value slice, as integers, with the GPU
// decoder's slice factor: the block's binary16 multiplier times an integer of at most six bits and
// a power of two, so every factor is exact.
void decode_slice(QType format, const std::uint8_t* row, int slice, GgufCpuSlice& out) noexcept {
    out.factor[1] = 0.0F;
    switch (format) {
    case QType::GGUF_Q8_0: {
        const std::uint8_t* block = row + std::size_t(slice) * 34;
        out.factor[0]             = half_to_float(load16(block));
        for (int j = 0; j < 32; ++j) { out.weights[j] = static_cast<std::int8_t>(block[2 + j]); }
        return;
    }
    case QType::GGUF_IQ4_NL: {
        // d then 16 bytes of two 4-bit indices into ggml's 16 values, the low nibbles first.
        const std::uint8_t* block = row + std::size_t(slice) * 18;
        out.factor[0]             = half_to_float(load16(block));
        for (int j = 0; j < 16; ++j) {
            out.weights[j]      = kvalues_iq4nl[block[2 + j] & 15U];
            out.weights[j + 16] = kvalues_iq4nl[block[2 + j] >> 4];
        }
        return;
    }
    case QType::GGUF_Q4_0: {
        // d then 16 bytes of codes c in 0..15 standing for c - 8: value j the low nibble of byte j,
        // value j + 16 its high nibble.
        const std::uint8_t* block = row + std::size_t(slice) * 18;
        out.factor[0]             = half_to_float(load16(block));
        for (int j = 0; j < 16; ++j) {
            out.weights[j]      = static_cast<std::int8_t>(int(block[2 + j] & 15U) - 8);
            out.weights[j + 16] = static_cast<std::int8_t>(int(block[2 + j] >> 4) - 8);
        }
        return;
    }
    case QType::GGUF_Q5_0: {
        // Q4_0's nibbles with a fifth bit per value in the word after d (bit j for value j),
        // standing for c - 16.
        const std::uint8_t* block = row + std::size_t(slice) * 22;
        out.factor[0]             = half_to_float(load16(block));
        const std::uint32_t qh    = load32(block + 2);
        for (int j = 0; j < 16; ++j) {
            const unsigned lo   = (block[6 + j] & 15U) | (((qh >> j) & 1U) << 4);
            const unsigned hi   = (block[6 + j] >> 4) | (((qh >> (j + 16)) & 1U) << 4);
            out.weights[j]      = static_cast<std::int8_t>(int(lo) - 16);
            out.weights[j + 16] = static_cast<std::int8_t>(int(hi) - 16);
        }
        return;
    }
    case QType::GGUF_Q4_1:
    case QType::GGUF_Q5_1: {
        // d and m, (Q5_1: the word of fifth bits,) then Q4_0's nibbles, all unsigned: c d + m, m as
        // the K-quants' minimum with the opposite sign.
        const bool five           = format == QType::GGUF_Q5_1;
        const std::uint8_t* block = row + std::size_t(slice) * (five ? 24 : 20);
        out.factor[0]             = half_to_float(load16(block));
        out.factor[1]             = -half_to_float(load16(block + 2));
        const std::uint32_t qh    = five ? load32(block + 4) : 0U;
        const std::uint8_t* qs    = block + (five ? 8 : 4);
        for (int j = 0; j < 16; ++j) {
            out.weights[j]      = static_cast<std::int8_t>((qs[j] & 15U) | (((qh >> j) & 1U) << 4));
            out.weights[j + 16] = static_cast<std::int8_t>((qs[j] >> 4) | (((qh >> (j + 16)) & 1U) << 4));
        }
        return;
    }
    case QType::GGUF_Q1_0: {
        // A 128-value block is four slices: d, then a bit a value, set for +1 and clear for -1.
        const std::uint8_t* block = row + std::size_t(slice / 4) * 18;
        out.factor[0]             = half_to_float(load16(block));
        const std::uint32_t bits  = load32(block + 2 + 4 * (slice % 4));
        for (int j = 0; j < 32; ++j) {
            out.weights[j] = static_cast<std::int8_t>(int((bits >> j) & 1U) * 2 - 1);
        }
        return;
    }
    case QType::GGUF_TQ2_T:
    case QType::GGUF_TQK6:
    case QType::GGUF_TQK7:
    case QType::GGUF_TQP5:
    case QType::GGUF_TQP6:
    case QType::GGUF_TQP7: {
        // A 128-value block is four slices: d, then the trellis stream (gguf_trellis.h).
        const std::uint8_t* block = row + std::size_t(slice / 4) * gguf_block_shape(format).bytes;
        out.factor[0]             = half_to_float(load16(block)) * TQ_LUT_I8_SCALE;
        for (int pair = 0; pair < 16; ++pair) {
            const std::uint16_t point = tq_lut_i8[trellis_index(format, block + 2, 16 * (slice % 4) + pair)];
            out.weights[2 * pair]     = static_cast<std::int8_t>(point & 255U);
            out.weights[2 * pair + 1] = static_cast<std::int8_t>(point >> 8);
        }
        return;
    }
    case QType::GGUF_T3_2: {
        // A 512-value block is four groups of 128 with a scale each, a group four slices.
        const std::uint8_t* block = row + std::size_t(slice / 16) * 108;
        const int group = slice / 4 % 4, c = slice % 4;
        out.factor[0]          = t3_2_grid[block[group]];
        const std::uint8_t* qs = block + 12 + 24 * group;
        const unsigned last    = block[4 + 2 * group + c / 2];
        for (int j = 0; j < 32; ++j) {
            const int i = j / 4, k = j % 4;
            unsigned digit = 0;
            if (i < 5) {
                digit = base3_digit(qs[4 * c + k], i);
            } else if (i < 7) {
                digit = base3_digit(qs[16 + 2 * c + i - 5], k);
            } else {
                digit = k < 2 ? base3_digit(qs[16 + 2 * c + k], 4)
                              : base3_digit(last, 2 * (c % 2) + k - 2);
            }
            out.weights[j] = static_cast<std::int8_t>(int(digit) - 1);
        }
        return;
    }
    case QType::GGUF_P5_1: {
        // A 128-value block is four slices: 38 code bytes, then d.
        const std::uint8_t* block = row + std::size_t(slice / 4) * 40;
        const int c               = slice % 4;
        out.factor[0]             = half_to_float(load16(block + 38));
        const std::uint8_t* a     = block + 8 * c;
        const std::uint64_t high  = load32(block + 32) | std::uint64_t(load16(block + 36)) << 32;
        for (int j = 0; j < 4; ++j) {
            const unsigned rest =
                (a[j] & 1U) | (a[4 + j] & 1U) << 1 | unsigned(high >> (12 * c + 3 * j) & 7U) << 2;
            const unsigned fractions[3] = {a[j] & 0xFEU, a[4 + j] & 0xFEU, rest << 3};
            for (int part = 0; part < 3; ++part) {
                unsigned f = fractions[part];
                for (int n = 0; n < (part < 2 ? 3 : 2); ++n) {
                    f *= 5U;
                    out.weights[12 * part + 4 * n + j] = static_cast<std::int8_t>(int(f >> 8) - 2);
                    f &= 0xFFU;
                }
            }
        }
        return;
    }
    case QType::GGUF_NVFP4: {
        // Four UE4M3 scale bytes, one per 16 values, then 32 bytes of E2M1 codes (ggml's values,
        // doubled); a 64-value block is two slices. Value v of sub-block u is the low nibble of
        // code byte 8 u + v for v < 8, the high nibble of code byte 8 u + v - 8 otherwise.
        const std::uint8_t* block = row + std::size_t(slice / 2) * 36;
        const int half            = slice % 2;
        out.factor[0]             = ue4m3_half(block[2 * half]);
        out.factor[1]             = ue4m3_half(block[2 * half + 1]);
        for (int j = 0; j < 32; ++j) {
            const int sub = 2 * half + j / 16, v = j % 16;
            const unsigned byte = block[4 + 8 * sub + v % 8];
            out.weights[j]      = kvalues_mxfp4[v < 8 ? byte & 15U : byte >> 4];
        }
        return;
    }
    case QType::GGUF_Q2_0: {
        // A 64-value block is two slices; codes c in 0..3, value v at bits 2 (v % 4) of byte v / 4,
        // stand for c - 1.
        const std::uint8_t* block = row + std::size_t(slice / 2) * 18;
        out.factor[0]             = half_to_float(load16(block));
        for (int j = 0; j < 32; ++j) {
            const int v    = 32 * (slice % 2) + j;
            out.weights[j] = static_cast<std::int8_t>(((block[2 + v / 4] >> (2 * (v % 4))) & 3) - 1);
        }
        return;
    }
    default: break;
    }
    const std::uint8_t* block = row + std::size_t(slice / 8) * gguf_block_shape(format).bytes;
    const int sub             = slice % 8;
    switch (format) {
    case QType::GGUF_Q4_K:
    case QType::GGUF_Q5_K: {
        // d and dmin, twelve bytes of 6-bit scales and minimums, (Q5_K: 32 bytes of fifth bits,)
        // 128 bytes of nibbles: slice u's are the low (u even) or high nibbles of bytes
        // 32 (u / 2) .. 32 (u / 2) + 31.
        const bool five = format == QType::GGUF_Q5_K;
        const std::uint8_t* s6 = block + 4;
        int sc = 0, m = 0;
        if (sub < 4) {
            sc = s6[sub] & 63;
            m  = s6[sub + 4] & 63;
        } else {
            sc = (s6[sub + 4] & 15) | ((s6[sub - 4] >> 6) << 4);
            m  = (s6[sub + 4] >> 4) | ((s6[sub] >> 6) << 4);
        }
        out.factor[0] = half_to_float(load16(block)) * float(sc);
        out.factor[1] = half_to_float(load16(block + 2)) * float(m);
        const std::uint8_t* qs = block + (five ? 48 : 16) + 32 * (sub / 2);
        for (int j = 0; j < 32; ++j) {
            unsigned value = (qs[j] >> (4 * (sub & 1))) & 15U;
            if (five) { value |= ((block[16 + j] >> sub) & 1U) << 4; }
            out.weights[j] = static_cast<std::int8_t>(value);
        }
        return;
    }
    case QType::GGUF_IQ1_M: {
        // 32 grid-index bytes, 16 bytes of a nibble per eight values (three high index bits and
        // the delta's sign), then four 16-bit words of four 3-bit scales each and a nibble of the
        // block's binary16 multiplier. A weight is eight times the grid's value plus its delta of
        // +-1/8: 8 c - 7 or 8 c - 9 for the grid's code c in 0..2; the factors carry the eighth.
        std::uint16_t sc[4];
        std::memcpy(sc, block + 48, 8);
        const float d = half_to_float(std::uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) |
                                                    ((sc[2] >> 4) & 0x0F00U) | (sc[3] & 0xF000U)));
        const unsigned tmp     = unsigned(sc[sub / 2]) >> (6 * (sub % 2));
        const std::uint8_t* qs = block + 4 * sub;
        for (int l = 0; l < 4; ++l) {
            const unsigned qhl = unsigned(block[32 + 2 * sub + l / 2]) >> (4 * (l % 2));
            const auto* grid   = reinterpret_cast<const std::int8_t*>(iq1s_grid + (qs[l] | ((qhl & 7U) << 8)));
            const int offset   = (qhl & 8U) != 0 ? 9 : 7;
            for (int j = 0; j < 8; ++j) {
                out.weights[8 * l + j] = static_cast<std::int8_t>(8 * (grid[j] + 1) - offset);
            }
        }
        out.factor[0] = d * float(2 * (tmp & 7U) + 1) * 0.125F;
        out.factor[1] = d * float(2 * ((tmp >> 3) & 7U) + 1) * 0.125F;
        return;
    }
    case QType::GGUF_Q6_K: {
        // 128 bytes of low nibbles, 64 of high bit pairs, 16 signed scales, then d. Slice u = 4 h
        // + q: the low (q < 2) or high nibbles of bytes 64 h + 32 (q % 2) ..., bits 2 q of bytes
        // 128 + 32 h ..., scales 8 h + 2 q (values 0..15) and 8 h + 2 q + 1 (16..31), less 32.
        const int h = sub / 4, q = sub % 4;
        const float d            = half_to_float(load16(block + 208));
        const auto* scales       = reinterpret_cast<const std::int8_t*>(block + 192 + 8 * h);
        const std::uint8_t* ql   = block + 64 * h + 32 * (q & 1);
        const std::uint8_t* qh   = block + 128 + 32 * h;
        for (int j = 0; j < 32; ++j) {
            const unsigned value = ((ql[j] >> (4 * (q >> 1))) & 15U) | (((qh[j] >> (2 * q)) & 3U) << 4);
            out.weights[j]       = static_cast<std::int8_t>(int(value) - 32);
        }
        out.factor[0] = d * float(scales[2 * q]);
        out.factor[1] = d * float(scales[2 * q + 1]);
        return;
    }
    case QType::GGUF_Q2_K: {
        // 16 bytes of a 4-bit scale (low) and a 4-bit minimum (high) per 16 values, 64 bytes of
        // 2-bit codes, then d and dmin. Slice u = 4 h + j: bits 2 j of bytes 16 + 32 h + v for
        // value v, scale bytes 2 u (values 0..15) and 2 u + 1 (16..31).
        const int h = sub / 4, j = sub % 4;
        const float d = half_to_float(load16(block + 80)), dmin = half_to_float(load16(block + 82));
        for (int v = 0; v < 32; ++v) {
            out.weights[v] = static_cast<std::int8_t>((block[16 + 32 * h + v] >> (2 * j)) & 3U);
        }
        for (int half = 0; half < 2; ++half) {
            const unsigned scale = block[2 * sub + half];
            out.factor[half]     = d * float(scale & 15U);
            out.factor[2 + half] = dmin * float(scale >> 4);
        }
        return;
    }
    case QType::GGUF_Q3_K: {
        // 32 bytes of high bits, 64 of low bit pairs, 12 bytes of 6-bit scales, then d. Slice u =
        // 4 h + j: bits 2 j of bytes 32 + 32 h ... and bit 4 h + j of bytes 0 ... (value v's bits
        // in byte v), standing for low + 4 high - 4; scales 8 h + 2 j (values 0..15) and
        // 8 h + 2 j + 1 (16..31), less 32: the low nibble (scale k < 8) or high nibble of byte
        // 96 + k % 8 and two bits 2 (k / 4) of byte 104 + k % 4.
        const int h = sub / 4, j = sub % 4;
        const float d = half_to_float(load16(block + 108));
        const auto scale = [block](int k) {
            return int(((block[96 + k % 8] >> (4 * (k / 8))) & 15U) |
                       (((block[104 + k % 4] >> (2 * (k / 4))) & 3U) << 4)) - 32;
        };
        for (int v = 0; v < 32; ++v) {
            const unsigned low  = (block[32 + 32 * h + v] >> (2 * j)) & 3U;
            const unsigned high = (block[v] >> (4 * h + j)) & 1U;
            out.weights[v]      = static_cast<std::int8_t>(int(low + 4 * high) - 4);
        }
        out.factor[0] = d * float(scale(8 * h + 2 * j));
        out.factor[1] = d * float(scale(8 * h + 2 * j + 1));
        return;
    }
    default: break;
    }
    const float d = half_to_float(load16(block));
    switch (format) {
    case QType::GGUF_IQ2_S: {
        // d, 32 grid-index bytes, 32 sign bytes, 8 high-index bytes, 8 scale bytes.
        const std::uint8_t* qs    = block + 2 + 4 * sub;
        const std::uint8_t* signs = block + 34 + 4 * sub;
        const unsigned qh         = block[66 + sub];
        const unsigned scale      = block[74 + sub];
        for (int l = 0; l < 4; ++l) {
            const auto* grid = reinterpret_cast<const std::uint8_t*>(
                iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300U)));
            for (int j = 0; j < 8; ++j) {
                out.weights[8 * l + j] = signed_by(grid[j], signs[l] & (1U << j));
            }
        }
        out.factor[0] = d * float(2 * (scale & 15U) + 1) * 0.125F;
        out.factor[1] = d * float(2 * (scale >> 4) + 1) * 0.125F;
        return;
    }
    case QType::GGUF_IQ2_XS: {
        // d, 32 16-bit words (a 9-bit grid index and a 7-bit sign index each), 8 scale bytes.
        const std::uint8_t* qs = block + 2 + 8 * sub;
        const unsigned scale   = block[66 + sub];
        for (int l = 0; l < 4; ++l) {
            const unsigned q     = load16(qs + 2 * l);
            const unsigned signs = ksigns_iq2xs[q >> 9];
            const auto* grid     = reinterpret_cast<const std::uint8_t*>(iq2xs_grid + (q & 511U));
            for (int j = 0; j < 8; ++j) { out.weights[8 * l + j] = signed_by(grid[j], signs & (1U << j)); }
        }
        out.factor[0] = d * float(2 * (scale & 15U) + 1) * 0.125F;
        out.factor[1] = d * float(2 * (scale >> 4) + 1) * 0.125F;
        return;
    }
    case QType::GGUF_IQ2_XXS: {
        // d, then per sub-block four grid-index bytes and a word of four 7-bit sign indices and a
        // 4-bit scale.
        const std::uint8_t* qs  = block + 2 + 8 * sub;
        const std::uint32_t aux = load32(block + 6 + 8 * sub);
        for (int l = 0; l < 4; ++l) {
            const unsigned signs = ksigns_iq2xs[(aux >> (7 * l)) & 127U];
            const auto* grid     = reinterpret_cast<const std::uint8_t*>(iq2xxs_grid + qs[l]);
            for (int j = 0; j < 8; ++j) { out.weights[8 * l + j] = signed_by(grid[j], signs & (1U << j)); }
        }
        out.factor[0] = d * float(2 * (aux >> 28) + 1) * 0.125F;
        return;
    }
    case QType::GGUF_IQ1_S: {
        // d, 32 grid-index bytes, then per sub-block a 16-bit word of three high index bits per
        // eight values, a 3-bit scale and the delta's sign. The weights are the grid's codes
        // c = value + 1 (0..2), factor 1 the delta (+-1/8) less one.
        const std::uint8_t* qs = block + 2 + 4 * sub;
        const unsigned qh      = load16(block + 34 + 2 * sub);
        for (int l = 0; l < 4; ++l) {
            const auto* grid = reinterpret_cast<const std::int8_t*>(
                iq1s_grid + (qs[l] | (((qh >> (3 * l)) & 7U) << 8)));
            for (int j = 0; j < 8; ++j) { out.weights[8 * l + j] = static_cast<std::int8_t>(grid[j] + 1); }
        }
        out.factor[0] = d * float(2 * ((qh >> 12) & 7U) + 1);
        out.factor[1] = (qh & 0x8000U) != 0 ? -1.125F : -0.875F;
        return;
    }
    case QType::GGUF_IQ3_XXS: {
        // d, 64 grid-index bytes, then per sub-block a word of four 7-bit sign indices and a
        // 4-bit scale.
        const std::uint8_t* qs  = block + 2 + 8 * sub;
        const std::uint32_t aux = load32(block + 66 + 4 * sub);
        for (int l = 0; l < 4; ++l) {
            const unsigned signs = ksigns_iq2xs[(aux >> (7 * l)) & 127U];
            for (int g = 0; g < 2; ++g) {
                const auto* grid = reinterpret_cast<const std::uint8_t*>(iq3xxs_grid + qs[2 * l + g]);
                for (int j = 0; j < 4; ++j) {
                    out.weights[8 * l + 4 * g + j] = signed_by(grid[j], signs & (1U << (4 * g + j)));
                }
            }
        }
        out.factor[0] = d * float(2 * (aux >> 28) + 1) * 0.25F;
        return;
    }
    case QType::GGUF_IQ3_S: {
        // d, 64 grid-index bytes, 8 high-bit bytes, 32 sign bytes, 4 bytes of two 4-bit scales.
        const std::uint8_t* qs    = block + 2 + 8 * sub;
        const unsigned qh         = block[66 + sub];
        const std::uint8_t* signs = block + 74 + 4 * sub;
        const unsigned scale      = (block[106 + sub / 2] >> (4 * (sub & 1))) & 15U;
        for (int g = 0; g < 8; ++g) {
            const auto* grid = reinterpret_cast<const std::uint8_t*>(
                iq3s_grid + (qs[g] | (((qh >> g) & 1U) << 8)));
            for (int j = 0; j < 4; ++j) {
                const int at    = 4 * g + j;
                out.weights[at] = signed_by(grid[j], signs[at / 8] & (1U << (at % 8)));
            }
        }
        out.factor[0] = d * float(2 * scale + 1);
        return;
    }
    case QType::GGUF_IQ4_XS: {
        // d, a 16-bit word of the scales' high bits, 4 bytes of their low nibbles, 128 code bytes.
        const unsigned high    = unsigned(load16(block + 2));
        const unsigned low     = (block[4 + sub / 2] >> (4 * (sub & 1))) & 15U;
        const std::uint8_t* qs = block + 8 + 16 * sub;
        for (int j = 0; j < 16; ++j) {
            out.weights[j]      = kvalues_iq4nl[qs[j] & 15U];
            out.weights[j + 16] = kvalues_iq4nl[qs[j] >> 4];
        }
        out.factor[0] = d * float(int(low | (((high >> (2 * sub)) & 3U) << 4)) - 32);
        return;
    }
    default: return;
    }
}

float butterfly(float* lanes) noexcept {
    for (int o = 16; o > 0; o >>= 1) {
        for (int l = 0; l < o; ++l) { lanes[l] += lanes[l + o]; }
    }
    return lanes[0];
}

void rows_scalar(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                 float* y, std::size_t y_stride) {
    slice_rows(w, x, row_begin, row_end, y, y_stride,
               [](const std::int8_t* weights, const std::int8_t* a, CodeOrder order, int s) {
                   std::array<std::int32_t, 2> dot{};
                   const int from = 32 * s % code_order_values(order);
                   for (int j = 0; j < 32; ++j) { dot[j / 16] += weights[j] * a[code_position(order, from + j)]; }
                   return dot;
               });
}

void swiglu_scalar(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    for (std::size_t i = 0; i < count; ++i) { out[i] = float_to_bf16(portable_silu(gate[i]) * up[i]); }
}

void geglu_scalar(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    for (std::size_t i = 0; i < count; ++i) { out[i] = float_to_bf16(gelu_tanh(gate[i]) * up[i]); }
}

void clamped_swiglu_scalar(const float* gate, const float* up, std::size_t count, float scale,
                           float limit, bool bf16_inputs, std::uint16_t* out) {
    const auto in = [bf16_inputs](float v) {
        return bf16_inputs ? std::bit_cast<float>(std::uint32_t(float_to_bf16(v)) << 16) : v;
    };
    for (std::size_t i = 0; i < count; ++i) {
        const float g = std::min(in(gate[i] * scale), limit);
        const float u = std::min(std::max(in(up[i] * scale), -limit), limit);
        out[i]        = float_to_bf16(portable_silu(g) * u);
    }
}

} // namespace gguf_cpu_detail

namespace {
#if defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
// MSVC has no __builtin_cpu_supports: CPUID leaves 1 and 7 and the register state the OS saves
// (XCR0) answer the same questions.
struct CpuFeatures {
    unsigned leaf1_ecx = 0, leaf7_ebx = 0;
    unsigned long long xcr0 = 0;
};

CpuFeatures cpu_features() noexcept {
    CpuFeatures out;
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) { return out; }
    __cpuid(regs, 1);
    out.leaf1_ecx = static_cast<unsigned>(regs[2]);
    if ((out.leaf1_ecx & (1U << 27)) == 0) { return out; } // no OSXSAVE: no AVX state
    out.xcr0 = _xgetbv(0);
    __cpuidex(regs, 7, 0);
    out.leaf7_ebx = static_cast<unsigned>(regs[1]);
    return out;
}

constexpr bool all_bits(unsigned value, unsigned mask) noexcept { return (value & mask) == mask; }
#endif

bool cpu_has_avx() noexcept {
#if defined(NINFER_CPU_EXPERT_X86) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("sse4.1");
#elif defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
    const CpuFeatures cpu = cpu_features();
    return (cpu.xcr0 & 0x6U) == 0x6U && all_bits(cpu.leaf1_ecx, (1U << 19) | (1U << 28));
#else
    return false;
#endif
}

bool cpu_has_avx2() noexcept {
#if defined(NINFER_CPU_EXPERT_X86) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
#elif defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
    const CpuFeatures cpu = cpu_features();
    // XCR0 SSE and AVX state; leaf 1 FMA, AVX, F16C; leaf 7 AVX2.
    return (cpu.xcr0 & 0x6U) == 0x6U &&
           all_bits(cpu.leaf1_ecx, (1U << 12) | (1U << 28) | (1U << 29)) &&
           all_bits(cpu.leaf7_ebx, 1U << 5);
#else
    return false;
#endif
}

bool cpu_has_avx_vnni() noexcept {
#if defined(NINFER_CPU_EXPERT_X86) && defined(NINFER_GGUF_CPU_AVX_VNNI_BUILT) && \
    (defined(__GNUC__) || defined(__clang__))
    return cpu_has_avx2() && __builtin_cpu_supports("avxvnni");
#elif defined(NINFER_CPU_EXPERT_X86) && defined(NINFER_GGUF_CPU_AVX_VNNI_BUILT) && defined(_MSC_VER)
    // Leaf 7 subleaf 1 EAX bit 4.
    if (!cpu_has_avx2()) { return false; }
    int regs[4];
    __cpuidex(regs, 7, 1);
    return all_bits(static_cast<unsigned>(regs[0]), 1U << 4);
#else
    return false;
#endif
}

bool cpu_has_avx512_vnni() noexcept {
#if defined(NINFER_CPU_EXPERT_X86) && (defined(__GNUC__) || defined(__clang__))
    return cpu_has_avx2() && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("bmi2");
#elif defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
    // XCR0 opmask and ZMM state; leaf 7 EBX BMI2, AVX512F, AVX512DQ, AVX512BW and
    // AVX512VL, ECX AVX512_VNNI.
    if (!cpu_has_avx2()) { return false; }
    const CpuFeatures cpu = cpu_features();
    int regs[4];
    __cpuidex(regs, 7, 0);
    return (cpu.xcr0 & 0xE6U) == 0xE6U &&
           all_bits(cpu.leaf7_ebx, (1U << 8) | (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31)) &&
           all_bits(static_cast<unsigned>(regs[2]), 1U << 11);
#else
    return false;
#endif
}

// AMD's CPUs, whose AVX-VNNI rows of some formats measured slower than Intel's (gguf_cpu_rows_backend).
bool cpu_is_amd() noexcept {
#if defined(NINFER_CPU_EXPERT_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool amd = __builtin_cpu_is("amd");
    return amd;
#elif defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
    static const bool amd = [] {
        int regs[4];
        __cpuid(regs, 0);
        char vendor[12];
        std::memcpy(vendor, &regs[1], 4); // EBX, EDX, ECX: "AuthenticAMD"
        std::memcpy(vendor + 4, &regs[3], 4);
        std::memcpy(vendor + 8, &regs[2], 4);
        return std::memcmp(vendor, "AuthenticAMD", 12) == 0;
    }();
    return amd;
#else
    return false;
#endif
}

GgufCpuBackend automatic_backend() noexcept {
    if (cpu_has_avx512_vnni()) { return GgufCpuBackend::Avx512Vnni; }
    if (cpu_has_avx_vnni()) { return GgufCpuBackend::AvxVnni; }
    if (cpu_has_avx2()) { return GgufCpuBackend::Avx2; }
    if (cpu_has_avx()) { return GgufCpuBackend::Avx; }
    return GgufCpuBackend::Scalar;
}

} // namespace

bool gguf_cpu_supported(QType format) noexcept {
    switch (format) {
    case QType::GGUF_Q1_0:
    case QType::GGUF_Q2_0:
    case QType::GGUF_Q4_0:
    case QType::GGUF_Q4_1:
    case QType::GGUF_Q5_0:
    case QType::GGUF_Q5_1:
    case QType::GGUF_Q8_0:
    case QType::GGUF_Q2_K:
    case QType::GGUF_Q3_K:
    case QType::GGUF_Q4_K:
    case QType::GGUF_Q5_K:
    case QType::GGUF_Q6_K:
    case QType::GGUF_IQ4_NL:
    case QType::GGUF_IQ1_S:
    case QType::GGUF_IQ1_M:
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ2_S:
    case QType::GGUF_IQ3_XXS:
    case QType::GGUF_IQ3_S:
    case QType::GGUF_IQ4_XS:
    case QType::GGUF_NVFP4:
    case QType::GGUF_TQ2_T:
    case QType::GGUF_TQK6:
    case QType::GGUF_TQK7:
    case QType::GGUF_TQP5:
    case QType::GGUF_TQP6:
    case QType::GGUF_TQP7:
    case QType::GGUF_T3_2:
    case QType::GGUF_P5_1:
        return true;
    default: return false;
    }
}

bool gguf_cpu_backend_available(GgufCpuBackend backend) noexcept {
    switch (backend) {
    case GgufCpuBackend::Automatic:
    case GgufCpuBackend::Scalar: return true;
    case GgufCpuBackend::Avx: return cpu_has_avx();
    case GgufCpuBackend::Avx2: return cpu_has_avx2();
    case GgufCpuBackend::AvxVnni: return cpu_has_avx_vnni();
    case GgufCpuBackend::Avx512Vnni: return cpu_has_avx512_vnni();
    }
    return false;
}

const char* gguf_cpu_backend_name(GgufCpuBackend backend) noexcept {
    switch (gguf_cpu_backend_selected(backend)) {
    case GgufCpuBackend::Avx: return "avx";
    case GgufCpuBackend::Avx2: return "avx2";
    case GgufCpuBackend::AvxVnni: return "avx-vnni";
    case GgufCpuBackend::Avx512Vnni: return "avx512-vnni";
    default: return "scalar";
    }
}

GgufCpuBackend gguf_cpu_backend_selected(GgufCpuBackend requested) noexcept {
    if (requested != GgufCpuBackend::Automatic) { return requested; }
    static const GgufCpuBackend automatic = automatic_backend();
    return automatic;
}

bool gguf_cpu_backend_avx2(GgufCpuBackend backend) noexcept {
    const GgufCpuBackend selected = gguf_cpu_backend_selected(backend);
    return selected == GgufCpuBackend::Avx2 || selected == GgufCpuBackend::AvxVnni ||
           selected == GgufCpuBackend::Avx512Vnni;
}

GgufCpuBackend gguf_cpu_rows_backend(QType format, GgufCpuBackend backend) noexcept {
    const GgufCpuBackend selected = gguf_cpu_backend_selected(backend);
    if (selected != GgufCpuBackend::AvxVnni && selected != GgufCpuBackend::Avx512Vnni) { return selected; }
    // The choices are ninfer_gguf_cpu_rows_bench's, 1, 4 and 8 tokens on one thread and one a core.
    switch (format) {
    case QType::GGUF_Q8_0:
        // With vpdpbusd 6-10% slower than AVX2's on one thread of a Ryzen 9 9950X and no faster on a
        // Ryzen 7 7700X or a Core i5-12600K (2026-11-27).
        return GgufCpuBackend::Avx2;
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_S:
        // With AVX-VNNI 1-4% slower than AVX2's for 4 and 8 tokens on the 9950X, faster on the
        // 12600K (2026-11-27).
        return selected == GgufCpuBackend::AvxVnni && cpu_is_amd() ? GgufCpuBackend::Avx2 : selected;
    case QType::GGUF_Q2_0:
    case QType::GGUF_Q5_0:
    case QType::GGUF_T3_2:
    case QType::GGUF_P5_1:
        // No rows on 512-bit vectors, and the 256-bit ones are faster as AVX-VNNI's unit builds
        // them: T3_2 and P5_1 by 1-37% on a Ryzen 9 9900X and 5-17% on a Xeon w7-3545, Q2_0 by up to
        // 13% and Q5_0 by up to 17% for 8 tokens on the 9900X (2026-12-26).
        return cpu_has_avx_vnni() ? GgufCpuBackend::AvxVnni : selected;
    default: return selected;
    }
}

GgufCpuActivation::GgufCpuActivation(int token_capacity, int k)
    : capacity_(token_capacity), k_(k), groups_(k / 32), stride_((k + 255) / 256 * 256),
      codes_(std::size_t(token_capacity) * stride_),
      scales_(std::size_t(token_capacity) * (k / 32)),
      value_sums_(std::size_t(token_capacity) * (k / 32)),
      sums_(std::size_t(token_capacity) * (k / 32)),
      first_sums_(std::size_t(token_capacity) * (k / 32)) {
    if (token_capacity <= 0 || k <= 0 || k % 32 != 0) {
        throw std::invalid_argument("GGUF CPU activation: k must be a positive multiple of 32");
    }
}

void GgufCpuActivation::fit(int tokens, int k) {
    if (k_ == k && capacity_ >= tokens) { return; }
    *this = GgufCpuActivation(std::max(8, int(std::bit_ceil(unsigned(std::max(tokens, 1))))), k);
}

// ggml's quantize_q8_1 as the GPU computes it (ggml_bridge_vec.cuh decode_quantize): per 32
// values d = amax / 127 and codes round(v / d), halves away from zero; the scale used is d in
// binary16, and s the values' warp sum in binary16.
void GgufCpuActivation::quantize_group(int token, int g, const float* v) {
    std::int8_t* codes = codes_.data() + std::size_t(token) * stride_;
    const auto order   = gguf_cpu_detail::code_order(format_);
    float warp[32];
    float amax = 0;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(v[i])) {
            throw std::runtime_error("GGUF CPU expert: nonfinite activation");
        }
        amax    = std::max(amax, std::abs(v[i]));
        warp[i] = v[i];
    }
    const std::size_t at = std::size_t(token) * groups_ + g;
    value_sums_[at]      = gguf_cpu_detail::round_to_half(gguf_cpu_detail::butterfly(warp));
    const float d        = amax / 127.0F;
    std::int32_t sum = 0, first = 0;
    for (int i = 0; i < 32; ++i) {
        const auto code =
            amax == 0 ? std::int8_t(0) : static_cast<std::int8_t>(std::round(v[i] / d));
        sum += code;
        if (i < 16) { first += code; }
        codes[gguf_cpu_detail::code_position(order, 32 * g + i)] = code;
    }
    scales_[at] = gguf_cpu_detail::round_to_half(d);
    sums_[at]   = sum;
    first_sums_[at] = first;
}

void GgufCpuActivation::reset(QType format, int tokens) {
    if (tokens <= 0 || tokens > capacity_) {
        throw std::invalid_argument("GGUF CPU activation: token count exceeds capacity");
    }
    if (format == QType::GGUF_Q2_0 && k_ % 64 != 0) {
        throw std::invalid_argument("GGUF CPU activation: Q2_0 needs whole 64-value blocks");
    }
    format_ = format;
    tokens_ = tokens;
    const auto order = gguf_cpu_detail::code_order(format);
    if (order == gguf_cpu_detail::CodeOrder::SliceDwords && k_ % 256 != 0) {
        for (int t = 0; t < tokens; ++t) {
            std::fill_n(codes_.data() + std::size_t(t) * stride_ + k_ / 256 * 256, 256, std::int8_t(0));
        }
    }
}

void GgufCpuActivation::quantize_bf16(int token, const std::uint16_t* column, int group_begin,
                                      int group_end) {
    if (token < 0 || token >= tokens_ || group_begin < 0 || group_end > groups_) {
        throw std::invalid_argument("GGUF CPU activation: token or group outside the activation");
    }
    float values[32];
    for (int g = group_begin; g < group_end; ++g) {
        for (int i = 0; i < 32; ++i) {
            values[i] = std::bit_cast<float>(std::uint32_t(column[32 * g + i]) << 16);
        }
        quantize_group(token, g, values);
    }
}

void GgufCpuActivation::copy_token(int token, const GgufCpuActivation& from, int from_token) {
    if (token < 0 || token >= tokens_ || from_token < 0 || from_token >= from.tokens_ ||
        from.k_ != k_ || from.format_ != format_) {
        throw std::invalid_argument("GGUF CPU activation: copied token outside the activations");
    }
    std::memcpy(codes_.data() + std::size_t(token) * stride_, from.codes(from_token), std::size_t(stride_));
    const std::size_t to = std::size_t(token) * groups_, at = std::size_t(from_token) * groups_;
    std::copy_n(from.scales_.data() + at, groups_, scales_.data() + to);
    std::copy_n(from.value_sums_.data() + at, groups_, value_sums_.data() + to);
    std::copy_n(from.sums_.data() + at, groups_, sums_.data() + to);
    std::copy_n(from.first_sums_.data() + at, groups_, first_sums_.data() + to);
}

void GgufCpuActivation::prepare_bf16(QType format, const std::uint16_t* values, std::size_t stride,
                                     int tokens) {
    reset(format, tokens);
    for (int t = 0; t < tokens; ++t) {
        quantize_bf16(t, values + std::size_t(t) * stride, 0, groups_);
    }
}

void GgufCpuActivation::load_q8_1(QType format, const std::int8_t* codes, const std::uint16_t* ds,
                                   std::span<const int> columns) {
    const int tokens = int(columns.size());
    reset(format, tokens);
    const auto order = gguf_cpu_detail::code_order(format);
    for (int t = 0; t < tokens; ++t) {
        const std::int8_t* from = codes + std::size_t(columns[std::size_t(t)]) * k_;
        const std::uint16_t* pair = ds + std::size_t(columns[std::size_t(t)]) * groups_ * 2;
        std::int8_t* to = codes_.data() + std::size_t(t) * stride_;
        for (int g = 0; g < groups_; ++g) {
            std::int32_t sum = 0, first = 0;
            for (int i = 0; i < 32; ++i) {
                const int j = 32 * g + i;
                sum += from[j];
                if (i < 16) { first += from[j]; }
                to[gguf_cpu_detail::code_position(order, j)] = from[j];
            }
            scales_[std::size_t(t) * groups_ + g]     = gguf_cpu_detail::half_to_float(pair[2 * g]);
            value_sums_[std::size_t(t) * groups_ + g] = gguf_cpu_detail::half_to_float(pair[2 * g + 1]);
            sums_[std::size_t(t) * groups_ + g]       = sum;
            first_sums_[std::size_t(t) * groups_ + g] = first;
        }
    }
}

void gguf_cpu_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                   float* y, std::size_t y_stride, [[maybe_unused]] GgufCpuBackend backend) {
    if (!gguf_cpu_supported(w.format) || w.format != x.format() || w.k != x.k() || !w.data ||
        row_begin < 0 || row_end > w.rows || row_begin > row_end) {
        throw std::invalid_argument("GGUF CPU expert: mismatched matrix, activation or rows");
    }
#if defined(NINFER_CPU_EXPERT_X86)
    switch (gguf_cpu_rows_backend(w.format, backend)) {
    case GgufCpuBackend::Avx: return gguf_cpu_detail::rows_avx(w, x, row_begin, row_end, y, y_stride);
    case GgufCpuBackend::Avx2: return gguf_cpu_detail::rows_avx2(w, x, row_begin, row_end, y, y_stride);
#    if defined(NINFER_GGUF_CPU_AVX_VNNI_BUILT)
    case GgufCpuBackend::AvxVnni:
        return gguf_cpu_detail::rows_avx_vnni(w, x, row_begin, row_end, y, y_stride);
#    endif
    case GgufCpuBackend::Avx512Vnni:
        return gguf_cpu_detail::rows_avx512_vnni(w, x, row_begin, row_end, y, y_stride);
    default: break;
    }
#endif
    gguf_cpu_detail::rows_scalar(w, x, row_begin, row_end, y, y_stride);
}

void gguf_cpu_rotate_bf16(std::uint16_t* values, const float* signs, int k, int block) {
    const float factor = block == 512 ? 0.044194173824159224F : 0.08838834764831845F;
    for (int at = 0; at < k; at += block) {
        float v[512];
        for (int i = 0; i < block; ++i) {
            v[i] = std::bit_cast<float>(std::uint32_t(values[at + i]) << 16) * signs[at + i];
        }
        for (int half = 1; half < block; half *= 2) {
            for (int from = 0; from < block; from += 2 * half) {
                for (int i = from; i < from + half; ++i) {
                    const float a = v[i], b = v[i + half];
                    v[i]        = a + b;
                    v[i + half] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) {
            values[at + i] = gguf_cpu_detail::float_to_bf16(v[i] * factor);
        }
    }
}

void gguf_cpu_swiglu_bf16(const float* gate, const float* up, std::size_t count, std::uint16_t* out,
                          [[maybe_unused]] GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (gguf_cpu_backend_avx2(backend)) {
        return gguf_cpu_detail::swiglu_avx2(gate, up, count, out);
    }
#endif
    gguf_cpu_detail::swiglu_scalar(gate, up, count, out);
}

void gguf_cpu_geglu_bf16(const float* gate, const float* up, std::size_t count, std::uint16_t* out,
                         [[maybe_unused]] GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (gguf_cpu_backend_avx2(backend)) {
        return gguf_cpu_detail::geglu_avx2(gate, up, count, out);
    }
#endif
    gguf_cpu_detail::geglu_scalar(gate, up, count, out);
}

void gguf_cpu_clamped_swiglu_bf16(const float* gate, const float* up, std::size_t count, float scale,
                                  float limit, bool bf16_inputs, std::uint16_t* out,
                                  [[maybe_unused]] GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (gguf_cpu_backend_avx2(backend)) {
        return gguf_cpu_detail::clamped_swiglu_avx2(gate, up, count, scale, limit, bf16_inputs, out);
    }
#endif
    gguf_cpu_detail::clamped_swiglu_scalar(gate, up, count, scale, limit, bf16_inputs, out);
}

} // namespace ninfer::ops
