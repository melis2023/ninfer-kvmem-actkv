#include "ops/moe_experts/gguf_expert_cpu.h"

#include "core/qtype.h"
#include "ops/common/silu.h"
#include "ops/moe_experts/gguf_cpu_tables.h"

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
    const int tokens = x.tokens();
    const int slices = w.k / 32;
    const bool q2    = w.format == QType::GGUF_Q2_0;
    const bool two   = w.format == QType::GGUF_IQ2_S || w.format == QType::GGUF_IQ2_XS ||
                     w.format == QType::GGUF_IQ1_M;
    const bool delta = w.format == QType::GGUF_IQ1_S;
    const bool six   = w.format == QType::GGUF_Q6_K || w.format == QType::GGUF_Q3_K ||
                     w.format == QType::GGUF_NVFP4;
    const bool min   = w.format == QType::GGUF_Q4_K || w.format == QType::GGUF_Q5_K;
    const bool mins  = w.format == QType::GGUF_Q2_K;
    std::vector<float> lanes(std::size_t(tokens) * 32);
    GgufCpuSlice slice;
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* r = w.data + std::size_t(row) * w.row_bytes;
        std::fill(lanes.begin(), lanes.end(), 0.0F);
        for (int s = 0; s < slices; ++s) {
            decode_slice(w.format, r, s, slice);
            for (int t = 0; t < tokens; ++t) {
                // Q2_0 activations sit in the vector decoders' lane order.
                const std::int8_t* a = x.codes(t) + (q2 ? (s / 2) * 64 : 32 * s);
                std::int32_t dot[2]  = {0, 0};
                for (int j = 0; j < 32; ++j) {
                    dot[j / 16] += slice.weights[j] * a[q2 ? q2_lane_position(32 * (s % 2) + j) : j];
                }
                const float scale = x.scales(t)[s];
                float product     = 0;
                if (two) {
                    product = scale * std::fma(slice.factor[0], float(dot[0]), slice.factor[1] * float(dot[1]));
                } else if (delta) {
                    product = slice.factor[0] * std::fma(scale, float(dot[0] + dot[1]),
                                                         slice.factor[1] * x.value_sums(t)[s]);
                } else if (six) {
                    const float low  = slice.factor[0] * float(dot[0]);
                    const float high = slice.factor[1] * float(dot[1]);
                    product          = scale * (low + high);
                } else if (mins) {
                    const std::int32_t first = x.first_sums(t)[s], second = x.sums(t)[s] - first;
                    float v = slice.factor[1] * float(dot[1]);
                    v       = std::fma(slice.factor[0], float(dot[0]), v);
                    v       = std::fma(-slice.factor[2], float(first), v);
                    v       = std::fma(-slice.factor[3], float(second), v);
                    product = scale * v;
                } else {
                    product = slice.factor[0] * scale * float(dot[0] + dot[1]);
                    if (min) {
                        const float offset = slice.factor[1] * x.value_sums(t)[s];
                        product            = product - offset;
                    }
                }
                lanes[std::size_t(t) * 32 + s % 32] += product;
            }
        }
        for (int t = 0; t < tokens; ++t) {
            y[std::size_t(t) * y_stride + row] = butterfly(lanes.data() + std::size_t(t) * 32);
        }
    }
}

void swiglu_scalar(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    for (std::size_t i = 0; i < count; ++i) { out[i] = float_to_bf16(portable_silu(gate[i]) * up[i]); }
}

void geglu_scalar(const float* gate, const float* up, std::size_t count, std::uint16_t* out) {
    for (std::size_t i = 0; i < count; ++i) { out[i] = float_to_bf16(gelu_tanh(gate[i]) * up[i]); }
}

void clamped_swiglu_scalar(const float* gate, const float* up, std::size_t count, float scale,
                           float limit, std::uint16_t* out) {
    const auto bf16r = [](float v) { return std::bit_cast<float>(std::uint32_t(float_to_bf16(v)) << 16); };
    for (std::size_t i = 0; i < count; ++i) {
        const float g = std::min(bf16r(gate[i] * scale), limit);
        const float u = std::min(std::max(bf16r(up[i] * scale), -limit), limit);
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
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#elif defined(NINFER_CPU_EXPERT_X86) && defined(_MSC_VER)
    // XCR0 opmask and ZMM state; leaf 7 EBX AVX512F and AVX512VL, ECX AVX512_VNNI.
    if (!cpu_has_avx2()) { return false; }
    const CpuFeatures cpu = cpu_features();
    int regs[4];
    __cpuidex(regs, 7, 0);
    return (cpu.xcr0 & 0xE6U) == 0xE6U && all_bits(cpu.leaf7_ebx, (1U << 16) | (1U << 31)) &&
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
    if (cpu_has_avx_vnni()) { return GgufCpuBackend::AvxVnni; }
    if (cpu_has_avx512_vnni()) { return GgufCpuBackend::Avx512Vnni; }
    if (cpu_has_avx2()) { return GgufCpuBackend::Avx2; }
    return GgufCpuBackend::Scalar;
}

} // namespace

bool gguf_cpu_supported(QType format) noexcept {
    switch (format) {
    case QType::GGUF_Q2_0:
    case QType::GGUF_Q4_0:
    case QType::GGUF_Q5_0:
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
    case QType::GGUF_NVFP4: return true;
    default: return false;
    }
}

bool gguf_cpu_backend_available(GgufCpuBackend backend) noexcept {
    switch (backend) {
    case GgufCpuBackend::Automatic:
    case GgufCpuBackend::Scalar: return true;
    case GgufCpuBackend::Avx2: return cpu_has_avx2();
    case GgufCpuBackend::AvxVnni: return cpu_has_avx_vnni();
    case GgufCpuBackend::Avx512Vnni: return cpu_has_avx512_vnni();
    }
    return false;
}

const char* gguf_cpu_backend_name(GgufCpuBackend backend) noexcept {
    switch (gguf_cpu_backend_selected(backend)) {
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
    // AVX2's rows for the formats whose vpdpbusd rows measured slower (ninfer_gguf_cpu_rows_bench,
    // 2026-11-27, medians of three rounds of 1, 4 and 8 tokens on one thread and one a core): Q8_0
    // by 6-10% on one thread of a Ryzen 9 9950X and no faster on a Ryzen 7 7700X or a Core i5-12600K;
    // IQ2_XXS and IQ2_S by 1-4% for 4 and 8 tokens on the 9950X, faster on the 12600K; with
    // AVX512-VNNI, whose unit the compiler builds with other register moves, the grid formats with
    // sign bytes by 1.5-6% for one token on the 7700X.
    bool avx2_rows = false;
    switch (format) {
    case QType::GGUF_Q8_0: avx2_rows = true; break;
    case QType::GGUF_IQ2_XXS:
    case QType::GGUF_IQ2_S: avx2_rows = selected == GgufCpuBackend::Avx512Vnni || cpu_is_amd(); break;
    case QType::GGUF_IQ1_S:
    case QType::GGUF_IQ2_XS:
    case QType::GGUF_IQ3_S: avx2_rows = selected == GgufCpuBackend::Avx512Vnni; break;
    default: break;
    }
    return avx2_rows ? GgufCpuBackend::Avx2 : selected;
}

GgufCpuActivation::GgufCpuActivation(int token_capacity, int k)
    : capacity_(token_capacity), k_(k), groups_(k / 32), codes_(std::size_t(token_capacity) * k),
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
    std::int8_t* codes = codes_.data() + std::size_t(token) * k_;
    const bool lanes   = format_ == QType::GGUF_Q2_0;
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
        const int j  = 32 * g + i;
        const int to = lanes ? j / 64 * 64 + gguf_cpu_detail::q2_lane_position(j % 64) : j;
        codes[to]    = code;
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
    std::memcpy(codes_.data() + std::size_t(token) * k_, from.codes(from_token), std::size_t(k_));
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
    if (tokens <= 0 || tokens > capacity_) {
        throw std::invalid_argument("GGUF CPU activation: token count exceeds capacity");
    }
    if (format == QType::GGUF_Q2_0 && k_ % 64 != 0) {
        throw std::invalid_argument("GGUF CPU activation: Q2_0 needs whole 64-value blocks");
    }
    format_ = format;
    tokens_ = tokens;
    const bool lanes = format == QType::GGUF_Q2_0;
    for (int t = 0; t < tokens; ++t) {
        const std::int8_t* from = codes + std::size_t(columns[std::size_t(t)]) * k_;
        const std::uint16_t* pair = ds + std::size_t(columns[std::size_t(t)]) * groups_ * 2;
        std::int8_t* to = codes_.data() + std::size_t(t) * k_;
        for (int g = 0; g < groups_; ++g) {
            std::int32_t sum = 0, first = 0;
            for (int i = 0; i < 32; ++i) {
                const int j = 32 * g + i;
                sum += from[j];
                if (i < 16) { first += from[j]; }
                to[lanes ? j / 64 * 64 + gguf_cpu_detail::q2_lane_position(j % 64) : j] = from[j];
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
                                  float limit, std::uint16_t* out,
                                  [[maybe_unused]] GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (gguf_cpu_backend_avx2(backend)) {
        return gguf_cpu_detail::clamped_swiglu_avx2(gate, up, count, scale, limit, out);
    }
#endif
    gguf_cpu_detail::clamped_swiglu_scalar(gate, up, count, scale, limit, out);
}

} // namespace ninfer::ops
