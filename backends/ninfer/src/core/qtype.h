#pragma once

// The stored formats of a Weight's planes (QType) and the ggml block shapes among them. A Weight
// holds its format as an opaque QType (core/weight.h); code that names a format includes this
// header, so a new format recompiles that code alone and not every kernel that reads a Weight.

#include <cstdint>

namespace ninfer {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // Ternary codes {-1, 0, +1} as two-bit two's complement (0b10 unused), four per byte in
    // column order, one binary16 multiplier per 128 columns. Row-split only.
    T2_G128_FP16 = 9,
    // ggml block types kept as a GGUF stored them (GgufBlocks layout only): each row is its K /
    // block_elements blocks, byte for byte. Their products quantize the activation to ggml's q8_1.
    GGUF_Q8_0    = 10,
    GGUF_Q2_K    = 11,
    GGUF_Q3_K    = 12,
    GGUF_Q4_K    = 13,
    GGUF_Q5_K    = 14,
    GGUF_Q6_K    = 15,
    GGUF_IQ2_XXS = 16,
    GGUF_IQ2_XS  = 17,
    GGUF_IQ2_S   = 18,
    GGUF_IQ3_XXS = 19,
    GGUF_IQ3_S   = 20,
    GGUF_IQ1_S   = 21,
    GGUF_IQ1_M   = 22,
    GGUF_IQ4_NL  = 23,
    GGUF_IQ4_XS  = 24,
    GGUF_Q4_0    = 25,
    GGUF_Q5_0    = 26,
    // Two-bit codes over {-1, 0, 1, 2} times one binary16 d per 64 columns (GSQ-RCO's Q2_0).
    GGUF_Q2_0 = 27,
    // Four adjacent offset-binary codes per byte: (code - 1) times a signed binary16 scale
    // per 64 columns. Row-split planes preserve the GSQ-RCO Q2_0 grid without requantization.
    Q2_G64_FP16 = 28,
    // E4M3FN row codes followed by one binary16 multiplier (RowInterleaved only).
    FP8_E4M3FN_ROW_FP16 = 29,
    // ggml's MXFP4 blocks (GgufBlocks): an E8M0 exponent byte, then 32 E2M1 codes, value j < 16 the
    // low nibble of byte j, value j + 16 its high nibble.
    GGUF_MXFP4 = 30,
    // Direct 16-bit words (Contiguous only): binary16 values, and unsigned words a consumer decodes
    // itself (an STQ matrix's trellis; its sign vectors are FP16).
    FP16   = 31,
    UINT16 = 32,
    // ggml's NVFP4 blocks (GgufBlocks) of 64 values: four UE4M3 scale bytes, one per 16 values,
    // then 32 bytes of E2M1 codes; value j of sub-block s is the low nibble of code byte 8 s + j for
    // j < 8 and the high nibble of code byte 8 s + j - 8 otherwise.
    GGUF_NVFP4 = 33,
    // PrismML's ternary PTQ1_0 blocks (GgufBlocks) of 128 values {-1, 0, 1} times one binary16 d:
    // 24 bytes of five base-3 digits each (qs), 2 bytes of four (qh), then d. Byte i < 16 of qs holds
    // values 16 t + i, byte i >= 16 values 80 + 8 t + i - 16 (digit t = 0..4), qh byte h values
    // 120 + 2 t + h (t = 0..3); digit t of byte q is ((q * 3^t) mod 256) * 3 >> 8, value digit - 1.
    GGUF_PTQ1_0 = 34,
    // OCP MXFP8 (RowSplit): E4M3FN codes (one byte per element) with one E8M0 exponent scale byte
    // per 32 columns.
    MXFP8 = 35,
    // BF16 values in 12 bits each (RowBlocks), exactly: blocks of 256 or 320 consecutive values of
    // a row. A block is its values' low bytes; then a 4-bit code a value, the sign above three bits
    // that the block's base completes to the upper seven bits of the exponent (value e of each
    // eight in byte e % 4 of their four, low nibble first); then 16 bytes: the base, a count of at
    // most seven, and as many 16-bit words for the values below the base's range, whose upper
    // exponent bits are stored there (bits 9-15) with the value's index (bits 0-8).
    BF16_C12_G256 = 36,
    BF16_C12_G320 = 37,
    // 128 low-nibble-first bytes followed by a binary16 scale and a fractional offset.
    // The represented value is BF16((code + offset) * scale), with both operations in FP32.
    FRACTIONAL_Q4_G256 = 38,
    // Transpose each 4 x 4 array of code bytes for one K32 MMA fragment.
    FRACTIONAL_Q4_G256_MMA = 39,
    // One bit a value over {-1, +1} times one binary16 d per 128 columns (ggml's Q1_0, GgufBlocks):
    // d, then 16 bytes, value j bit j % 8 of byte j / 8, set for +d.
    GGUF_Q1_0 = 40,
    // ggml's Q4_1 and Q5_1 (GgufBlocks), 32 values code * d + m of unsigned 4- and 5-bit codes: the
    // binary16 d and m, (Q5_1: a word whose bit j is value j's fifth bit,) 16 bytes, value j < 16 the
    // low nibble of byte j, value j + 16 its high nibble.
    GGUF_Q4_1 = 41,
    GGUF_Q5_1 = 42,
    // Agention's trellis types (routed experts only), TernaryNet's T3_2/P5_1 and Loyal Puli's TQ1_G.
    // Values avoid the local T5/STQ/INT8 additions below.
    GGUF_TQ2_T = 44,
    GGUF_TQK6  = 45,
    GGUF_TQK7  = 46,
    GGUF_TQP5  = 47,
    GGUF_TQP6  = 48,
    GGUF_TQP7  = 53,
    GGUF_TQ1_G = 54,
    GGUF_T3_2  = 55,
    GGUF_P5_1  = 59,
    // Exact ternary reordering of PTQ1 (JGamboa T5 packing): two 13-byte units plus one FP16
    // scale per 128 columns, RowSplit only. Same values as the PTQ1 blocks, no requantization.
    T5_G128_FP16 = 43,
    // OrbitQuant's STQ weights (TrellisTiles only): 16 x 16 tiles of 1 to 8 bits a weight whose
    // trellis windows hash to unit-variance values (orbitquant/stq_format.h), times one BF16 norm
    // per row over sqrt(K). They multiply an input in the matrix's own rotated basis (RpbhInput).
    // STQ1_5, STQ1_75, STQ2_5 and STQ5 are below, and STQ_ROW_BF16 for the other widths.
    STQ2_ROW_BF16 = 49,
    STQ3_ROW_BF16 = 50,
    STQ4_ROW_BF16 = 51,
    // Signed bytes (Contiguous): the signs of an RPBH rotation and the codes of its activations.
    INT8 = 52,
    STQ1_5_ROW_BF16  = 56,
    STQ1_75_ROW_BF16 = 57,
    STQ2_5_ROW_BF16  = 58,
    STQ5_ROW_BF16    = 67,
    // Plus n: the STQ width of n bits per 16 weights, an even number from 16 to 128 that has no
    // name above. stq_format(n) is the type of any width.
    STQ_ROW_BF16 = 1024,
};

inline constexpr int kStqMinRate = 16, kStqMaxRate = 128;

// Bits per 16 weights of an STQ format; 0 for every other one.
[[nodiscard]] constexpr int stq_rate(QType format) {
    switch (format) {
    case QType::STQ1_5_ROW_BF16: return 24;
    case QType::STQ1_75_ROW_BF16: return 28;
    case QType::STQ2_ROW_BF16: return 32;
    case QType::STQ2_5_ROW_BF16: return 40;
    case QType::STQ3_ROW_BF16: return 48;
    case QType::STQ4_ROW_BF16: return 64;
    case QType::STQ5_ROW_BF16:
        return 80;
    default:
        break;
    }
    const int rate = int(format) - int(QType::STQ_ROW_BF16);
    return rate >= kStqMinRate && rate <= kStqMaxRate && rate % 2 == 0 ? rate : 0;
}

// The STQ format of `rate` bits per 16 weights, an even number from 16 to 128.
[[nodiscard]] constexpr QType stq_format(int rate) {
    switch (rate) {
    case 24:
        return QType::STQ1_5_ROW_BF16;
    case 28:
        return QType::STQ1_75_ROW_BF16;
    case 32:
        return QType::STQ2_ROW_BF16;
    case 40:
        return QType::STQ2_5_ROW_BF16;
    case 48:
        return QType::STQ3_ROW_BF16;
    case 64:
        return QType::STQ4_ROW_BF16;
    case 80:
        return QType::STQ5_ROW_BF16;
    default:
        return QType(int(QType::STQ_ROW_BF16) + rate);
    }
}

[[nodiscard]] constexpr bool is_stq(QType format) { return stq_rate(format) != 0; }

// The library's name of an STQ format's width (`bits` of orbitquant::stq): bits a weight, or for a
// fraction bits per 16 weights.
[[nodiscard]] constexpr int stq_width(QType format) {
    return stq_rate(format) % 16 == 0 ? stq_rate(format) / 16 : stq_rate(format);
}

// The share of a row of k values in the tiles of its 16 rows.
[[nodiscard]] constexpr std::int64_t stq_row_bytes(QType format, std::int64_t k) {
    return k * stq_rate(format) / 128;
}

[[nodiscard]] constexpr bool is_fractional_q4(QType q) {
    return q == QType::FRACTIONAL_Q4_G256 || q == QType::FRACTIONAL_Q4_G256_MMA;
}

// Agention's trellis types, whose expert rows multiply a rotated input.
[[nodiscard]] constexpr bool is_gguf_trellis(QType format) {
    return (format >= QType::GGUF_TQ2_T && format <= QType::GGUF_TQP6) ||
           format == QType::GGUF_TQP7;
}

// The formats of routed experts alone.
[[nodiscard]] constexpr bool is_gguf_expert_only(QType format) {
    return is_gguf_trellis(format) || format == QType::GGUF_T3_2 || format == QType::GGUF_P5_1;
}

[[nodiscard]] constexpr bool is_gguf(QType format) {
    return (format >= QType::GGUF_Q8_0 && format <= QType::GGUF_Q2_0) ||
           format == QType::GGUF_MXFP4 || format == QType::GGUF_NVFP4 ||
           format == QType::GGUF_PTQ1_0 ||
           (format >= QType::GGUF_Q1_0 && format <= QType::GGUF_Q5_1) ||
           is_gguf_trellis(format) || format == QType::GGUF_TQ1_G ||
           format == QType::GGUF_T3_2 || format == QType::GGUF_P5_1;
}

struct GgufBlockShape {
    int elements = 0;
    int bytes    = 0;
};

// ggml-common.h's block sizes; {0, 0} for every non-GGUF format.
[[nodiscard]] constexpr GgufBlockShape gguf_block_shape(QType format) {
    switch (format) {
    case QType::GGUF_Q8_0: return {32, 34};
    case QType::GGUF_Q2_K: return {256, 84};
    case QType::GGUF_Q3_K: return {256, 110};
    case QType::GGUF_Q4_K: return {256, 144};
    case QType::GGUF_Q5_K: return {256, 176};
    case QType::GGUF_Q6_K: return {256, 210};
    case QType::GGUF_IQ2_XXS: return {256, 66};
    case QType::GGUF_IQ2_XS: return {256, 74};
    case QType::GGUF_IQ2_S: return {256, 82};
    case QType::GGUF_IQ3_XXS: return {256, 98};
    case QType::GGUF_IQ3_S: return {256, 110};
    case QType::GGUF_IQ1_S: return {256, 50};
    case QType::GGUF_IQ1_M: return {256, 56};
    case QType::GGUF_IQ4_NL: return {32, 18};
    case QType::GGUF_IQ4_XS: return {256, 136};
    case QType::GGUF_Q4_0:
        return {32, 18};
    case QType::GGUF_Q5_0:
        return {32, 22};
    case QType::GGUF_Q2_0:
        return {64, 18};
    case QType::GGUF_MXFP4: return {32, 17};
    case QType::GGUF_NVFP4: return {64, 36};
    case QType::GGUF_PTQ1_0: return {128, 28};
    case QType::GGUF_Q1_0: return {128, 18};
    case QType::GGUF_Q4_1: return {32, 20};
    case QType::GGUF_Q5_1: return {32, 24};
    case QType::GGUF_TQ1_G: return {256, 58};
    case QType::GGUF_TQ2_T: return {128, 34};
    case QType::GGUF_TQK6: return {128, 26};
    case QType::GGUF_TQK7: return {128, 30};
    case QType::GGUF_TQP5: return {128, 42};
    case QType::GGUF_TQP6: return {128, 50};
    case QType::GGUF_TQP7: return {128, 58};
    case QType::GGUF_T3_2: return {512, 108};
    case QType::GGUF_P5_1: return {128, 40};
    default: return {};
    }
}

struct RowBlockShape {
    int elements = 0;
    int bytes    = 0;
};

// The blocks of BF16_C12_*; {0, 0} for every other format.
[[nodiscard]] constexpr RowBlockShape coded_bf16_block_shape(QType format) {
    switch (format) {
    case QType::BF16_C12_G256:
        return {256, 400};
    case QType::BF16_C12_G320:
        return {320, 496};
    default:
        return {};
    }
}

} // namespace ninfer
