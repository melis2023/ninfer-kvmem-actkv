"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Grouped integer values with one binary16 multiplier per group.

    Q2's stored code is the integer value plus one; other formats use two's complement.
    """

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int
    code_bias: int = 0
    scale_bytes: int = 2


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one 16-bit multiplier per logical row."""

    name: str
    scale_dtype: str = "bf16"


@dataclass(frozen=True, slots=True)
class GgufFormat:
    """One ggml block type, stored as the exporter wrote its blocks: whole blocks per row.

    `ggml_type` is the block type's id in the GGUF tensor directory. A row of K elements is
    K / block_elements consecutive blocks of block_bytes each, so a row subset is a byte copy.
    """

    name: str
    ggml_type: int
    block_elements: int
    block_bytes: int


@dataclass(frozen=True, slots=True)
class RowBlockFormat:
    """One row consists of complete, independently decodable blocks."""

    name: str
    block_elements: int
    block_bytes: int


@dataclass(frozen=True, slots=True)
class CodedBf16Format(RowBlockFormat):
    """BF16 values in 12 bits each, exactly, in whole blocks per row.

    A block of N values is their N low bytes; N / 2 bytes of 4-bit codes, the sign above three bits
    that the block's base completes to the upper seven bits of the exponent (value e of each eight in
    byte e % 4 of their four, values 0-3 in the low nibbles); and 16 bytes: the base, a count of at
    most seven exceptions, and seven 16-bit words, each an exception's upper seven exponent bits
    (bits 9-15) above its index in the block (bits 0-8). An exception is a value below the base's
    range.
    """


@dataclass(frozen=True, slots=True)
class TrellisFormat:
    """OrbitQuant's STQ weights: 16 x 16 tiles of `rate` bits per 16 weights and a BF16 norm per row.

    A tile is a circular bit stream whose windows hash to weights of unit variance; a row's weights
    are those times its norm over sqrt(K), in the basis its Use's RPBH tables name.
    """

    name: str
    rate: int

    def row_bytes(self, k: int) -> int:
        """The share of a row of k values in the tiles of its 16 rows."""
        return k * self.rate // 128


@dataclass(frozen=True, slots=True)
class CodeRowFormat:
    """Rows of codes of `rate` bits per four weights with FP16 scales, as Fermion Research stores them.

    With a `group_size`, a code of rate / 4 bits stands for one of the 2 ** (rate / 4) centroids of
    the normal distribution (NF_CENTROIDS, ascending) and every `group_size` columns have a scale;
    the first code takes the lowest bits of the first byte. Without one, a row is whole trellises of
    576 weights, each a circular bit stream of 144 steps, the first bit the highest of the first
    byte: the 16 bits that end with a step's last bit, hashed, select four signed codes of a table
    that the parameter's Use names, and the row has one scale.
    """

    name: str
    rate: int
    group_size: int | None = None

    def row_bytes(self, k: int) -> int:
        return k * self.rate // 32

    def scales(self, k: int) -> int:
        """The FP16 words of a row of k values."""
        return 1 if self.group_size is None else k // self.group_size


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Nvfp4Format
    | Fp8RowFormat
    | GgufFormat
    | RowBlockFormat
    | TrellisFormat
    | CodeRowFormat
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)
# Binary16 values and unsigned 16-bit words as stored (an STQ matrix's sign vectors and its trellis
# words, which the engine decodes itself).
FP16 = DirectFormat("fp16", 2)
UINT16 = DirectFormat("uint16", 2)
# Signed bytes: the signs of an RPBH rotation and the codes of an activation codebook.
INT8 = DirectFormat("int8", 1)

Q2_G64_FP16 = QuantFormat("q2_g64_fp16", 2, 64, -1, 2, code_bias=1)
Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -127, 127)
# OCP MXFP8: E4M3FN codes with one E8M0 exponent scale byte per 32 columns.
MXFP8 = QuantFormat("mxfp8", 8, 32, 0, 255, scale_bytes=1)
# Ternary: two-bit two's-complement codes over {-1, 0, +1} (0b10 is outside the language),
# one binary16 multiplier per 128 columns; the native form of ternary checkpoints.
T2_G128_FP16 = QuantFormat("t2_g128_fp16", 2, 128, -1, 1)
NVFP4 = Nvfp4Format("nvfp4", 16)
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")
FP8_E4M3FN_ROW_FP16 = Fp8RowFormat("fp8_e4m3fn_row_fp16", "fp16")

# ggml block types (ggml-common.h), kept byte for byte.
GGUF_Q2_K = GgufFormat("gguf_q2_k", 10, 256, 84)
GGUF_Q3_K = GgufFormat("gguf_q3_k", 11, 256, 110)
GGUF_Q4_K = GgufFormat("gguf_q4_k", 12, 256, 144)
GGUF_Q5_K = GgufFormat("gguf_q5_k", 13, 256, 176)
GGUF_Q6_K = GgufFormat("gguf_q6_k", 14, 256, 210)
GGUF_IQ2_XXS = GgufFormat("gguf_iq2_xxs", 16, 256, 66)
GGUF_IQ2_XS = GgufFormat("gguf_iq2_xs", 17, 256, 74)
GGUF_IQ3_XXS = GgufFormat("gguf_iq3_xxs", 18, 256, 98)
GGUF_IQ1_S = GgufFormat("gguf_iq1_s", 19, 256, 50)
GGUF_IQ4_NL = GgufFormat("gguf_iq4_nl", 20, 32, 18)
GGUF_IQ3_S = GgufFormat("gguf_iq3_s", 21, 256, 110)
GGUF_IQ2_S = GgufFormat("gguf_iq2_s", 22, 256, 82)
GGUF_IQ4_XS = GgufFormat("gguf_iq4_xs", 23, 256, 136)
GGUF_IQ1_M = GgufFormat("gguf_iq1_m", 29, 256, 56)
GGUF_Q8_0 = GgufFormat("gguf_q8_0", 8, 32, 34)
GGUF_Q4_0 = GgufFormat("gguf_q4_0", 2, 32, 18)
GGUF_Q5_0 = GgufFormat("gguf_q5_0", 6, 32, 22)
# Two-bit codes over {-1, 0, 1, 2} * d, 64 per block with one binary16 d (GSQ-RCO's Q2_0).
GGUF_Q2_0 = GgufFormat("gguf_q2_0", 42, 64, 18)
# An E8M0 exponent byte and 32 E2M1 codes (OCP MXFP4), 16 bytes of nibbles.
GGUF_MXFP4 = GgufFormat("gguf_mxfp4", 39, 32, 17)
# Four UE4M3 scale bytes, one per 16 values, then 64 E2M1 codes in 32 bytes of nibbles (ggml's
# NVFP4): value j of sub-block s is the low nibble of byte 8 s + j for j < 8, the high nibble of
# byte 8 s + j - 8 otherwise.
GGUF_NVFP4 = GgufFormat("gguf_nvfp4", 40, 64, 36)
# PrismML's ternary PTQ1_0 (ggml-org/llama.cpp#29672): 128 values {-1, 0, 1} * d a block, 24 bytes
# of five base-3 digits, 2 bytes of four, then the binary16 d. Value 16 t + i (i < 16) is digit t of
# byte i, 80 + 8 t + i digit t of byte 16 + i, 120 + 2 t + h digit t of byte 24 + h; digit t of byte
# q is ((q * 3^t) mod 256) * 3 >> 8.
GGUF_PTQ1_0 = GgufFormat("gguf_ptq1_0", 143, 128, 28)
# Two forks use GGUF id 144. The reader maps the dense TQ1_G dialect to a distinct
# internal key. Only the format name, never this key, appears in a NInfer object.
GGUF_TQ1_G = GgufFormat("gguf_tq1_g", -144, 256, 58)
# One bit over {-1, +1} * d, 128 per block: the binary16 d, then value j at bit j % 8 of byte j / 8.
GGUF_Q1_0 = GgufFormat("gguf_q1_0", 41, 128, 18)
# Unsigned codes c standing for c * d + m, 32 per block: the binary16 d and m, (Q5_1: the word of fifth
# bits,) then value j < 16 in the low nibble of byte j and value j + 16 in its high nibble.
GGUF_Q4_1 = GgufFormat("gguf_q4_1", 3, 32, 20)
GGUF_Q5_1 = GgufFormat("gguf_q5_1", 7, 32, 24)
# Agention's trellis types (https://gitlab.com/agentionai-group/llama.cpp): 128 values of one binary16 d,
# then a circular bit stream whose steps select points of a fixed codebook.
GGUF_TQ2_T = GgufFormat("gguf_tq2_t", 144, 128, 34)
GGUF_TQK6 = GgufFormat("gguf_tqk6", 145, 128, 26)
GGUF_TQK7 = GgufFormat("gguf_tqk7", 146, 128, 30)
GGUF_TQP5 = GgufFormat("gguf_tqp5", 147, 128, 42)
GGUF_TQP6 = GgufFormat("gguf_tqp6", 148, 128, 50)
GGUF_TQP7 = GgufFormat("gguf_tqp7", 149, 128, 58)
# TernaryNet's routed-expert types (its llama.cpp fork, branch qwen4). T3_2: 512 values {-1, 0, 1} in
# four groups of 128, each times one entry of a fixed FP32 grid: four grid codes, 4 x 2 bytes of four
# base-3 digits, 4 x 24 bytes of five. P5_1: 128 values {-2 .. 2} times one binary16 d: 38 code bytes,
# then d. The experts of one bank mix the two; the engine tells them apart expert by expert.
GGUF_T3_2 = GgufFormat("gguf_t3_2", 67, 512, 108)
GGUF_P5_1 = GgufFormat("gguf_p5_1", 64, 128, 40)
BF16_C12_G256 = CodedBf16Format("bf16_c12_g256", 256, 400)
BF16_C12_G320 = CodedBf16Format("bf16_c12_g320", 320, 496)
NF3_G128_FP16 = CodeRowFormat("nf3_g128_fp16", 12, 128)
NF4_G128_FP16 = CodeRowFormat("nf4_g128_fp16", 16, 128)
NF5_G64_FP16 = CodeRowFormat("nf5_g64_fp16", 20, 64)
TCQ1_ROW_FP16 = CodeRowFormat("tcq1_row_fp16", 4)
TCQ1_25_ROW_FP16 = CodeRowFormat("tcq1_25_row_fp16", 5)
TCQ1_5_ROW_FP16 = CodeRowFormat("tcq1_5_row_fp16", 6)
TCQ1_75_ROW_FP16 = CodeRowFormat("tcq1_75_row_fp16", 7)
TCQ2_ROW_FP16 = CodeRowFormat("tcq2_row_fp16", 8)


DIRECT_FORMATS = MappingProxyType(
    {item.name: item for item in (BF16, FP32, INT32, FP16, UINT16, INT8)}
)
QUANT_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            Q2_G64_FP16,
            Q4_G64_FP16,
            Q5_G64_FP16,
            Q6_G64_FP16,
            Q8_G32_FP16,
            MXFP8,
            T2_G128_FP16,
        )
    }
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
FP8_ROW_FORMATS = MappingProxyType(
    {item.name: item for item in (FP8_E4M3FN_ROW_BF16, FP8_E4M3FN_ROW_FP16)}
)
GGUF_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            GGUF_Q2_K,
            GGUF_Q3_K,
            GGUF_Q4_K,
            GGUF_Q5_K,
            GGUF_Q6_K,
            GGUF_IQ2_XXS,
            GGUF_IQ2_XS,
            GGUF_IQ3_XXS,
            GGUF_IQ1_S,
            GGUF_IQ4_NL,
            GGUF_IQ3_S,
            GGUF_IQ2_S,
            GGUF_IQ4_XS,
            GGUF_IQ1_M,
            GGUF_Q8_0,
            GGUF_Q4_0,
            GGUF_Q5_0,
            GGUF_Q2_0,
            GGUF_MXFP4,
            GGUF_NVFP4,
            GGUF_PTQ1_0,
            GGUF_TQ1_G,
            GGUF_Q1_0,
            GGUF_Q4_1,
            GGUF_Q5_1,
            GGUF_TQ2_T,
            GGUF_TQK6,
            GGUF_TQK7,
            GGUF_TQP5,
            GGUF_TQP6,
            GGUF_TQP7,
            GGUF_T3_2,
            GGUF_P5_1,
        )
    }
)
GGUF_FORMATS_BY_TYPE = MappingProxyType(
    {item.ggml_type: item for item in GGUF_FORMATS.values()}
)
CODED_BF16_FORMATS = MappingProxyType(
    {item.name: item for item in (BF16_C12_G256, BF16_C12_G320)}
)
FRACTIONAL_Q4_G256_MMA = RowBlockFormat("fractional_q4_g256_mma", 256, 132)
FRACTIONAL_Q4_G256 = RowBlockFormat("fractional_q4_g256", 256, 132)
ROW_BLOCK_FORMATS = MappingProxyType({
    **CODED_BF16_FORMATS,
    FRACTIONAL_Q4_G256_MMA.name: FRACTIONAL_Q4_G256_MMA,
    FRACTIONAL_Q4_G256.name: FRACTIONAL_Q4_G256,
})
# Every STQ width: 1 to 8 bits in steps of 1/8, its point written as "_".
TRELLIS_FORMATS = MappingProxyType(
    {item.name: item for item in (
        TrellisFormat(f"stq{rate / 16:g}_row_bf16".replace(".", "_"), rate)
        for rate in range(16, 129, 2))}
)
# The columns of one trellis of the tcq*_row_fp16 formats.
TCQ_COLUMNS = 576
CODE_ROW_FORMATS = MappingProxyType(
    {item.name: item for item in (NF3_G128_FP16, NF4_G128_FP16, NF5_G64_FP16, TCQ1_ROW_FP16,
                                  TCQ1_25_ROW_FP16, TCQ1_5_ROW_FP16, TCQ1_75_ROW_FP16,
                                  TCQ2_ROW_FP16)}
)
# The positive centroids of the nf formats by bits, FP32, ascending; the negative ones mirror them.
NF_CENTROIDS = MappingProxyType(
    {
        3: (0.2450942, 0.7560053, 1.3439093, 2.1519456),
        4: (0.128395, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325895),
        5: (0.0659805, 0.1983227, 0.3318240, 0.4673115, 0.6057003, 0.7480425, 0.8955948, 1.0499164,
            1.2130193, 1.3876137, 1.5775354, 1.7885486, 2.0300245, 2.3189867, 2.6922829, 3.2617583),
    }
)
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **FP8_ROW_FORMATS,
        **GGUF_FORMATS,
        **ROW_BLOCK_FORMATS,
        **TRELLIS_FORMATS,
        **CODE_ROW_FORMATS,
    }
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "FP16",
    "UINT16",
    "INT8",
    "Q2_G64_FP16",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "NVFP4",
    "FP8_E4M3FN_ROW_BF16",
    "FP8_E4M3FN_ROW_FP16",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "NVFP4_FORMATS",
    "FP8_ROW_FORMATS",
    "GGUF_FORMATS",
    "CODED_BF16_FORMATS",
    "ROW_BLOCK_FORMATS",
    "TRELLIS_FORMATS",
    "TrellisFormat",
    "RowBlockFormat",
    "FRACTIONAL_Q4_G256",
    "FRACTIONAL_Q4_G256_MMA",
    "GGUF_FORMATS_BY_TYPE",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Nvfp4Format",
    "Fp8RowFormat",
    "GgufFormat",
    "CodedBf16Format",
    "NumericFormat",
    "get_format",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
