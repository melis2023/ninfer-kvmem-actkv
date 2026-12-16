#pragma once

// 12-bit BF16 blocks (QType::BF16_C12_*, the layout in core/qtype.h) in registers: the pieces that
// the narrow products (coded_read.cu) and the prompt launches (prompt_read.cu) decode.

#include "ops/hyper_connection/coded_read.h"

#include <cstdint>

namespace ninfer::ops::detail {

template <int Block>
inline constexpr std::int64_t kCodedBytes = coded_bf16_bytes(Block);

__device__ __forceinline__ unsigned coded_word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Eight consecutive values' BF16 words, two a register, from their low bytes, their codes and the
// block's base in every byte of `base4`.
__device__ __forceinline__ uint4 coded_words(unsigned low0, unsigned low1, unsigned codes,
                                             unsigned base4) {
    const unsigned high0 = ((codes & 0x07070707u) + base4) | ((codes << 4) & 0x80808080u);
    const unsigned high1 = (((codes >> 4) & 0x07070707u) + base4) | (codes & 0x80808080u);
    return make_uint4(__byte_perm(low0, high0, 0x5140), __byte_perm(low0, high0, 0x7362),
                      __byte_perm(low1, high1, 0x5140), __byte_perm(low1, high1, 0x7362));
}

// The block's last 16 bytes: its base in every byte, the number of its exceptions (values below the
// base's range) and exception k, the value's index (bits 0-8) under its upper exponent bits (9-15).
__device__ __forceinline__ unsigned coded_base4(const uint4& tail) {
    return (tail.x & 0xffu) * 0x01010101u;
}

__device__ __forceinline__ int coded_exceptions(const uint4& tail) {
    return static_cast<int>((tail.x >> 8) & 0xffu);
}

__device__ __forceinline__ unsigned coded_exception(const uint4& tail, int k) {
    return (coded_word(tail, (k + 1) >> 1) >> (16 * ((k + 1) & 1))) & 0xffffu;
}

// 32 consecutive values of a matrix in blocks of `Block`, run `run` of them.
template <int Block>
struct CodedRun {
    uint4 low[2], codes, tail;
    int part;

    __device__ __forceinline__ static CodedRun load(const unsigned char* matrix, std::int64_t run) {
        constexpr int kParts = Block / 32;
        CodedRun out;
        const auto* p = matrix + run / kParts * kCodedBytes<Block>;
        out.part      = static_cast<int>(run % kParts);
        out.low[0]    = *reinterpret_cast<const uint4*>(p + 32 * out.part);
        out.low[1]    = *reinterpret_cast<const uint4*>(p + 32 * out.part + 16);
        out.codes     = *reinterpret_cast<const uint4*>(p + Block + 16 * out.part);
        out.tail      = *reinterpret_cast<const uint4*>(p + Block / 2 * 3);
        return out;
    }

    // The values' BF16 words at `at`, 16-byte aligned.
    __device__ __forceinline__ void store(void* at) const {
        auto* const out      = static_cast<uint4*>(at);
        const unsigned base4 = coded_base4(tail);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4& b = low[i >> 1];
            out[i]         = coded_words(coded_word(b, (i & 1) * 2), coded_word(b, (i & 1) * 2 + 1),
                                         coded_word(codes, i), base4);
        }
        auto* const words = static_cast<unsigned short*>(at);
        for (int k = 0; k < coded_exceptions(tail); ++k) {
            const unsigned record = coded_exception(tail, k);
            const int index       = static_cast<int>(record & 511u) - 32 * part;
            if (index < 0 || index >= 32) { continue; }
            words[index] =
                static_cast<unsigned short>((words[index] & 0x80ffu) | (record >> 9) << 8);
        }
    }
};

// Values at .. at + 3 of a row of blocks, `at` a multiple of four.
template <int Block>
__device__ __forceinline__ void coded_four(const unsigned char* row, int at, float (&out)[4]) {
    const auto* p        = row + at / Block * kCodedBytes<Block>;
    const int index      = at % Block;
    const auto tail      = *reinterpret_cast<const uint4*>(p + Block / 2 * 3);
    const auto low       = *reinterpret_cast<const unsigned*>(p + index);
    const auto packed    = *reinterpret_cast<const unsigned*>(p + Block + index / 8 * 4);
    const unsigned codes = index & 4 ? packed >> 4 : packed;
    const unsigned high  = ((codes & 0x07070707u) + coded_base4(tail)) | (codes << 4 & 0x80808080u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned top = high >> 8 * i & 0xffu;
        for (int k = 0; k < coded_exceptions(tail); ++k) {
            const unsigned record = coded_exception(tail, k);
            if (static_cast<int>(record & 511u) == index + i) { top = (top & 0x80u) | record >> 9; }
        }
        out[i] = __uint_as_float(top << 24 | (low >> 8 * i & 0xffu) << 16);
    }
}

} // namespace ninfer::ops::detail
