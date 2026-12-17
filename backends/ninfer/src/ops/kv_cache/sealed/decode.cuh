#pragma once

// Register decoding of the sealed KV codes (format.h): whole 32-bit code words to bytes in the
// tensor-core fragment order, eight or sixteen values a word, with shifts, three-input logic and
// byte permutes only.

#include "ops/common/sm70_emulation.cuh"
#include "ops/kv_cache/sealed/format.h"

#include <cuda_runtime.h>

namespace ninfer::ops::sealed {

// Pre-Turing images multiply signed bytes only (dp4a), so there a decoded byte is the code itself
// and a weight's byte keeps seven bits; every later image takes unsigned operands and the biased
// byte.
#if defined(NINFER_SM70_DEVICE)
inline constexpr unsigned kByteFlip = 0x80808080u;
inline constexpr int kOperandBias   = 0;
inline constexpr int kWeightBits    = 7;
#else
inline constexpr unsigned kByteFlip = 0u;
inline constexpr int kOperandBias   = kByteBias;
inline constexpr int kWeightBits    = 8;
#endif

namespace detail {

// Four biased table entries as the immediate of a byte permute: half of the 128 bias each, so a sum
// of two never carries into the next byte.
template <class Code, int Table, int First>
__device__ __forceinline__ constexpr unsigned table_bytes() {
    unsigned packed = 0;
    for (int i = 0; i < 4; ++i) {
        packed |= static_cast<unsigned>(Code::Tables[Table][First + i] + kByteBias / 2) << (8 * i);
    }
    return packed;
}

// The table entries the low four nibbles of `select` name, each nibble 0..7.
template <class Code, int Table>
__device__ __forceinline__ unsigned table_lookup(unsigned select) {
    constexpr unsigned low = table_bytes<Code, Table, 0>(), high = table_bytes<Code, Table, 4>();
    return __byte_perm(low, high, select);
}

template <class Code, int First>
__device__ __forceinline__ void table_sum(unsigned select0, unsigned select1, unsigned (&out)[2]) {
    out[0] =
        (table_lookup<Code, First>(select0) + table_lookup<Code, First + 1>(select1)) ^ kByteFlip;
    out[1] =
        (table_lookup<Code, First>(select0 >> 16) + table_lookup<Code, First + 1>(select1 >> 16)) ^
        kByteFlip;
}

} // namespace detail

// The word before a chain's first: its last word with every symbol one nibble later.
__device__ __forceinline__ unsigned chain_wrap(unsigned last) { return (last << 4) | (last >> 28); }

// Eight values of a 4-bit code word `x` after word `p`: out[h] holds nibbles 4h..4h+3.
__device__ __forceinline__ void decode_word(Code4, unsigned x, unsigned p, unsigned (&out)[2]) {
    const unsigned select0 = ((x >> 1) & 0x77777777u) ^ ((p >> 2) & 0x33333333u);
    const unsigned select1 = ((x << 1) & 0x66666666u) ^ (p & 0x33333333u);
    detail::table_sum<Code4, 0>(select0, select1, out);
}

// Sixteen values of a 2-bit code word: out[e][h] holds value e of nibbles 4h..4h+3.
__device__ __forceinline__ void decode_word(Code2, unsigned x, unsigned p, unsigned (&out)[2][2]) {
    const unsigned select0 = ((x >> 1) & 0x55555555u) ^ ((p >> 1) & 0x11111111u);
    const unsigned select1 = ((x >> 2) & 0x33333333u) ^ (p & 0x55555555u);
    const unsigned select2 = (x & 0x33333333u) ^ ((p >> 2) & 0x33333333u);
    const unsigned select3 = ((x >> 1) & 0x44444444u) ^ ((p << 1) & 0x66666666u);
    detail::table_sum<Code2, 0>(select0, select1, out[0]);
    detail::table_sum<Code2, 2>(select2, select3, out[1]);
}

template <int Bits>
struct CodeOf;

template <>
struct CodeOf<4> {
    using type = Code4;
};

template <>
struct CodeOf<2> {
    using type = Code2;
};

template <int Bits>
using code_of = typename CodeOf<Bits>::type;

} // namespace ninfer::ops::sealed
