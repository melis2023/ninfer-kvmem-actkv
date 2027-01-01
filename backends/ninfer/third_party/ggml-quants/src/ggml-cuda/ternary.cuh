#pragma once

// NInfer: the slice decoder of TernaryNet's routed-expert types T3_2 and P5_1 (ggml-common.h), whose
// layouts come from its llama.cpp fork (MIT). An expert bank mixes the two: a table of T3_2 experts marks
// the P5_1 ones with bit 0 of the expert's base pointer (T3_2_FIVE_LEVELS). A row of K values takes
// K/512*108 bytes as T3_2 and K/128*40 as P5_1, both even, so the address of any row keeps the mark.

#include "common.cuh"

#define T3_2_FIVE_LEVELS 1

static_assert(sizeof(block_t3_2) == 108 && sizeof(block_p5_1) == 40, "wrong ternary block sizes");

// Bytes from 0 .. 2 to -1 .. 1, and from 0 .. 4 to -2 .. 2.
static __device__ __forceinline__ int t3_2_centered(const uint32_t digits) {
    return (int) ((digits + 0x7F7F7F7Fu) ^ 0x80808080u);
}
static __device__ __forceinline__ int p5_1_centered(const uint32_t digits) {
    return (int) ((digits + 0x7E7E7E7Eu) ^ 0x80808080u);
}

// The next base-3 (base-5) digit of four bytes, each a fraction of 256: byte -> byte*base, whose bits
// from 8 up are the digit and whose low byte is the rest. even and odd hold bytes 0, 2 and 1, 3.
static __device__ __forceinline__ uint32_t ternary_next_digits(uint32_t & even, uint32_t & odd, const uint32_t base) {
    even *= base;
    odd  *= base;
    const uint32_t digits = ((even >> 8) & 0x00070007u) | (odd & 0x07000700u);
    even &= 0x00FF00FFu;
    odd  &= 0x00FF00FFu;
    return digits;
}

// The first four base-3 digits of one byte as four bytes.
static __device__ __forceinline__ uint32_t t3_2_digits4(const uint32_t byte) {
    const uint32_t even = ((byte*0x00090001u) & 0x00FF00FFu)*3; // digits 0 and 2
    const uint32_t odd  = ((byte*0x001B0003u) & 0x00FF00FFu)*3; // digits 1 and 3
    return ((even >> 8) & 0x00030003u) | (odd & 0x03000300u);
}

// Slice s (32 values) of the row at `row`, which carries no mark (or of the rows from `row` on, which
// follow each other in whole blocks): eight words of four int8 values each, and in `d` the scale they share. `grid` is t3_2_grid or a copy of it. The two types' four aligned words
// are loaded through one set of addresses, so a kernel's loads do not wait for the branch.
static __device__ __forceinline__ void ggml_cuda_t3_2_slice(
        const uint8_t * __restrict__ row, const int s, const bool five, const float * __restrict__ grid, int q[8], float & d) {
    const int c = s & 3;        // the slice within its group of 128 values
    const int g = (s >> 2) & 3; // T3_2: the group within its block of 512
    const uint8_t * block = row + (five ? (s >> 2)*40 : (s >> 4)*108);
    const uint32_t w0 = *(const uint32_t *) (block + (five ? 36        : 0));
    const uint32_t w1 = *(const uint32_t *) (block + (five ? 32        : 4 + 4*(g >> 1)));
    const uint32_t w2 = *(const uint32_t *) (block + (five ? 8*c + 4   : 28 + 24*g + 4*(c >> 1)));
    const uint32_t w3 = *(const uint32_t *) (block + (five ? 8*c       : 12 + 24*g + 4*c));

    if (five) {
        // Values 4n + j (n < 3) are the digits of the upper seven bits of byte j of w3, values
        // 12 + 4n + j those of w2; their lowest bits and three bits a byte of the block's 48-bit word are
        // the five bits that hold values 24 + j and 28 + j.
        uint32_t even = w3 & 0x00FE00FEu, odd = (w3 >> 8) & 0x00FE00FEu;
#pragma unroll
        for (int n = 0; n < 3; ++n) { q[n] = p5_1_centered(ternary_next_digits(even, odd, 5)); }
        even = w2 & 0x00FE00FEu;
        odd  = (w2 >> 8) & 0x00FE00FEu;
#pragma unroll
        for (int n = 3; n < 6; ++n) { q[n] = p5_1_centered(ternary_next_digits(even, odd, 5)); }
        const uint32_t high = c == 3 ? w0 >> 4 : c == 2 ? (w1 >> 24) | (w0 << 8) : w1 >> (12*c);
        const uint32_t rest = ((high & 0x007u) << 5) | ((high & 0x038u) << 10) | ((high & 0x1C0u) << 15) |
                              ((high & 0xE00u) << 20) | ((w3 & 0x01010101u) << 3) | ((w2 & 0x01010101u) << 4);
        even = rest & 0x00FF00FFu;
        odd  = (rest >> 8) & 0x00FF00FFu;
        q[6] = p5_1_centered(ternary_next_digits(even, odd, 5));
        q[7] = p5_1_centered(ternary_next_digits(even, odd, 5));
        const uint16_t half_bits = (uint16_t) (w0 >> 16);
        d = __half2float(*(const half *) &half_bits);
    } else {
        // Values 4i + k (i < 5) are digit i of byte k of w3; the slice's two bytes of w2 hold values
        // 20 .. 23 and 24 .. 27 in their digits 0 .. 3 and values 28 and 29 in digit 4, and two digits of
        // one byte of w1 values 30 and 31.
        uint32_t even = w3 & 0x00FF00FFu, odd = (w3 >> 8) & 0x00FF00FFu;
#pragma unroll
        for (int i = 0; i < 5; ++i) { q[i] = t3_2_centered(ternary_next_digits(even, odd, 3)); }
        const uint32_t pair = w2 >> (16*(c & 1));
        const uint32_t b0 = pair & 0xFFu, b1 = (pair >> 8) & 0xFFu;
        q[5] = t3_2_centered(t3_2_digits4(b0));
        q[6] = t3_2_centered(t3_2_digits4(b1));
        const uint32_t fifth = (((b0 | (b1 << 16))*81) & 0x00FF00FFu)*3;
        uint32_t last = (w1 >> (16*(g & 1) + 8*(c >> 1))) & 0xFFu;
        if (c & 1) { last = (last*9) & 0xFFu; }
        last = ((last*0x00030001u) & 0x00FF00FFu)*3;
        q[7] = t3_2_centered(((fifth >> 8) & 0x3u) | ((fifth >> 16) & 0x300u) | ((last << 8) & 0x00030000u) | (last & 0x03000000u));
        d = grid[(w0 >> (8*g)) & 0xFFu];
    }
}
