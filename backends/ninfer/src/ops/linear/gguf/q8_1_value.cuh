#pragma once

// One value of the vector kernels' planar q8_1 activation (gguf::vector_activation_bytes): ggml's
// q8_1 numbers, the 32 values of a block held by the 32 lanes of one warp. The quantizers of
// ggml_bridge.cu and the model kernels that write the activation themselves share it, so their
// bytes are the same. Free of the ggml headers, which no NInfer translation unit may see.

#include "ggml_bridge.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::gguf {

// ggml's q8_1 numbers of a block of BF16 values without a division where that gives the same
// numbers. The scale d = amax / 127 (amax = max|x|) is the product amax * c, c the float nearest
// 1/127, corrected by one FMA: amax / 127 rounded to nearest for every BF16 amax. A value
// q = round(x / d) rounds the product x * r, r the reciprocal of d rounded to nearest, corrected by
// one FMA: x / d rounded to nearest for every BF16 x of a block whose amax is at least 2^-112; below
// that (and only there) the division itself. Both were checked over every pair of BF16 numbers
// with |x| <= amax. Only for BF16 values: every caller's are.
__device__ __forceinline__ float q8_1_scale(float amax) {
    constexpr float c = 1.0f / 127.0f;
    const float d0    = __fmul_rn(amax, c);
    return __fmaf_rn(__fmaf_rn(-d0, 127.0f, amax), c, d0);
}

// round(x0 / d) and round(x1 / d) of the block of maximum amax and scale d = q8_1_scale(amax), or
// with Bf16 false (values that need not be BF16 numbers) by the division throughout.
template <bool Bf16 = true>
__device__ __forceinline__ void q8_1_round(float x0, float x1, float amax, float d,
                                           std::int8_t& q0, std::int8_t& q1) {
    if (amax == 0.0f) {
        q0 = q1 = 0;
        return;
    }
    if (!Bf16 || amax < 0x1p-112f) {
        q0 = static_cast<std::int8_t>(roundf(x0 / d));
        q1 = static_cast<std::int8_t>(roundf(x1 / d));
        return;
    }
    const float r  = __frcp_rn(d);
    const float p0 = __fmul_rn(x0, r), p1 = __fmul_rn(x1, r);
    q0 = static_cast<std::int8_t>(roundf(__fmaf_rn(__fmaf_rn(-p0, d, x0), r, p0)));
    q1 = static_cast<std::int8_t>(roundf(__fmaf_rn(__fmaf_rn(-p1, d, x1), r, p1)));
}

// Value i of column `column` (k values a column): qs[column][i] = round(x / d) and, from the
// block's first lane, ds[column][i / 32] = (d, sum) with d = max|x| / 127 over the block and sum
// its unquantized total, both reduced over the warp's lanes in ggml's xor order. Every lane of the
// warp takes part. Bf16: the block's values are BF16 numbers (q8_1_scale, q8_1_round); without
// it d and q are divisions. `transposed` writes PTQ1_0's lane form instead
// (gguf::vector_activation_transposed, k a multiple of 128): value e of 128-value block b at
// qs[column][(e / 16) * (k / 128) * 16 + 16 b + e % 16], and in place of the sum the exact total of
// the block's 32 int8 values, an int16 in the half's bits.
template <bool Bf16 = true>
__device__ __forceinline__ void quantize_q8_1_value(float xi, int i, int column,
                                                    std::int8_t* __restrict__ qs,
                                                    half2* __restrict__ ds, int k,
                                                    bool transposed = false) {
    float amax = fabsf(xi);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
    }
    const float d = Bf16 ? q8_1_scale(amax) : amax / 127.0f;
    std::int8_t q, unused;
    q8_1_round<Bf16>(xi, xi, amax, d, q, unused);
    if (transposed) {
        int total = q;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset, 32);
        }
        const int e = i % 128;
        qs[std::int64_t(column) * k + (e / 16) * (k / 128) * 16 + (i / 128) * 16 + e % 16] = q;
        if (i % 32 == 0) {
            ds[std::int64_t(column) * (k / 32) + i / 32] =
                __halves2half2(__float2half(d), __short_as_half(static_cast<short>(total)));
        }
        return;
    }
    float sum = xi;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
    }
    qs[std::int64_t(column) * k + i] = q;
    if (i % 32 == 0) { ds[std::int64_t(column) * (k / 32) + i / 32] = make_half2(d, sum); }
}

// Values i and i + 1 (i even) of column `column`, held by one lane as a pair, where each half of
// the warp holds the 16 pairs of one 32-value block in order (lane l % 16 the pair 16 b + l % 16):
// the bytes quantize_q8_1_value writes for them. Its value-space xor reductions over offsets
// 16, 8, 4, 2 are lane offsets 8, 4, 2, 1 here, run on each value of the pair, and its last one
// (offset 1) is the in-lane sum of the two, so the sum keeps its bits; the maximum is exact in any
// order. Every lane of the warp takes part; both halves quantize their own block.
//
// quantize_q8_1_pairs takes N such pairs of a lane at once, pair n at (i[n], column[n]), and
// writes the first `count` of them (count the same in every lane): the same bytes as N calls,
// with the N chains of shuffles interleaved so that their latencies overlap. A producer that
// holds several pairs a lane writes them through it; one call a pair keeps the warp waiting on
// each chain in turn.
template <int N>
__device__ __forceinline__ void quantize_q8_1_pairs(const float2 (&x)[N], const int (&i)[N],
                                                    const int (&column)[N],
                                                    std::int8_t* __restrict__ qs,
                                                    half2* __restrict__ ds, int k,
                                                    bool transposed = false, int count = N) {
    float amax[N];
#pragma unroll
    for (int n = 0; n < N; ++n) { amax[n] = fmaxf(fabsf(x[n].x), fabsf(x[n].y)); }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            amax[n] = fmaxf(amax[n], __shfl_xor_sync(0xffffffffu, amax[n], offset, 32));
        }
    }
    float d[N];
    short pair[N];
    int total[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        d[n] = q8_1_scale(amax[n]);
        std::int8_t q0, q1;
        q8_1_round(x[n].x, x[n].y, amax[n], d[n], q0, q1);
        pair[n]  = static_cast<short>((std::uint8_t(q1) << 8) | std::uint8_t(q0));
        total[n] = q0 + q1;
    }
    if (transposed) {
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
            for (int n = 0; n < N; ++n) {
                total[n] += __shfl_xor_sync(0xffffffffu, total[n], offset, 32);
            }
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            if (n >= count) { break; }
            const int e = i[n] % 128;
            *reinterpret_cast<short*>(qs + std::int64_t(column[n]) * k + (e / 16) * (k / 128) * 16 +
                                      (i[n] / 128) * 16 + e % 16) = pair[n];
            if (i[n] % 32 == 0) {
                ds[std::int64_t(column[n]) * (k / 32) + i[n] / 32] = __halves2half2(
                    __float2half(d[n]), __short_as_half(static_cast<short>(total[n])));
            }
        }
        return;
    }
    float s0[N], s1[N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        s0[n] = x[n].x;
        s1[n] = x[n].y;
    }
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            s0[n] += __shfl_xor_sync(0xffffffffu, s0[n], offset, 32);
            s1[n] += __shfl_xor_sync(0xffffffffu, s1[n], offset, 32);
        }
    }
#pragma unroll
    for (int n = 0; n < N; ++n) {
        if (n >= count) { break; }
        *reinterpret_cast<short*>(qs + std::int64_t(column[n]) * k + i[n]) = pair[n];
        if (i[n] % 32 == 0) {
            ds[std::int64_t(column[n]) * (k / 32) + i[n] / 32] = make_half2(d[n], s0[n] + s1[n]);
        }
    }
}

__device__ __forceinline__ void quantize_q8_1_pair(float x0, float x1, int i, int column,
                                                   std::int8_t* __restrict__ qs,
                                                   half2* __restrict__ ds, int k,
                                                   bool transposed = false) {
    const float2 x[1]   = {make_float2(x0, x1)};
    const int at[1]     = {i};
    const int column_[1] = {column};
    quantize_q8_1_pairs<1>(x, at, column_, qs, ds, k, transposed);
}

// Where a producer kernel writes the q8_1 activation of its BF16 output beside it: the planar form
// or the transposed one (gguf::vector_activation_bytes(k, columns) bytes at qs, the scales at
// ds = qs + gguf::vector_activation_scales_offset(k, columns)). Null qs writes nothing.
struct Q8Sink {
    std::int8_t* qs = nullptr;
    half2* ds       = nullptr;
    std::int32_t k  = 0;
    bool transposed = false;

    // Values i and i + 1 of column `column` as quantize_q8_1_pair takes them.
    __device__ __forceinline__ void pair(float x0, float x1, int i, int column) const {
        quantize_q8_1_pair(x0, x1, i, column, qs, ds, k, transposed);
    }

    // A lane's N pairs, the first `count` written, as quantize_q8_1_pairs takes them.
    template <int N>
    __device__ __forceinline__ void pairs(const float2 (&x)[N], const int (&i)[N],
                                          const int (&column)[N], int count = N) const {
        quantize_q8_1_pairs<N>(x, i, column, qs, ds, k, transposed, count);
    }
};

// The sink of the activation at `data` (null: none) of `columns` columns of k values.
inline Q8Sink make_q8_sink(void* data, int k, int columns, bool transposed) {
    if (data == nullptr) { return {}; }
    auto* base = static_cast<std::byte*>(data);
    return {reinterpret_cast<std::int8_t*>(base),
            reinterpret_cast<half2*>(base + vector_activation_scales_offset(k, columns)), k,
            transposed};
}

} // namespace ninfer::ops::gguf
