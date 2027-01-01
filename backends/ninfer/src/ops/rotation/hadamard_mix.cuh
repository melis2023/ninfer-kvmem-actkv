#pragma once

// The block-level steps of ops/rotation/hadamard_mix.h, forward and back: 256 threads share one
// row's k = Blocks * B values. A butterfly runs over the upper or the lower bits of a value's place
// in its block, whole in a thread's registers; between the steps the values lie in shared memory
// askew, so that the lanes of a warp find 32 banks on either side.

#include "ops/rotation/hadamard_mix.h"

namespace ninfer::ops::mixed {

inline constexpr int kThreads = 256;

// B = Upper * Lower, the butterfly sizes, Upper >= Lower.
template <int B>
inline constexpr int kUpper = B == 1024 ? 32 : 16;
template <int B>
inline constexpr int kLower = B / kUpper<B>;

// What a normalized B-point transform multiplies its sums by.
template <int B>
inline constexpr float kFactor = 0.0F;
template <>
inline constexpr float kFactor<128> = 0.08838834764831845F;
template <>
inline constexpr float kFactor<256> = 0.0625F;
template <>
inline constexpr float kFactor<1024> = 0.03125F;

template <int R, int D = 1>
__device__ __forceinline__ void butterfly(float (&v)[R]) {
    if constexpr (D < R) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if ((i & D) == 0) {
                const float a = v[i], b = v[i + D];
                v[i]     = a + b;
                v[i + D] = a - b;
            }
        }
        butterfly<R, 2 * D>(v);
    }
}

template <int B, int Blocks>
struct Row {
    static constexpr int kB = B, kBlocks = Blocks, kK = B * Blocks;
    static constexpr int kU = kUpper<B>, kL = kLower<B>, kStride = B + 16;
    static constexpr int kOwn = (B + kThreads - 1) / kThreads; // places of a block a thread mixes
    using Shared              = float[Blocks * kStride];

    __device__ __forceinline__ static int at(int block, int upper, int lower) {
        return block * kStride + lower * kU + ((upper + lower) & (kU - 1));
    }

    // v = the first butterflies of the values load(i), i the place in the row.
    template <class Load>
    __device__ __forceinline__ static void upper_from(Shared& v, int thread, Load load) {
        for (int g = thread; g < Blocks * kL; g += kThreads) {
            const int block = g / kL, lower = g % kL;
            float r[kU];
#pragma unroll
            for (int u = 0; u < kU; ++u) { r[u] = load(block * B + u * kL + lower); }
            butterfly(r);
#pragma unroll
            for (int u = 0; u < kU; ++u) { v[at(block, u, lower)] = r[u]; }
        }
    }

    // The other butterflies and the factor, in place.
    __device__ __forceinline__ static void lower_in_place(Shared& v, int thread) {
        for (int g = thread; g < Blocks * kU; g += kThreads) {
            const int block = g / kU, upper = g % kU;
            float r[kL];
#pragma unroll
            for (int l = 0; l < kL; ++l) { r[l] = v[at(block, upper, l)]; }
            butterfly(r);
#pragma unroll
            for (int l = 0; l < kL; ++l) { v[at(block, upper, l)] = r[l] * kFactor<B>; }
        }
    }

    // y[i] = sum_j mix[i][j] of the values at place n of the blocks, or with the transposed mix.
    template <bool kTransposed>
    __device__ __forceinline__ static void mixed(const Shared& v, const HadamardMix& basis, int n,
                                                 float (&y)[Blocks]) {
        float h[Blocks];
#pragma unroll
        for (int j = 0; j < Blocks; ++j) { h[j] = v[at(j, n / kL, n % kL)]; }
#pragma unroll
        for (int i = 0; i < Blocks; ++i) {
            float sum = 0.0F;
#pragma unroll
            for (int j = 0; j < Blocks; ++j) {
                sum =
                    __fmaf_rn(basis.mix[kTransposed ? j * Blocks + i : i * Blocks + j], h[j], sum);
            }
            y[i] = sum;
        }
    }

    // sink(place, value) for the places of x' that this thread owns.
    template <class Load, class Sink>
    __device__ __forceinline__ static void forward(Shared& v, const HadamardMix& basis, int thread,
                                                   Load load, Sink sink) {
        upper_from(v, thread, [&](int i) { return load(i) * basis.signs[i]; });
        __syncthreads();
        lower_in_place(v, thread);
        __syncthreads();
#pragma unroll
        for (int o = 0; o < kOwn; ++o) {
            const int n = thread + o * kThreads;
            if (n >= B) { break; }
            float y[Blocks];
            mixed<false>(v, basis, n, y);
#pragma unroll
            for (int i = 0; i < Blocks; ++i) { sink(o * Blocks + i, i * B + n, y[i]); }
        }
    }

    // The row of W whose row of W' is in `v` at place(i): sink(place, value), the values of a
    // warp's lanes next to one another.
    __device__ __forceinline__ static int place(int i) { return at(i / B, i % B / kL, i % B % kL); }

    template <class Sink>
    __device__ __forceinline__ static void back(Shared& v, const HadamardMix& basis, int thread,
                                                Sink sink) {
#pragma unroll
        for (int o = 0; o < kOwn; ++o) {
            const int n = thread + o * kThreads;
            if (n >= B) { break; }
            float y[Blocks];
            mixed<true>(v, basis, n, y);
#pragma unroll
            for (int j = 0; j < Blocks; ++j) { v[at(j, n / kL, n % kL)] = y[j]; }
        }
        __syncthreads();
        lower_in_place(v, thread);
        __syncthreads();
        for (int g = thread; g < Blocks * kL; g += kThreads) {
            const int block = g / kL, lower = g % kL;
            float r[kU];
#pragma unroll
            for (int u = 0; u < kU; ++u) { r[u] = v[at(block, u, lower)]; }
            butterfly(r);
#pragma unroll
            for (int u = 0; u < kU; ++u) {
                const int i = block * B + u * kL + lower;
                sink(i, r[u] * basis.signs[i]);
            }
        }
    }
};

// Calls f(Row<B, Blocks>{}) for the basis' shape.
template <class F>
void with_row(const HadamardMix& basis, F&& f) {
    if (basis.blocks == 3) {
        f(Row<1024, 3>{});
    } else {
        basis.k == 9 * 128 ? f(Row<128, 9>{}) : f(Row<256, 9>{});
    }
}

} // namespace ninfer::ops::mixed
