#pragma once

// FP32 products of many rows by a few to a few thousand outputs, out[j][i] = sum_k w[i][k] x[j][k]
// for w row-major [m][k] and rows x[j] (k % 4 == 0, both 16-byte aligned rows): the prompt-side
// FP32 products of a model's small heads (sinks, taps, routers, controllers). A CTA computes a tile
// of 32, 64 or 128 outputs by 64 rows from shared-memory slices of 32 k, each thread a 4 x 4 or
// 8 x 4 block in registers with the next slice's loads in flight; k splits into up to 64 slices so a
// call of few tiles still fills the device, their partial sums reduced by a second launch in slice
// order. Each output is a sequential FMA chain over each slice's k from zero, then the slices' sum
// from the first: the same bits for any batch count and stream, and on every architecture from
// Volta.

#include "core/pdl_arch.cuh"
#include "ops/common/device_multiprocessors.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

inline constexpr int kF32TileProducts = 8;

// Up to kF32TileProducts products of one shape, each with its own weights, rows and outputs.
struct F32TileBatch {
    const float* w[kF32TileProducts] = {};
    const float* x[kF32TileProducts] = {};
    float* out[kF32TileProducts]     = {};
    int count = 0;
};

// Optional rows of two scaled halves: product e's row j is first[j][0, half) * scale[j][0], then
// second[j][0, k - half) * scale[j][1] (first: the batch's x[e]; both `x_stride` apart; scale
// [n][2]), each value one FP32 multiply as its tile loads it, so the products are those of the
// materialized rows bit for bit.
struct F32TileHalves {
    const float* second[kF32TileProducts] = {};
    const float* scale[kF32TileProducts]  = {};
    int half = 0;
};

// The partial sums one product may keep in `split` (f32_tile_gemm): a call of `count` products
// needs count times as many when k >= 128 (no split below that).
inline constexpr std::size_t kF32TileSplitFloats = std::size_t(1) << 20;
[[nodiscard]] inline std::size_t f32_tile_split_floats(int count, int k) noexcept {
    return k >= 128 ? std::size_t(count) * kF32TileSplitFloats : 0;
}

namespace detail {

inline constexpr int kF32TileN = 64, kF32TileK = 32, kF32TileLd = kF32TileK + 4;

template <int BM, int TM, bool Halves>
__global__ void __launch_bounds__((BM / TM) * (kF32TileN / 4))
    f32_tile_kernel(F32TileBatch b, F32TileHalves h, int m, int n, int k, std::int64_t x_stride,
                    std::int64_t out_stride, int slice, int slices, float* split) {
    constexpr int TN = 4, TY = BM / TM, TX = kF32TileN / TN, Threads = TY * TX;
    constexpr int Quads = kF32TileK / 4;
    constexpr int WQ = BM * Quads / Threads, XQ = kF32TileN * Quads / Threads;
    static_assert(BM * Quads % Threads == 0 && kF32TileN * Quads % Threads == 0, "whole loads");
    __shared__ __align__(16) float ws[BM][kF32TileLd];
    __shared__ __align__(16) float xs[kF32TileN][kF32TileLd];
    ninfer::pdl::arch_enter();
    const int e = int(blockIdx.z) / slices, s = int(blockIdx.z) % slices;
    const float* __restrict__ w = b.w[e];
    const float* __restrict__ x = b.x[e];
    // Thread (ty, tx): outputs ty + r TY, rows tx + c TX; a quarter warp reads eight weight rows
    // (conflict-free at the padded stride) and one activation row (a broadcast).
    const int tid = int(threadIdx.x), ty = tid % TY, tx = tid / TY;
    const int i0 = int(blockIdx.y) * BM, j0 = int(blockIdx.x) * kF32TileN;
    const int k_begin = s * slice, k_end = min(k, k_begin + slice);
    float acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
        for (int c = 0; c < TN; ++c) { acc[r][c] = 0.0f; }
    }
    float4 wr[WQ], xr[XQ];
    const auto fetch = [&](int k0) {
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int f = tid + q * Threads, i = i0 + f / Quads, kk = k0 + 4 * (f % Quads);
            wr[q] = i < m && kk < k_end
                        ? *reinterpret_cast<const float4*>(w + std::int64_t(i) * k + kk)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int f = tid + q * Threads, j = j0 + f / Quads, kk = k0 + 4 * (f % Quads);
            if (j >= n || kk >= k_end) {
                xr[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if constexpr (Halves) {
                const bool first = kk < h.half;
                const float4 v   = *reinterpret_cast<const float4*>(
                    (first ? x + kk : h.second[e] + (kk - h.half)) + std::int64_t(j) * x_stride);
                const float sc = h.scale[e][2 * j + (first ? 0 : 1)];
                xr[q]          = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
            } else {
                xr[q] = *reinterpret_cast<const float4*>(x + std::int64_t(j) * x_stride + kk);
            }
        }
    };
    fetch(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += kF32TileK) {
#pragma unroll
        for (int q = 0; q < WQ; ++q) {
            const int f = tid + q * Threads;
            *reinterpret_cast<float4*>(&ws[f / Quads][4 * (f % Quads)]) = wr[q];
        }
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int f = tid + q * Threads;
            *reinterpret_cast<float4*>(&xs[f / Quads][4 * (f % Quads)]) = xr[q];
        }
        __syncthreads();
        if (k0 + kF32TileK < k_end) { fetch(k0 + kF32TileK); }
#pragma unroll
        for (int kk = 0; kk < kF32TileK; kk += 4) {
            float4 a[TM], v[TN];
#pragma unroll
            for (int r = 0; r < TM; ++r) { a[r] = *reinterpret_cast<const float4*>(&ws[ty + r * TY][kk]); }
#pragma unroll
            for (int c = 0; c < TN; ++c) { v[c] = *reinterpret_cast<const float4*>(&xs[tx + c * TX][kk]); }
#pragma unroll
            for (int r = 0; r < TM; ++r) {
#pragma unroll
                for (int c = 0; c < TN; ++c) {
                    acc[r][c] = fmaf(a[r].x, v[c].x, acc[r][c]);
                    acc[r][c] = fmaf(a[r].y, v[c].y, acc[r][c]);
                    acc[r][c] = fmaf(a[r].z, v[c].z, acc[r][c]);
                    acc[r][c] = fmaf(a[r].w, v[c].w, acc[r][c]);
                }
            }
        }
        __syncthreads();
    }
    // One slice: the outputs themselves; several: this slice's plane [n][m] of the product's
    // partial sums.
    float* out          = b.out[e];
    std::int64_t stride = out_stride;
    if (slices > 1) {
        out    = split + std::size_t(e) * kF32TileSplitFloats + std::size_t(s) * n * m;
        stride = m;
    }
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
        for (int c = 0; c < TN; ++c) {
            const int i = i0 + ty + r * TY, j = j0 + tx + c * TX;
            if (i < m && j < n) { out[std::int64_t(j) * stride + i] = acc[r][c]; }
        }
    }
}

// Block (g, e): product e's outputs g, g + grid, ...: the slices' partial sums from the first.
template <int Threads>
__global__ void __launch_bounds__(Threads)
    f32_tile_reduce_kernel(F32TileBatch b, int m, int n, std::int64_t out_stride, int slices,
                           const float* split) {
    ninfer::pdl::arch_enter();
    const int e            = int(blockIdx.y);
    const std::size_t plane = std::size_t(n) * m;
    const float* part       = split + std::size_t(e) * kF32TileSplitFloats;
    for (std::size_t q = std::size_t(blockIdx.x) * Threads + threadIdx.x; q < plane;
         q += std::size_t(gridDim.x) * Threads) {
        float sum = part[q];
        for (int s = 1; s < slices; ++s) { sum += part[std::size_t(s) * plane + q]; }
        b.out[e][std::int64_t(q / std::size_t(m)) * out_stride + std::int64_t(q % std::size_t(m))] = sum;
    }
}

template <int BM, int TM>
inline void f32_tile_launch(int m, int n, int k, const F32TileBatch& b, const F32TileHalves* halves,
                            std::int64_t x_stride, std::int64_t out_stride, float* split,
                            cudaStream_t stream) {
    const int tiles_m = (m + BM - 1) / BM, tiles_n = (n + kF32TileN - 1) / kF32TileN;
    // Slices for about 1.5 waves of one product's tiles, at least 64 k each, partial sums within
    // the product's share of `split`.
    const int sms = ninfer::ops::detail::current_device_multiprocessors(80);
    int slices    = (3 * sms / 2 + tiles_m * tiles_n - 1) / (tiles_m * tiles_n);
    slices        = std::min({slices, 64, k / 64,
                              int(kF32TileSplitFloats / (std::size_t(n) * std::size_t(m)))});
    slices        = std::max(slices, 1);
    const int slice = ((k + slices - 1) / slices + kF32TileK - 1) / kF32TileK * kF32TileK;
    slices          = (k + slice - 1) / slice;
    if (slices > 1 && split == nullptr) {
        throw std::invalid_argument("f32_tile_gemm: a split product needs its scratch");
    }
    const dim3 grid(unsigned(tiles_n), unsigned(tiles_m), unsigned(slices * b.count));
    const int threads = (BM / TM) * (kF32TileN / 4);
    if (halves != nullptr) {
        ninfer::pdl::launch_arch(grid, threads, 0, stream, f32_tile_kernel<BM, TM, true>, b, *halves,
                                 m, n, k, x_stride, out_stride, slice, slices, split);
    } else {
        ninfer::pdl::launch_arch(grid, threads, 0, stream, f32_tile_kernel<BM, TM, false>, b,
                                 F32TileHalves{}, m, n, k, x_stride, out_stride, slice, slices,
                                 split);
    }
    if (slices > 1) {
        constexpr int kThreads  = 256;
        const std::size_t plane = std::size_t(n) * m;
        const unsigned blocks =
            unsigned(std::min<std::size_t>((plane + kThreads - 1) / kThreads, std::size_t(sms) * 4));
        ninfer::pdl::launch_arch(dim3(blocks, unsigned(b.count)), kThreads, 0, stream,
                                 f32_tile_reduce_kernel<kThreads>, b, m, n, out_stride, slices,
                                 static_cast<const float*>(split));
    }
}

} // namespace detail

// out_e[j * out_stride + i] = sum_k w_e[i * k + kk] x_e[j * x_stride + kk] for each product e of
// the batch, i < m, j < n. Requires k % 4 == 0, x_stride % 4 == 0 and 16-byte aligned w and x;
// `split` holds f32_tile_split_floats(count, k) floats (null when that is zero). With `halves`, the
// rows are its two scaled halves (half % 4 == 0).
inline void f32_tile_gemm(int m, int n, int k, const F32TileBatch& b, std::int64_t x_stride,
                          std::int64_t out_stride, float* split, cudaStream_t stream,
                          const F32TileHalves* halves = nullptr) {
    if (m <= 0 || n <= 0 || b.count == 0) { return; }
    if (b.count < 0 || b.count > kF32TileProducts || k % 4 != 0 || x_stride % 4 != 0 ||
        (halves != nullptr && (halves->half % 4 != 0 || halves->half <= 0 || halves->half >= k))) {
        throw std::invalid_argument("f32_tile_gemm: " + std::to_string(b.count) +
                                    " products of k " + std::to_string(k) + ", row stride " +
                                    std::to_string(x_stride));
    }
    if (m <= 32) {
        detail::f32_tile_launch<32, 4>(m, n, k, b, halves, x_stride, out_stride, split, stream);
    } else if (m <= 64) {
        detail::f32_tile_launch<64, 4>(m, n, k, b, halves, x_stride, out_stride, split, stream);
    } else {
        detail::f32_tile_launch<128, 8>(m, n, k, b, halves, x_stride, out_stride, split, stream);
    }
}

} // namespace ninfer::ops
