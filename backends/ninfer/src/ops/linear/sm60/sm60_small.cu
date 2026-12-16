#include "ops/linear/sm60/sm60_small.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/math.cuh"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_epilogue.cuh"
#include "ops/linear/sm70/sm70_gemm.h"
#include "ops/linear/sm70/sm70_small.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::sm60 {
namespace {

using sm70::Activation;
using sm70::Destination;
using sm70::kMaxDestinations;
using sm70::small_shape;

#if defined(NINFER_TIER_PASCAL)
using sm70::DestinationEpilogue;
using sm70::row_factor;
using sm70::RowFactor;

constexpr int kWarps      = 8;  // 8 four-row panels = 32 rows per CTA
constexpr int kThreads    = kWarps * 32;
constexpr int kTileRows   = kWarps * 4;
constexpr int kKTile      = 256; // 4 chunks of 64 values (8 half-groups of 32)
constexpr int kHalfGroups = kKTile / 32;
// 36 floats per 32-element half-group: bank-conflict-free float4 LDS.128 across the 8 (g, half)
// pairs in a warp, with 4-way broadcast across the 4 rows of a panel.
constexpr int kStageStride = 36;

struct RowSplitView {
    const std::uint8_t* base    = nullptr;
    const std::uint8_t* high    = nullptr;
    const __half* scales        = nullptr;
    std::int32_t groups_per_row = 0;
    std::int32_t panel_shift    = 0;

    __device__ __forceinline__ const std::uint8_t* record(const std::uint8_t* plane, int bytes,
                                                          std::int32_t row, int group) const {
        const std::int64_t mask = (std::int64_t{1} << panel_shift) - 1;
        return plane + ((row & ~mask) * groups_per_row + (row & mask)) * bytes +
               static_cast<std::int64_t>(group) * (bytes << panel_shift);
    }

    __device__ __forceinline__ float scale(std::int32_t row, int group) const {
        return __half2float(__ldg(scales + static_cast<std::int64_t>(row) * groups_per_row + group));
    }
};

// Two finite E4M3FN bytes (low 16 bits of `codes`) as FP32 times 2^-8, exact for every finite code
// including subnormals.
__device__ __forceinline__ float2 e4m3x2_to_f32x2_x2m8(unsigned codes) {
    const unsigned pair = __byte_perm(codes, 0u, 0x4140u);
    const unsigned bits = ((pair & 0x007f007fu) << 7) | ((pair & 0x00800080u) << 8);
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

// Two E2M1 nibbles (low byte of `code`, low nibble first) as exact FP32 values.
__device__ __forceinline__ float2 e2m1x2_to_f32x2(unsigned code) {
    const unsigned select = ((code & 0x7u) << 4) | ((code & 0x70u) << 8);
    const unsigned bits   = __byte_perm(0x3E3C3800u, 0x46444240u, select) | ((code & 0x8u) << 12) |
                            ((code & 0x80u) << 24);
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

template <int Cols>
__device__ __forceinline__ void fma4(float (&dst)[Cols], const float (&w)[4],
                                     const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                     int vec4, int cols) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        if (c < cols) {
            const float4 xv = *reinterpret_cast<const float4*>(&x_s[c][hg][4 * vec4]);
            dst[c]          = fmaf(w[0], xv.x, dst[c]);
            dst[c]          = fmaf(w[1], xv.y, dst[c]);
            dst[c]          = fmaf(w[2], xv.z, dst[c]);
            dst[c]          = fmaf(w[3], xv.w, dst[c]);
        }
    }
}

template <int Cols>
__device__ __forceinline__ void add_scaled(float (&acc)[Cols], const float (&part)[Cols],
                                           float scale, int cols) {
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        if (c < cols) { acc[c] = fmaf(part[c], scale, acc[c]); }
    }
}

// Every decoder accumulates the 32 elements [chunk * 64 + half * 32, +32) of `row` against the
// staged activations `x_s[0..cols-1][hg][0..31]` into `acc[0..Cols-1]`.

struct Q2Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            view.record(view.base, 16, row, chunk) + 8 * half));
        const float s   = view.scale(row, chunk);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[2] = {raw.x, raw.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned u = words[j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned byte = (u >> (8 * b)) & 0xffu;
                const float w[4]    = {
                    static_cast<float>(static_cast<int>(byte & 3u) - 1),
                    static_cast<float>(static_cast<int>((byte >> 2) & 3u) - 1),
                    static_cast<float>(static_cast<int>((byte >> 4) & 3u) - 1),
                    static_cast<float>(static_cast<int>((byte >> 6) & 3u) - 1),
                };
                fma4(part, w, x_s, hg, 4 * j + b, cols);
            }
        }
        add_scaled(acc, part, s, cols);
    }
};

struct Q4Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            view.record(view.base, 32, row, chunk) + 16 * half));
        const float s   = view.scale(row, chunk);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[4] = {raw.x ^ 0x88888888u, raw.y ^ 0x88888888u, raw.z ^ 0x88888888u,
                                   raw.w ^ 0x88888888u};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned u = words[j];
            const float w0[4] = {
                static_cast<float>(static_cast<int>(u & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 4) & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 8) & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 12) & 0xfu) - 8),
            };
            fma4(part, w0, x_s, hg, 2 * j, cols);
            const float w1[4] = {
                static_cast<float>(static_cast<int>((u >> 16) & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 20) & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 24) & 0xfu) - 8),
                static_cast<float>(static_cast<int>((u >> 28) & 0xfu) - 8),
            };
            fma4(part, w1, x_s, hg, 2 * j + 1, cols);
        }
        add_scaled(acc, part, s, cols);
    }
};

struct Q5Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const uint4 raw  = __ldg(reinterpret_cast<const uint4*>(
            view.record(view.base, 32, row, chunk) + 16 * half));
        const unsigned h = __ldg(reinterpret_cast<const unsigned*>(
            view.record(view.high, 8, row, chunk) + 4 * half));
        const float s    = view.scale(row, chunk);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned u  = words[j];
            const unsigned hb = (~h >> (8 * j)) & 0xffu;
            const float w0[4] = {
                static_cast<float>(static_cast<int>((u & 0xfu) | ((hb & 1u) << 4)) - 16),
                static_cast<float>(static_cast<int>(((u >> 4) & 0xfu) | (((hb >> 1) & 1u) << 4)) -
                                   16),
                static_cast<float>(static_cast<int>(((u >> 8) & 0xfu) | (((hb >> 2) & 1u) << 4)) -
                                   16),
                static_cast<float>(static_cast<int>(((u >> 12) & 0xfu) | (((hb >> 3) & 1u) << 4)) -
                                   16),
            };
            fma4(part, w0, x_s, hg, 2 * j, cols);
            const float w1[4] = {
                static_cast<float>(static_cast<int>(((u >> 16) & 0xfu) | (((hb >> 4) & 1u) << 4)) -
                                   16),
                static_cast<float>(static_cast<int>(((u >> 20) & 0xfu) | (((hb >> 5) & 1u) << 4)) -
                                   16),
                static_cast<float>(static_cast<int>(((u >> 24) & 0xfu) | (((hb >> 6) & 1u) << 4)) -
                                   16),
                static_cast<float>(static_cast<int>(((u >> 28) & 0xfu) | (((hb >> 7) & 1u) << 4)) -
                                   16),
            };
            fma4(part, w1, x_s, hg, 2 * j + 1, cols);
        }
        add_scaled(acc, part, s, cols);
    }
};

struct Q6Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            view.record(view.base, 32, row, chunk) + 16 * half));
        const uint2 h   = __ldg(reinterpret_cast<const uint2*>(
            view.record(view.high, 16, row, chunk) + 8 * half));
        const float s   = view.scale(row, chunk);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
        const unsigned hwords[2] = {h.x ^ 0xaaaaaaaau, h.y ^ 0xaaaaaaaau};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned u  = words[j];
            const unsigned hw = (hwords[j >> 1] >> (16 * (j & 1))) & 0xffffu;
            const float w0[4] = {
                static_cast<float>(static_cast<int>((u & 0xfu) | ((hw & 3u) << 4)) - 32),
                static_cast<float>(static_cast<int>(((u >> 4) & 0xfu) | (((hw >> 2) & 3u) << 4)) -
                                   32),
                static_cast<float>(static_cast<int>(((u >> 8) & 0xfu) | (((hw >> 4) & 3u) << 4)) -
                                   32),
                static_cast<float>(static_cast<int>(((u >> 12) & 0xfu) | (((hw >> 6) & 3u) << 4)) -
                                   32),
            };
            fma4(part, w0, x_s, hg, 2 * j, cols);
            const float w1[4] = {
                static_cast<float>(static_cast<int>(((u >> 16) & 0xfu) | (((hw >> 8) & 3u) << 4)) -
                                   32),
                static_cast<float>(
                    static_cast<int>(((u >> 20) & 0xfu) | (((hw >> 10) & 3u) << 4)) - 32),
                static_cast<float>(
                    static_cast<int>(((u >> 24) & 0xfu) | (((hw >> 12) & 3u) << 4)) - 32),
                static_cast<float>(
                    static_cast<int>(((u >> 28) & 0xfu) | (((hw >> 14) & 3u) << 4)) - 32),
            };
            fma4(part, w1, x_s, hg, 2 * j + 1, cols);
        }
        add_scaled(acc, part, s, cols);
    }
};

struct Q8Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const int g32   = 2 * chunk + half;
        const auto* p   = reinterpret_cast<const uint4*>(view.record(view.base, 32, row, g32));
        const uint4 r0  = __ldg(p);
        const uint4 r1  = __ldg(p + 1);
        const float s   = view.scale(row, g32);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned u = words[j];
            const float w[4] = {
                static_cast<float>(static_cast<std::int8_t>(u & 0xffu)),
                static_cast<float>(static_cast<std::int8_t>((u >> 8) & 0xffu)),
                static_cast<float>(static_cast<std::int8_t>((u >> 16) & 0xffu)),
                static_cast<float>(static_cast<std::int8_t>((u >> 24) & 0xffu)),
            };
            fma4(part, w, x_s, hg, j, cols);
        }
        add_scaled(acc, part, s, cols);
    }
};

struct T2Decoder {
    static constexpr float kValueScale = 1.0f;
    RowSplitView view;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const int g128    = chunk >> 1;
        const int quarter = ((chunk & 1) << 1) | half;
        const uint2 raw   = __ldg(reinterpret_cast<const uint2*>(
            view.record(view.base, 32, row, g128) + 8 * quarter));
        const float s     = view.scale(row, g128);
        float part[Cols];
#pragma unroll
        for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
        const unsigned words[2] = {raw.x ^ 0xaaaaaaaau, raw.y ^ 0xaaaaaaaau};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned u = words[j];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned byte = (u >> (8 * b)) & 0xffu;
                const float w[4]    = {
                    static_cast<float>(static_cast<int>(byte & 3u) - 2),
                    static_cast<float>(static_cast<int>((byte >> 2) & 3u) - 2),
                    static_cast<float>(static_cast<int>((byte >> 4) & 3u) - 2),
                    static_cast<float>(static_cast<int>((byte >> 6) & 3u) - 2),
                };
                fma4(part, w, x_s, hg, 4 * j + b, cols);
            }
        }
        add_scaled(acc, part, s, cols);
    }
};

struct Bf16Decoder {
    static constexpr float kValueScale = 1.0f;
    const __nv_bfloat16* weights       = nullptr;
    std::int32_t k                     = 0;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const auto* p = reinterpret_cast<const uint4*>(
            weights + static_cast<std::int64_t>(row) * k + chunk * 64 + half * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 v    = __ldg(p + j);
            const float w0[4] = {
                __uint_as_float(v.x << 16),
                __uint_as_float(v.x & 0xffff0000u),
                __uint_as_float(v.y << 16),
                __uint_as_float(v.y & 0xffff0000u),
            };
            fma4(acc, w0, x_s, hg, 2 * j, cols);
            const float w1[4] = {
                __uint_as_float(v.z << 16),
                __uint_as_float(v.z & 0xffff0000u),
                __uint_as_float(v.w << 16),
                __uint_as_float(v.w & 0xffff0000u),
            };
            fma4(acc, w1, x_s, hg, 2 * j + 1, cols);
        }
    }
};

struct Fp8Decoder {
    static constexpr float kValueScale = 256.0f; // restores e4m3x2_to_f32x2_x2m8's 2^-8
    const std::uint8_t* codes          = nullptr;
    std::int32_t k                     = 0;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const auto* p           = reinterpret_cast<const uint4*>(
            codes + static_cast<std::int64_t>(row) * k + chunk * 64 + half * 32);
        const uint4 r0          = __ldg(p);
        const uint4 r1          = __ldg(p + 1);
        const unsigned words[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned u = words[j];
            const float2 f0  = e4m3x2_to_f32x2_x2m8(u);
            const float2 f1  = e4m3x2_to_f32x2_x2m8(u >> 16);
            const float w[4] = {f0.x, f0.y, f1.x, f1.y};
            fma4(acc, w, x_s, hg, j, cols);
        }
    }
};

struct Nvfp4Decoder {
    static constexpr float kValueScale = 256.0f; // restores e4m3x2_to_f32x2_x2m8 on the scales
    const std::uint8_t* codes          = nullptr;
    const std::uint8_t* scales         = nullptr;
    std::int32_t k                     = 0;

    template <int Cols>
    __device__ __forceinline__ void dot32(std::int32_t row, int chunk, int half,
                                          const float (*x_s)[kHalfGroups][kStageStride], int hg,
                                          int cols, float (&acc)[Cols]) const {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            codes + static_cast<std::int64_t>(row) * (k / 2) + chunk * 32 + half * 16));
        const int inner = row & 127;
        const std::int64_t at = (static_cast<std::int64_t>(row >> 7) * (k / 64) + chunk) * 512 +
                                (inner & 31) * 16 + (inner >> 5) * 4 + 2 * half;
        const unsigned sb     = __ldg(reinterpret_cast<const std::uint16_t*>(scales + at));
        const float2 sc       = e4m3x2_to_f32x2_x2m8(sb);
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float s[2]        = {sc.x, sc.y};
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            float part[Cols];
#pragma unroll
            for (int c = 0; c < Cols; ++c) { part[c] = 0.0f; }
#pragma unroll
            for (int widx = 0; widx < 2; ++widx) {
                const unsigned u = words[2 * seg + widx];
                const float2 a   = e2m1x2_to_f32x2(u);
                const float2 b   = e2m1x2_to_f32x2(u >> 8);
                const float w0[4] = {a.x, a.y, b.x, b.y};
                fma4(part, w0, x_s, hg, 4 * seg + 2 * widx, cols);
                const float2 c2  = e2m1x2_to_f32x2(u >> 16);
                const float2 d2  = e2m1x2_to_f32x2(u >> 24);
                const float w1[4] = {c2.x, c2.y, d2.x, d2.y};
                fma4(part, w1, x_s, hg, 4 * seg + 2 * widx + 1, cols);
            }
            add_scaled(acc, part, s[seg], cols);
        }
    }
};

// Stage up to kKTile values of columns [col0, col0 + cols) from BF16 into FP32 shared memory.
template <int Cols>
__device__ __forceinline__ void stage_bf16(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                           std::int32_t col0, int cols, int k0, int tile_k,
                                           float (*x_s)[kHalfGroups][kStageStride]) {
    const int tid       = static_cast<int>(threadIdx.x);
    const int vecs_col  = tile_k >> 2; // 4 BF16 values per uint2 load
    const int total     = cols * vecs_col;
    for (int i = tid; i < total; i += kThreads) {
        const int c   = i / vecs_col;
        const int v4  = i - c * vecs_col;
        const int hg  = v4 >> 3;       // 32-element half-group (0..7)
        const int off = (v4 & 7) << 2; // element offset within half-group (0, 4, ..., 28)
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            x + static_cast<std::int64_t>(col0 + c) * k + k0 + (v4 << 2)));
        const float4 f = make_float4(__uint_as_float(raw.x << 16),
                                     __uint_as_float(raw.x & 0xffff0000u),
                                     __uint_as_float(raw.y << 16),
                                     __uint_as_float(raw.y & 0xffff0000u));
        *reinterpret_cast<float4*>(&x_s[c][hg][off]) = f;
    }
}

__device__ __forceinline__ float reduce_panel_row(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

template <class Decoder, int Cols>
__launch_bounds__(kThreads) __global__
    void small_project_kernel(Decoder decoder, std::int32_t rows,
                              const __nv_bfloat16* __restrict__ x, std::int32_t k,
                              std::int32_t col0, std::int32_t cols, DestinationEpilogue epilogue) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __shared__ __align__(16) float x_s[Cols][kHalfGroups][kStageStride];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane & 1;
    const int r    = (lane >> 1) & 3;
    const int g    = lane >> 3;
    const int hg   = (g << 1) | half;

    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * kTileRows + warp * 4 + r;
    const bool row_live    = row < rows;
    const std::int32_t safe_row = row_live ? row : rows - 1;
    const int total_chunks      = k / 64;

    float acc[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) { acc[c] = 0.0f; }

    for (int k0 = 0; k0 < k; k0 += kKTile) {
        const int tile_k = min(kKTile, k - k0);
        stage_bf16<Cols>(x, k, col0, cols, k0, tile_k, x_s);
        __syncthreads();
        const int chunk = (k0 >> 6) + g;
        if (row_live && chunk < total_chunks) {
            decoder.dot32(safe_row, chunk, half, x_s, hg, cols, acc);
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < Cols; ++c) { acc[c] = reduce_panel_row(acc[c]); }
    if ((lane & 0x19) == 0 && row_live) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            if (c < cols) { epilogue(row, col0 + c, acc[c] * Decoder::kValueScale); }
        }
    }
#else
    (void)decoder;
    (void)rows;
    (void)x;
    (void)k;
    (void)col0;
    (void)cols;
    (void)epilogue;
#endif
}

template <class Decoder, int Cols>
__launch_bounds__(kThreads) __global__
    void small_swiglu_kernel(Decoder gate, Decoder up, std::int32_t rows, std::int32_t gate_first,
                             std::int32_t up_first, const __nv_bfloat16* __restrict__ x,
                             std::int32_t k, std::int32_t col0, std::int32_t cols,
                             RowFactor gate_factor, RowFactor up_factor,
                             __nv_bfloat16* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __shared__ __align__(16) float x_s[Cols][kHalfGroups][kStageStride];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane & 1;
    const int r    = (lane >> 1) & 3;
    const int g    = lane >> 3;
    const int hg   = (g << 1) | half;

    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * kTileRows + warp * 4 + r;
    const bool row_live  = i < rows;
    const std::int32_t safe_i = row_live ? i : rows - 1;
    const int total_chunks    = k / 64;

    float acc_g[Cols];
    float acc_u[Cols];
#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }

    for (int k0 = 0; k0 < k; k0 += kKTile) {
        const int tile_k = min(kKTile, k - k0);
        stage_bf16<Cols>(x, k, col0, cols, k0, tile_k, x_s);
        __syncthreads();
        const int chunk = (k0 >> 6) + g;
        if (row_live && chunk < total_chunks) {
            gate.dot32(gate_first + safe_i, chunk, half, x_s, hg, cols, acc_g);
            up.dot32(up_first + safe_i, chunk, half, x_s, hg, cols, acc_u);
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < Cols; ++c) {
        acc_g[c] = reduce_panel_row(acc_g[c]);
        acc_u[c] = reduce_panel_row(acc_u[c]);
    }
    if ((lane & 0x19) == 0 && row_live) {
        const float gs = Decoder::kValueScale * gate_factor(gate_first + i);
        const float us = Decoder::kValueScale * up_factor(up_first + i);
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            if (c < cols) {
                out[static_cast<std::size_t>(col0 + c) * rows + i] =
                    __float2bfloat16_rn(silu(acc_g[c] * gs) * (acc_u[c] * us));
            }
        }
    }
#else
    (void)gate;
    (void)up;
    (void)rows;
    (void)gate_first;
    (void)up_first;
    (void)x;
    (void)k;
    (void)col0;
    (void)cols;
    (void)gate_factor;
    (void)up_factor;
    (void)out;
#endif
}

[[maybe_unused]] RowSplitView row_split_view(const Weight& w, int group) {
    RowSplitView view;
    view.base           = static_cast<const std::uint8_t*>(w.qdata);
    view.high           = static_cast<const std::uint8_t*>(w.qhigh);
    view.scales         = static_cast<const __half*>(w.scales);
    view.groups_per_row = w.padded_shape[1] / group;
    view.panel_shift    = row_split_panel_shift(w.layout);
    return view;
}

template <class F>
void with_decoder(const Weight& w, F&& f) {
    switch (w.qtype) {
    case QType::Q2_G64_FP16:
        return f(Q2Decoder{row_split_view(w, 64)});
    case QType::Q4_G64_FP16:
        return f(Q4Decoder{row_split_view(w, 64)});
    case QType::Q5_G64_FP16:
        return f(Q5Decoder{row_split_view(w, 64)});
    case QType::Q6_G64_FP16:
        return f(Q6Decoder{row_split_view(w, 64)});
    case QType::Q8_G32_FP16:
        return f(Q8Decoder{row_split_view(w, 32)});
    case QType::T2_G128_FP16:
        return f(T2Decoder{row_split_view(w, 128)});
    case QType::BF16:
        return f(Bf16Decoder{static_cast<const __nv_bfloat16*>(w.qdata), w.k});
    case QType::FP8_E4M3FN_ROW_BF16:
        return f(Fp8Decoder{static_cast<const std::uint8_t*>(w.qdata), w.k});
    case QType::NVFP4:
        return f(Nvfp4Decoder{static_cast<const std::uint8_t*>(w.qdata),
                              static_cast<const std::uint8_t*>(w.scales), w.k});
    default:
        break;
    }
    throw std::invalid_argument("sm60 small-T: unsupported weight format");
}

template <class Launch>
void by_columns(std::int32_t tokens, Launch&& launch) {
    for (std::int32_t col0 = 0; col0 < tokens; col0 += 16) {
        const std::int32_t cols = std::min<std::int32_t>(16, tokens - col0);
        if (cols == 1) {
            launch.template operator()<1>(col0, cols);
        } else if (cols <= 2) {
            launch.template operator()<2>(col0, cols);
        } else if (cols <= 4) {
            launch.template operator()<4>(col0, cols);
        } else if (cols <= 8) {
            launch.template operator()<8>(col0, cols);
        } else {
            launch.template operator()<16>(col0, cols);
        }
    }
}

#endif
} // namespace

void small_project(const Activation& x, const Weight& w, std::span<const Destination> destinations,
                   cudaStream_t stream) {
    if (w.k != x.k || !small_shape(w) || destinations.empty() ||
        destinations.size() > kMaxDestinations || x.bf16 == nullptr) {
        throw std::invalid_argument("sm60 small-T: unsupported weight, activation or destinations");
    }
#if defined(NINFER_TIER_PASCAL)
    DestinationEpilogue epilogue;
    for (const Destination& d : destinations) { epilogue.set[epilogue.count++] = d; }
    epilogue.factor = row_factor(w);
    const dim3 grid(static_cast<unsigned>((w.n + kTileRows - 1) / kTileRows));
    with_decoder(w, [&](auto decoder) {
        using Decoder = decltype(decoder);
        by_columns(x.tokens, [&]<int Cols>(std::int32_t col0, std::int32_t cols) {
            small_project_kernel<Decoder, Cols><<<grid, kThreads, 0, stream>>>(
                decoder, w.n, x.bf16, x.k, col0, cols, epilogue);
            CUDA_CHECK(cudaGetLastError());
        });
    });
#else
    (void)stream;
    throw std::logic_error("sm60 small-T: this build does not target Pascal");
#endif
}

void small_swiglu(const Activation& x, const Weight& gate, const Weight* up, Tensor& out,
                  cudaStream_t stream) {
    const std::int32_t rows = out.ne[0];
    const bool joined       = up == nullptr;
    const Weight& up_weight = joined ? gate : *up;
    if (out.dtype != DType::BF16 || out.ne[1] != x.tokens || gate.k != x.k || !small_shape(gate) ||
        x.bf16 == nullptr ||
        (joined ? gate.n != 2 * rows
                : (gate.n != rows || up->n != rows || up->k != x.k || up->qtype != gate.qtype ||
                   !small_shape(*up)))) {
        throw std::invalid_argument("sm60 small-T swiglu: unsupported weights or output");
    }
#if defined(NINFER_TIER_PASCAL)
    const std::int32_t up_first = joined ? rows : 0;
    const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows));
    with_decoder(gate, [&](auto gate_decoder) {
        using Decoder = decltype(gate_decoder);
        with_decoder(up_weight, [&](auto up_decoder) {
            if constexpr (std::is_same_v<decltype(up_decoder), Decoder>) {
                by_columns(x.tokens, [&]<int Cols>(std::int32_t col0, std::int32_t cols) {
                    small_swiglu_kernel<Decoder, Cols><<<grid, kThreads, 0, stream>>>(
                        gate_decoder, up_decoder, rows, 0, up_first, x.bf16, x.k, col0, cols,
                        row_factor(gate), row_factor(up_weight),
                        static_cast<__nv_bfloat16*>(out.data));
                    CUDA_CHECK(cudaGetLastError());
                });
            }
        });
    });
#else
    (void)stream;
    throw std::logic_error("sm60 small-T: this build does not target Pascal");
#endif
}

} // namespace ninfer::ops::detail::sm60
