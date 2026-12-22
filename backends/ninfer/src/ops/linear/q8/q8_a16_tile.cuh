#pragma once

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q8/q8_a16_rows.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The narrow product over row-split Q8 storage on tensor cores, without staging. A block owns 16
// consecutive rows of a matrix and up to eight columns of x; its eight warps own an eighth of K
// each. A dot product may take its inputs in any order as long as both operands take the same one,
// so the fragments follow the loads: of 64 inputs, lane g = lane % 4 loads 16 consecutive codes of
// rows lane / 4 and lane / 4 + 8, and activations of column lane / 4. Codes and activations thus go
// from global memory to the MMA in whole vectors, and 16 rows read their activations once. A lane
// of the rows kernel reads them for four rows, which limits that kernel at eight columns. The codes
// are exact in BF16, and an MMA takes inputs of one scale group, whose scale then weighs its sums.
//
// A warp keeps kQ8TileChunks chunks of 64 inputs in flight beside the ones it computes. The sum of
// a (row, column) does not depend on the number of columns.
inline constexpr int kQ8TileRows   = 16;
inline constexpr int kQ8TileSlices = 8;
inline constexpr int kQ8TileChunks = 2;
inline constexpr int kQ8TileInputs = kQ8TileSlices * kQ8TileChunks * 64; // K is a multiple of it

// A vector of immutable data, issued where the load is written, as pdl::arch_load_weights issues
// the codes'.
__device__ __forceinline__ uint2 q8_tile_load_scales(const void* pointer) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(pointer));
    return v;
#else
    return __ldg(static_cast<const uint2*>(pointer));
#endif
}

// Two INT8 codes of a word as a BF16 pair, exact: 128 plus a code's low seven bits, less 128, or
// 256 for a negative code. Selector 0x7150: codes 0 and 1; 0x7352: codes 2 and 3.
template <int Selector>
__device__ __forceinline__ unsigned q8_tile_code_pair(unsigned codes) {
    union Pair {
        __nv_bfloat162 values;
        unsigned bits;
    } biased, bias, result;

    const unsigned raw = __byte_perm(codes, 0x43004300u, Selector);
    biased.bits        = raw & 0xff7fff7fu;
    bias.bits          = raw & 0xff80ff80u;
    result.values      = __hsub2_rn(biased.values, bias.values);
    return result.bits;
}

template <bool Fp32>
__global__ __launch_bounds__(kQ8TileSlices * 32) void q8_a16_tile_kernel(
    const __nv_bfloat16* x, const Q8RowsProducts products, int k, int padded_k, int tokens) {
    constexpr int Chunks = kQ8TileChunks;
    static_assert(Chunks == 2);
    constexpr int kLane  = 16;
    constexpr int kPhase = Chunks * 4 * kLane;
    __shared__ float part[kQ8TileSlices][4][32];
    // Read at compile-time indices, as bf16_general_gemv_together_kernel reads its products.
    const int block            = static_cast<int>(blockIdx.x);
    const std::uint8_t* codes  = products.codes[0];
    const std::uint8_t* scales = products.scales[0];
    void* out                  = products.out[0];
    int stride                 = products.stride[0];
    int rows                   = products.rows[0];
    int first_block            = products.first_block[0];
#pragma unroll
    for (int i = 1; i < kQ8RowsTogether; ++i) {
        if (i < products.count && block >= products.first_block[i]) {
            codes       = products.codes[i];
            scales      = products.scales[i];
            out         = products.out[i];
            stride      = products.stride[i];
            rows        = products.rows[i];
            first_block = products.first_block[i];
        }
    }
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int slice   = static_cast<int>(threadIdx.x) >> 5;
    const int piece   = lane & 3;
    const int slot    = lane >> 2;
    const int slice_k = k / kQ8TileSlices;
    const int k0      = slice * slice_k;
    const int phases  = slice_k / kPhase;
    const int row[2]  = {(block - first_block) * kQ8TileRows + slot,
                         (block - first_block) * kQ8TileRows + slot + 8};
    const std::uint8_t* code_row[2];
    const std::uint8_t* scale_row[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const std::int64_t stored = min(row[r], rows - 1);
        code_row[r]               = codes + stored * padded_k + k0 + piece * kLane;
        scale_row[r]              = scales + (stored * (padded_k / 32) + k0 / 32) * 2;
    }

    struct Phase {
        uint4 codes[2][Chunks];
        // A word a chunk: the scales of its two groups.
        unsigned scales[2][Chunks];
    };

    const auto load = [&](int phase, Phase& p) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                p.codes[r][c] =
                    pdl::arch_load_weights(code_row[r] + phase * kPhase + c * 4 * kLane);
            }
            const std::uint8_t* const at = scale_row[r] + phase * (kPhase / 16);
            const uint2 words            = q8_tile_load_scales(at);
            p.scales[r][0]               = words.x;
            p.scales[r][1]               = words.y;
        }
    };
    Phase next;
    load(0, next);
    pdl::arch_wait_release();
    const bool live = slot < tokens;
    // After the exchange below a lane holds eight inputs of each group: 0-7, 16-23, 8-15 and 24-31
    // for pieces 0 to 3.
    const __nv_bfloat16* const xs = pdl::arch_coherent(x) +
                                    static_cast<std::int64_t>(live ? slot : 0) * k + k0 +
                                    ((piece >> 1) | ((piece & 1) << 1)) * 8;
    float acc[4]                  = {};
#pragma unroll 1
    for (int phase = 0; phase < phases; ++phase) {
        const Phase now = next;
        uint4 inputs[Chunks][2];
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                inputs[c][h] = make_uint4(0, 0, 0, 0);
                if (live) {
                    inputs[c][h] = load_vec<uint4>(xs + phase * kPhase + c * 4 * kLane + h * 32);
                }
            }
        }
        if (phase + 1 < phases) { load(phase + 1, next); }
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            // Pieces 0 and 1 hold codes of the chunk's first group, 2 and 3 of its second: words 2
            // and 3 of piece p change places with words 0 and 1 of piece p + 2, so that every MMA
            // takes 16 inputs of one group.
            const bool first = piece < 2;
            unsigned words[2][4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4 v    = now.codes[r][c];
                const unsigned p = __shfl_xor_sync(0xffffffffu, first ? v.z : v.x, 2);
                const unsigned q = __shfl_xor_sync(0xffffffffu, first ? v.w : v.y, 2);
                words[r][0]      = first ? v.x : p;
                words[r][1]      = first ? v.y : q;
                words[r][2]      = first ? p : v.z;
                words[r][3]      = first ? q : v.w;
            }
            float sum[2][4] = {};
#pragma unroll
            for (int group = 0; group < 2; ++group) {
                const uint4 v       = inputs[c][group];
                const unsigned b[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned top    = words[0][group * 2 + h];
                    const unsigned bottom = words[1][group * 2 + h];
                    mma_bf16(sum[group][0], sum[group][1], sum[group][2], sum[group][3],
                             q8_tile_code_pair<0x7150>(top), q8_tile_code_pair<0x7150>(bottom),
                             q8_tile_code_pair<0x7352>(top), q8_tile_code_pair<0x7352>(bottom),
                             b[2 * h], b[2 * h + 1]);
                }
            }
#pragma unroll
            for (int group = 0; group < 2; ++group) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float scale = __half2float(__ushort_as_half(
                        static_cast<unsigned short>(now.scales[r][c] >> (group * 16))));
                    acc[2 * r]        = fmaf(sum[group][2 * r], scale, acc[2 * r]);
                    acc[2 * r + 1]    = fmaf(sum[group][2 * r + 1], scale, acc[2 * r + 1]);
                }
            }
        }
    }
    if (slice != 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { part[slice][i][lane] = acc[i]; }
    }
    __syncthreads();
    if (slice != 0) { return; }
#pragma unroll
    for (int s = 1; s < kQ8TileSlices; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i] += part[s][i][lane]; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r      = row[i >> 1];
        const int column = piece * 2 + (i & 1);
        if (r < rows && column < tokens) {
            const std::int64_t at = static_cast<std::int64_t>(column) * stride + r;
            if constexpr (Fp32) {
                static_cast<float*>(out)[at] = acc[i];
            } else {
                static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16(acc[i]);
            }
        }
    }
}

} // namespace ninfer::ops::detail
