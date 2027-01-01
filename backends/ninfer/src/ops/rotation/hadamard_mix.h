#pragma once

// The input rotation of Fermion Research's weights (Neutrino-2, "r51"): a row x of k = blocks * B
// values, B a power of two, becomes
//
//   h[j][b]  = sum_c H[b][c] signs[j B + c] x[j B + c] / sqrt(B)   (H the B-point Walsh-Hadamard
//                                                                  matrix in Sylvester's order)
//   x'[i][b] = sum_j mix[i][j] h[j][b]                              (mix orthogonal)
//
// in FP32. A matrix stored as W' stands for W = W' R, so W x = W' x'. R is orthogonal: rows of W
// are the rows of W' through the transposed steps, the mix first.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kMostMixedBlocks = 9;

struct HadamardMix {
    const float* signs = nullptr; // [k] on the device
    // [blocks][blocks] on the host, row by row: the kernels take it as an argument.
    float mix[kMostMixedBlocks * kMostMixedBlocks] = {};
    int k = 0, blocks = 0;
};

// Whether the kernels take rows of k values in `blocks` blocks: nine of 128 or 256, or three of
// 1024.
[[nodiscard]] bool hadamard_mix_supported(int k, int blocks);

// out[t] = R x[t] for the rows x [rows][k], `x_stride` apart (k when 0). An FP32 `x` may be `out`.
// Of every 256 values, 4 (8 c + q) .. + 3, c and q < 8, lie at 4 (8 q + c): eight lanes that take
// 32 values in a row each find them side by side. Values past the last 256 stay in order. The
// product of two rows of one basis does not depend on it.
void hadamard_mix_rows(const float* x, int rows, const HadamardMix& basis, float* out,
                       cudaStream_t stream, std::int64_t x_stride = 0);
void hadamard_mix_rows(const __nv_bfloat16* x, int rows, const HadamardMix& basis, float* out,
                       cudaStream_t stream, std::int64_t x_stride = 0);

// The same rows in 15 bits for ops::tcq_expert_rows and ops::tcq_rows: with p = max |x'[t]|, the
// integers q = rint(x' * 16256 / p) = 128 h + l, h and l INT8, and scale[t] = p / 16256. `planes`
// [rows][k / 2] holds for the values 4 i .. 4 i + 3 their l in word 2 j and their h in word 2 j
// + 1. j is i, or with `by_lanes` 288 s + 32 b + a for i = 288 s + 9 a + b, a < 32, b < 9: 32 lanes
// that take nine steps in a row each find their inputs side by side. Values past the last 1152 stay
// in order.
struct SplitRows {
    std::uint32_t* planes = nullptr; // [rows][k / 2]
    float* scales         = nullptr; // [rows]
    bool by_lanes         = false;
};

[[nodiscard]] std::size_t split_rows_bytes(int rows, int k); // of planes and scales, 256-aligned
[[nodiscard]] SplitRows split_rows_at(void* memory, int rows, int k, bool by_lanes);

void hadamard_mix_split(const float* x, int rows, const HadamardMix& basis, const SplitRows& out,
                        cudaStream_t stream, std::int64_t x_stride = 0);
void hadamard_mix_split(const __nv_bfloat16* x, int rows, const HadamardMix& basis,
                        const SplitRows& out, cudaStream_t stream, std::int64_t x_stride = 0);

} // namespace ninfer::ops
