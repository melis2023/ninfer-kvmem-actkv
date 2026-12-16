#pragma once

// The hyper-connection products over 12-bit BF16 blocks (coded_read.cu;
// HyperConnectionMatrix::Format::BF16_C12): the down and up products of a read of up to eight
// tokens, and a matrix decoded to the BF16 words the wider products read.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Values of one block: a row of `up` at hidden 2048 and 2560, half a row at 5120.
[[nodiscard]] constexpr int coded_bf16_block(int lowrank) { return lowrank == 640 ? 320 : lowrank; }

[[nodiscard]] constexpr int coded_bf16_bytes(int block) { return block / 2 * 3 + 16; }

// low [hidden / 8, tokens] = silu(down . normalized / 4) and, for the rows past hidden / 8,
// inject_out [4, tokens] = 2 sigmoid(inject . normalized / 4), with `rows` of [down; inject]. Each
// token accumulates in the same order at every `tokens` up to eight.
void launch_coded_down(int hidden, int tokens, const float* normalized, const void* down,
                       const void* inject, int rows, float* low, float* inject_out,
                       cudaStream_t stream);

// mixed [hidden, tokens] from `low`, the gate rows of `up` and the normalized stack.
void launch_coded_up(int hidden, int tokens, const float* normalized, const float* low,
                     const void* up, __nv_bfloat16* mixed, cudaStream_t stream);

// `values` values of a matrix in blocks of `block` as their BF16 words.
void launch_coded_decode(int block, const void* coded, std::int64_t values, __nv_bfloat16* out,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
