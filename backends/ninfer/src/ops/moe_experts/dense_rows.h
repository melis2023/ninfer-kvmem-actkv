#pragma once

// Routed-expert products over dense rows: BF16 banks, and MXFP8 banks (E4M3 codes with an E8M0
// scale per 32 columns), for the pairs a routing groups by expert (gguf::MoeRouting). Inkling 2's
// UD-Q8_K_XL and MXFP8 artifacts store their routed experts this way.
//
// out[p][r] = sum_j W_e[r][j] x[p / x_div][j] in FP32 for every pair p of an active expert e (the
// routing's grouping: pairs sorted[bounds[e], bounds[e + 1]), experts active[0, *active_count), at
// most max_active of them). x holds BF16 rows of k values (a token's for x_div top_k, a pair's own
// for 1); other pairs' rows of out are left as they are.
//
// Two routes, each giving a sum that depends only on its row and pair: the same bits on every call,
// whatever the call's other pairs.
//  - CUDA cores (every card): lane l of a warp adds the products of columns [8 l, 8 l + 8) of each
//    256 in column order, then the warp adds its lanes' sums.
//  - Tensor cores (sm_80 and newer, k a multiple of 32): BF16 m16n8k16 products with FP32 sums, an
//    MXFP8 row entering as its codes times 2^-8 (exact in BF16). Each 32 columns' products are
//    summed alone, then added to the row's FP32 sum in column order, an MXFP8 group's sum first
//    multiplied by the group's scale times 2^8.
// On either route an MXFP8 bank gives the bits of a BF16 bank holding the same values.
//
// The device profile's key "moe_dense_rows/bf16" or "moe_dense_rows/mxfp8" names the route of a
// call of `pairs` pairs (the call's width): "simt" or "mma". Without an answer, calls of
// kDenseRowsMmaPairs pairs or more take tensor cores where the card has them.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kDenseRowsMmaPairs = 1024;

enum class DenseRowsRoute : std::uint8_t { Simt, Mma };

// The route a call of `pairs` pairs over rows of k values takes on the current device.
[[nodiscard]] DenseRowsRoute dense_rows_route(bool mxfp8, int pairs, int k);

// W_e: the `rows` x `k` BF16 rows at table[e] (16-byte aligned), k % 8 == 0.
void bf16_expert_rows(const void* const* table, int rows, int k, const std::int32_t* bounds,
                      const std::int32_t* sorted, const std::int32_t* active,
                      const std::int32_t* active_count, int max_active, int pairs,
                      const __nv_bfloat16* x, int x_div, float* out, cudaStream_t stream);

// W_e: `rows` rows of k E4M3 codes at codes_table[e] (8-byte aligned) and of k / 32 E8M0 scales at
// scales_table[e], k % 32 == 0.
void mxfp8_expert_rows(const void* const* codes_table, const void* const* scales_table, int rows,
                       int k, const std::int32_t* bounds, const std::int32_t* sorted,
                       const std::int32_t* active, const std::int32_t* active_count,
                       int max_active, int pairs, const __nv_bfloat16* x, int x_div, float* out,
                       cudaStream_t stream);

} // namespace ninfer::ops
