#pragma once

// The MoE of a decode or verification call over OrbitQuant's STQ experts in few launches: the STQ
// side of the decode form in ninfer/ops/moe_experts.h, whose arithmetic is that of the separate
// kernels (stq_rows.h) bit for bit.
//
//   open    the tokens' inputs in the experts' bases, INT8 (beside the caller's routing)
//   up      silu(gate) * up of every routed pair and of the shared expert: a launch for the rows,
//           which also lists the experts of the call, no sort
//   down    the middles, activated, rotated and quantized in one launch, then the down rows of
//           every pair, weighted and summed where they are computed, with the shared expert and y
//
// A block of the down kernel computes 16 rows of y for the whole call.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kStqDecodeTokens = 8;
inline constexpr std::int32_t kStqDecodeTop    = 16;

// Whether the kernels take these experts: widths with decoders of their own and middles in a basis
// without an activation codebook.
[[nodiscard]] bool stq_decode_supported(const GgufMoeWeights& banks, std::int32_t width,
                                        std::int32_t tokens);
// Whether they also take the shared expert of banks.stq.
[[nodiscard]] bool stq_decode_shared_supported(const GgufMoeWeights& banks, std::int32_t width);

// Bytes of the call's state, which lies in the caller's workspace from open to down.
[[nodiscard]] std::size_t stq_decode_state_bytes(std::int32_t hidden, std::int32_t width,
                                                 std::int32_t tokens, std::int32_t top);

// state.stq holds the call's memory from here on.
void stq_decode_open(GgufMoeDecode& state, const Tensor& m, const GgufMoeWeights& banks,
                     WorkspaceArena& workspace, cudaStream_t stream);
// The rows of the pairs with an id, through `banks`; `shared`: and the shared expert's. `missing`:
// a second stage, whose slots without an id keep what the first one listed.
void stq_decode_up(const GgufMoeDecode& state, const std::int32_t* ids, const GgufMoeWeights& banks,
                   bool shared, bool missing, cudaStream_t stream);

struct StqDecodeSum {
    const std::int32_t* ids         = nullptr; // of the first stage and of a second one
    const std::int32_t* missing_ids = nullptr;
    const float* weights            = nullptr; // [tokens][top]
    const float* shared             = nullptr; // [tokens], with the shared expert
    // Rows computed elsewhere, FP32 [count][hidden], with their pairs.
    const float* products             = nullptr;
    const std::int32_t* product_pairs = nullptr;
    const std::int32_t* product_count = nullptr;
    // One of the two: FP32 y, or the 2^-32 fixed-point sum (without the shared expert).
    float* y                  = nullptr;
    unsigned long long* fixed = nullptr;
};

void stq_decode_down(const GgufMoeDecode& state, const GgufMoeWeights& banks,
                     const StqDecodeSum& sum, cudaStream_t stream);

} // namespace ninfer::ops::detail
