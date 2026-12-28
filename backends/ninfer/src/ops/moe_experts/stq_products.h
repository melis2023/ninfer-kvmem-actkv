// The routed experts of a decode call in OrbitQuant's STQ, for the families whose experts are wider
// than Qwen's (stq_decode.h runs those): the products of stq_rows.h, with the activation, the
// rotation and the quantization of a pair's middle in one launch between them. The bits are those
// of the separate steps in calls of any length.
#pragma once

#include "core/weight.h"
#include "ops/moe_experts/stq_activation.h"
#include "ops/moe_experts/stq_rows.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace ninfer::ops {

inline constexpr std::int32_t kStqProductTokens = 8;

// A layer's experts: the gate rows and then the up rows of `width` each (the up rows alone with
// ClampedRelu2) over `hidden` values, and `hidden` rows over `width` middles.
struct StqProductBanks {
    StqExpertBank first, down;
    RpbhInput input, middle;
    StqActivation activation;
    std::int32_t hidden = 0, width = 0, top = 0;
    std::int32_t experts = 0; // of the banks' tables
};

// The expert of every pair [tokens][top] of a call, -1 for a pair of another device. `missing_ids`
// has its values, and those experts are on the device, only after `arrive`.
struct StqProductPairs {
    const std::int32_t* ids         = nullptr;
    const std::int32_t* missing_ids = nullptr;
    std::function<void()> arrive;
};

// Where the products go, one of the three: the rows [tokens * top][hidden] of the pairs with an id,
// FP32 or rounded to BF16, or the 2^-32 fixed-point sums [tokens][hidden] by `weights`
// [tokens][top].
struct StqProductOut {
    float* rows               = nullptr;
    __nv_bfloat16* bf16_rows  = nullptr;
    unsigned long long* fixed = nullptr;
    const float* weights      = nullptr;
};

[[nodiscard]] bool stq_products_supported(const StqProductBanks& banks, std::int32_t tokens);

// Bytes of the workspace, 256-byte aligned memory, for calls of up to `tokens` tokens.
[[nodiscard]] std::size_t stq_products_bytes(std::int32_t hidden, std::int32_t width,
                                             std::int32_t tokens, std::int32_t top,
                                             std::int32_t experts);

// `input`: the tokens' rows in the basis banks.input.
void stq_products(const StqProductBanks& banks, std::int32_t tokens, const StqExpertInput& input,
                  const StqProductPairs& pairs, const StqProductOut& out, void* workspace,
                  cudaStream_t stream);

} // namespace ninfer::ops
