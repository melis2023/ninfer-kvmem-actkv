#pragma once

// OrbitQuant's products of one to eight columns by several matrices over one quantized input, in
// one launch: the query, key, value, index and gate of an attention, or the two halves of a
// feed-forward. A launch each leaves most multiprocessors idle while its last blocks end: on an RTX
// 4090 the five matrices of Qwen4-35B-A3B's sparse attention took 19.3 us in a launch each and 6.8
// us in one. The blocks are of 256 or 512 threads and one or two bands of outputs, two or three to
// a multiprocessor, so that they also fit beside the kernel that reads the next weights into the L2
// cache (weight_read_ahead). The library's blocks of up to four bands fill the registers of a whole
// multiprocessor: beside the reads they wait for a second round (an 8,192 x 2,048 matrix of 5 bits:
// 14.3 us, in these blocks 9.0).
// The tiles are decoded by narrow_tiles.cuh; the sums are integers, so the bits are those of the
// library's products.

#include "core/weight.h"
#include "ops/linear/stq/orbit_linear.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

inline constexpr std::int32_t kOrbitVectorColumns = 8;

struct OrbitVectorProduct {
    const Weight* weight = nullptr;
    void* out            = nullptr; // weight->n values a column
    std::int32_t stride  = 0;       // values between the columns' first
    bool bf16            = false;   // else FP32
};

// Every product's out = its matrix times `columns` columns of codes [columns, k] with a scale each.
// The matrices have one width of 2 to 5 bits and one k. False, and nothing launched, where the
// library's own launches serve the call.
[[nodiscard]] bool orbit_vector_products(std::span<const OrbitVectorProduct> products,
                                         const std::int8_t* codes, const float* scales,
                                         std::int32_t columns, cudaStream_t stream);

} // namespace ninfer::ops::detail
