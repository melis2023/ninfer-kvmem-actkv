#pragma once

// Implements: include/ninfer/ops/target_logprobs.h
// Match: contiguous BF16 or FP32 [physical_rows,C], I32 [C], and FP32 [C].
// Algorithm assumptions: one CTA per column (1,024 threads for at most kTargetLogprobsWideColumns
// columns, 256 otherwise) performs a single-pass online logsumexp: 16-byte loads, several in flight
// per thread, each group of loaded values rescaling the running sum once.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kTargetLogprobsBlock       = 256;
inline constexpr int kTargetLogprobsWideBlock   = 1024;
inline constexpr int kTargetLogprobsWideColumns = 32;

// Logits are BF16, or FP32 where the head writes its unrounded sums.
__device__ __forceinline__ float logprob_logit(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

__device__ __forceinline__ float logprob_logit(float value) { return value; }

template <int BlockSize>
__device__ __forceinline__ float target_logprobs_block_max(float value) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ float warp_maxima[kWarps];
    __shared__ float result;

    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    value          = warp_max(value);
    if (lane == 0) { warp_maxima[warp] = value; }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarps ? warp_maxima[lane] : -CUDART_INF_F;
        value = warp_max(value);
        if (lane == 0) { result = value; }
    }
    __syncthreads();
    return result;
}

// One logit into a thread's running maximum and sum. A -inf logit (a token the distribution
// excludes, see target_logprobs.h) adds nothing; it is skipped, as expf(-inf - -inf) would
// NaN-poison a sum that has seen no finite value yet.
__device__ __forceinline__ void target_logprobs_add(float value, float& maximum, float& sum) {
    if (value == -CUDART_INF_F) { return; }
    const float next = fmaxf(maximum, value);
    if (next > maximum) { sum *= expf(maximum - next); }
    maximum = next;
    sum += expf(value - maximum);
}

// Unroll 16-byte vectors of logits into the running maximum and sum, rescaling the sum once. Once
// the maximum is finite, an excluded (-inf) logit's expf(-inf) adds exactly 0.
template <int Unroll, typename Logit>
__device__ __forceinline__ void target_logprobs_add_vectors(const uint4 (&vectors)[Unroll],
                                                            float& maximum, float& sum) {
    constexpr int kPerVector = 16 / static_cast<int>(sizeof(Logit));
    float values[Unroll * kPerVector];
#pragma unroll
    for (int u = 0; u < Unroll; ++u) {
        if constexpr (sizeof(Logit) == 2) {
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&vectors[u]);
#pragma unroll
            for (int j = 0; j < kPerVector / 2; ++j) {
                const float2 pair                     = __bfloat1622float2(pairs[j]);
                values[u * kPerVector + 2 * j]     = pair.x;
                values[u * kPerVector + 2 * j + 1] = pair.y;
            }
        } else {
            const auto* floats = reinterpret_cast<const float*>(&vectors[u]);
#pragma unroll
            for (int j = 0; j < kPerVector; ++j) { values[u * kPerVector + j] = floats[j]; }
        }
    }
    float group = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < Unroll * kPerVector; ++i) { group = fmaxf(group, values[i]); }
    if (group == -CUDART_INF_F) { return; }
    const float next = fmaxf(maximum, group);
    sum *= expf(maximum - next);
    maximum   = next;
    float add = 0.0f;
#pragma unroll
    for (int i = 0; i < Unroll * kPerVector; ++i) { add += expf(values[i] - next); }
    sum += add;
}

template <int BlockSize, typename Logit>
__launch_bounds__(BlockSize) __global__
    void target_logprobs_kernel(const Logit* logits, const std::int32_t* target_ids, float* output,
                                std::int32_t valid_rows, std::int32_t physical_rows) {
    constexpr int kPerVector = 16 / static_cast<int>(sizeof(Logit));
    constexpr int kUnroll    = 4;
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const Logit* row_logits   = logits + static_cast<std::int64_t>(column) * physical_rows;
    const int thread          = static_cast<int>(threadIdx.x);

    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    // Rows before the column's first 16-byte boundary, the vectors, then the remaining rows.
    const auto address = reinterpret_cast<std::uintptr_t>(row_logits);
    const std::int32_t head =
        min(valid_rows, static_cast<std::int32_t>(((16U - (address & 15U)) & 15U) / sizeof(Logit)));
    if (thread < head) { target_logprobs_add(logprob_logit(row_logits[thread]), local_max, local_sum); }
    const auto* vectors         = reinterpret_cast<const uint4*>(row_logits + head);
    const std::int32_t count    = (valid_rows - head) / kPerVector;
    std::int32_t vector         = thread;
    for (; vector + (kUnroll - 1) * BlockSize < count; vector += kUnroll * BlockSize) {
        uint4 loaded[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { loaded[u] = __ldg(vectors + vector + u * BlockSize); }
        target_logprobs_add_vectors<kUnroll, Logit>(loaded, local_max, local_sum);
    }
    for (; vector < count; vector += BlockSize) {
        const uint4 loaded[1] = {__ldg(vectors + vector)};
        target_logprobs_add_vectors<1, Logit>(loaded, local_max, local_sum);
    }
    for (std::int32_t row = head + count * kPerVector + thread; row < valid_rows; row += BlockSize) {
        target_logprobs_add(logprob_logit(row_logits[row]), local_max, local_sum);
    }
    const float maximum = target_logprobs_block_max<BlockSize>(local_max);

    local_sum *= expf(local_max - maximum);
    __shared__ float warp_sums[BlockSize / kWarpSize];
    const float sum = block_reduce_sum<BlockSize>(local_sum, warp_sums);
    if (threadIdx.x == 0) {
        const float target = logprob_logit(row_logits[target_ids[column]]);
        output[column]     = target - maximum - logf(sum);
    }
}

} // namespace ninfer::ops
