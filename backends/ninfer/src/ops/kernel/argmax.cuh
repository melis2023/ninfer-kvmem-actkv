#pragma once

// Implements: include/ninfer/ops/argmax.h
// Match: contiguous BF16 or FP32 [physical_rows,C], valid_rows <= physical_rows, with
// tuned routes qualified for the 248077-row and 131072-row vocabularies.
// Algorithm assumptions: one CTA reduces each blockDim.x-row tile and an atomic
// winner selects the exact value/lower-id maximum per column.

#include <cuda_bf16.h>
#include "core/pdl.cuh"
#include "core/pdl_arch.cuh"
#include "ops/common/warp.cuh"
#include <cstdint>
#include <climits>
#include <math_constants.h>

namespace ninfer::ops {

// Small-column execution uses 512 threads to reduce atomic contenders. Aggregate
// execution dispatches registered vocab profiles to a smaller block so the much
// larger 2-D grid exposes enough resident CTAs without oversized reductions.
inline constexpr int kArgmaxBlock          = 512;
inline constexpr int kArgmaxItemsPerThread = 1;

__device__ __forceinline__ float argmax_logit(const __nv_bfloat16* logits, std::int64_t index) {
    return __bfloat162float(logits[index]);
}

__device__ __forceinline__ float argmax_logit(const float* logits, std::int64_t index) {
    return logits[index];
}

__device__ __forceinline__ bool argmax_better(float value, std::int32_t index, float best_value,
                                              std::int32_t best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ void argmax_warp_reduce(float& value, std::int32_t& index) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value        = __shfl_down_sync(kMask, value, offset);
        const std::int32_t other_index = __shfl_down_sync(kMask, index, offset);
        if (argmax_better(other_value, other_index, value, index)) {
            value = other_value;
            index = other_index;
        }
    }
}

__device__ __forceinline__ void argmax_block_reduce(float& value, std::int32_t& index) {
    __shared__ float warp_values[16];
    __shared__ std::int32_t warp_indices[16];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    argmax_warp_reduce(value, index);
    if (lane == 0) {
        warp_values[warp]  = value;
        warp_indices[warp] = index;
    }
    __syncthreads();

    value = (lane < (blockDim.x >> 5)) ? warp_values[lane] : -CUDART_INF_F;
    index = (lane < (blockDim.x >> 5)) ? warp_indices[lane] : INT32_MAX;
    if (warp == 0) { argmax_warp_reduce(value, index); }
}

template <typename Logit>
__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const Logit* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    float best_value        = argmax_logit(logits, base);
    std::int32_t best_index = 0;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows; v += blockDim.x) {
        const float value = argmax_logit(logits, base + v);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { out[t] = indices[0]; }
}

template <typename Logit>
__launch_bounds__(kArgmaxBlock) __global__
    void argmax_tiled_atomic_kernel(const Logit* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows) {
    pdl::enter();
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t tile_start =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x * kArgmaxItemsPerThread;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
#pragma unroll
    for (int item = 0; item < kArgmaxItemsPerThread; ++item) {
        const std::int32_t v = tile_start + threadIdx.x + item * blockDim.x;
        if (v < valid_rows) {
            const float value = argmax_logit(logits, base + v);
            if (argmax_better(value, v, best_value, best_index)) {
                best_value = value;
                best_index = v;
            }
        }
    }

    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x != 0 || best_index == INT32_MAX) { return; }

    int current = out[t];
    while (true) {
        const float current_value = argmax_logit(logits, base + current);
        if (!argmax_better(best_value, best_index, current_value, current)) { break; }
        const int observed = atomicCAS(reinterpret_cast<int*>(out + t), current, best_index);
        if (observed == current) { break; }
        current = observed;
    }
}

__global__ void argmax_second_init(const std::int32_t* first, std::int32_t* second,
                                  std::int32_t tokens) {
    const auto t = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t < tokens) { second[t] = first[t] == 0 ? 1 : 0; }
}

__launch_bounds__(kArgmaxBlock) __global__
void argmax_second_kernel(const __nv_bfloat16* logits, const std::int32_t* first,
                          std::int32_t* second, std::int32_t valid_rows,
                          std::int32_t physical_rows) {
    const auto t = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const auto v = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    float value = -CUDART_INF_F;
    std::int32_t index = INT32_MAX;
    if (v < valid_rows && v != first[t]) {
        value = __bfloat162float(logits[base + v]);
        index = v;
    }
    argmax_block_reduce(value, index);
    if (threadIdx.x != 0 || index == INT32_MAX) { return; }
    int current = second[t];
    for (;;) {
        if (!argmax_better(value, index, __bfloat162float(logits[base + current]), current)) {
            break;
        }
        const int observed = atomicCAS(reinterpret_cast<int*>(second + t), current, index);
        if (observed == current) { break; }
        current = observed;
    }
}

// Compare BF16 values by ordered bits, with the smaller token ID winning a tie.
__device__ __forceinline__ unsigned long long shard_argmax_key(unsigned bits, unsigned id) {
    const unsigned magnitude = bits & 0x7fffU;
    if (magnitude > 0x7f80U) {
        // argmax initializes the winner to global row zero. A NaN there retains it.
        return id == 0 ? ~0ULL : 0ULL;
    }
    if (magnitude == 0) { bits = 0; }
    const unsigned ordered = (bits & 0x8000U) ? (bits ^ 0xffffU) : (bits ^ 0x8000U);
    return (static_cast<unsigned long long>(ordered + 1U) << 32) | ~id;
}

__global__ void argmax_shard_kernel(const unsigned short* logits, int pitch, int valid_rows,
                                    unsigned first_row, unsigned long long* keys) {
    constexpr int items     = 4;
    const auto tile         = static_cast<std::int64_t>(blockIdx.x) * blockDim.x * items;
    unsigned long long best = 0;
    for (int i = 0; i < items; ++i) {
        const auto row = tile + i * blockDim.x + threadIdx.x;
        if (row < valid_rows) {
            const unsigned bits = logits[static_cast<std::int64_t>(blockIdx.y) * pitch + row];
            best = max(best, shard_argmax_key(bits, first_row + static_cast<unsigned>(row)));
        }
    }
    for (int d = 16; d != 0; d >>= 1) { best = max(best, __shfl_down_sync(0xffffffffU, best, d)); }
    __shared__ unsigned long long warps[4];
    if ((threadIdx.x & 31) == 0) { warps[threadIdx.x >> 5] = best; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = max(max(warps[0], warps[1]), max(warps[2], warps[3]));
        if (best) { atomicMax(keys + blockIdx.y, best); }
    }
}

__global__ void argmax_merge_shards_kernel(const unsigned long long* keys, int columns, int shards,
                                           int* tokens) {
    const auto column = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= columns) { return; }
    unsigned long long best = 0;
    for (int rank = 0; rank < shards; ++rank) {
        best = max(best, keys[static_cast<std::int64_t>(rank) * columns + column]);
    }
    tokens[column] = best ? static_cast<int>(~static_cast<unsigned>(best)) : 0;
}

// argmax_logprobs in two launches: a CTA a tile of kLogprobTileVectors 16-byte vectors leaves the
// tile's maximum, its lowest row and the sum of exp(l - maximum); a CTA a column joins the tiles.
inline constexpr int kLogprobTileVectors = 128;
inline constexpr int kLogprobJoinBlock   = 128;

struct ArgmaxPartial {
    float maximum;
    float sum;
    std::int32_t row;
    std::int32_t unused;
};

template <typename Logit>
__launch_bounds__(kLogprobTileVectors) __global__
    void argmax_logprobs_tile_kernel(const Logit* logits, ArgmaxPartial* partials,
                                     std::int32_t valid_rows, std::int32_t physical_rows) {
    constexpr int kPerThread = 16 / static_cast<int>(sizeof(Logit));
    constexpr int kWarps     = kLogprobTileVectors / 32;
    pdl::arch_enter_glue();
    const auto column = static_cast<std::int32_t>(blockIdx.y);
    const Logit* rows =
        pdl::arch_coherent(logits) + static_cast<std::int64_t>(column) * physical_rows;
    const std::int32_t first =
        static_cast<std::int32_t>(blockIdx.x * kLogprobTileVectors + threadIdx.x) * kPerThread;
    float values[kPerThread];
    float maximum    = -CUDART_INF_F;
    std::int32_t row = INT32_MAX;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        values[i] = first + i < valid_rows ? argmax_logit(rows, first + i) : -CUDART_INF_F;
        if (values[i] > maximum) {
            maximum = values[i];
            row     = first + i;
        }
    }
    __shared__ float warp_values[kWarps];
    __shared__ std::int32_t warp_rows[kWarps];
    __shared__ float warp_parts[kWarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    argmax_warp_reduce(maximum, row);
    if (lane == 0) {
        warp_values[warp] = maximum;
        warp_rows[warp]   = row;
    }
    __syncthreads();
    maximum = warp_values[0];
    row     = warp_rows[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        if (argmax_better(warp_values[w], warp_rows[w], maximum, row)) {
            maximum = warp_values[w];
            row     = warp_rows[w];
        }
    }
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        sum += values[i] == -CUDART_INF_F ? 0.0F : expf(values[i] - maximum);
    }
    sum = block_reduce_sum<kLogprobTileVectors>(sum, warp_parts);
    if (threadIdx.x == 0) {
        partials[static_cast<std::int64_t>(column) * gridDim.x + blockIdx.x] = {maximum, sum, row,
                                                                                0};
    }
}

__launch_bounds__(kLogprobJoinBlock) __global__
    void argmax_logprobs_join_kernel(const ArgmaxPartial* partials, std::int32_t tiles,
                                     const std::int32_t* ids, std::int32_t* out, float* logprobs) {
    constexpr int kWarps = kLogprobJoinBlock / 32;
    pdl::arch_enter_glue();
    const auto column = static_cast<std::int32_t>(blockIdx.x);
    const ArgmaxPartial* parts =
        pdl::arch_coherent(partials) + static_cast<std::int64_t>(column) * tiles;
    float maximum = -CUDART_INF_F, sum = 0.0F;
    std::int32_t row = INT32_MAX;
    const auto join  = [&](float other, float part, std::int32_t at) {
        const float top = fmaxf(maximum, other);
        if (top != -CUDART_INF_F) {
            sum = (maximum == -CUDART_INF_F ? sum : sum * expf(maximum - top)) +
                  (other == -CUDART_INF_F ? part : part * expf(other - top));
        } else {
            sum += part;
        }
        if (argmax_better(other, at, maximum, row)) { row = at; }
        maximum = top;
    };
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < tiles;
         i += kLogprobJoinBlock) {
        const ArgmaxPartial part = parts[i];
        join(part.maximum, part.sum, part.row);
    }
    __shared__ float warp_maxima[kWarps], warp_parts[kWarps];
    __shared__ std::int32_t warp_rows[kWarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other     = __shfl_down_sync(0xffffffffU, maximum, offset);
        const float part      = __shfl_down_sync(0xffffffffU, sum, offset);
        const std::int32_t at = __shfl_down_sync(0xffffffffU, row, offset);
        if (lane < offset) { join(other, part, at); }
    }
    if (lane == 0) {
        warp_maxima[warp] = maximum;
        warp_parts[warp]  = sum;
        warp_rows[warp]   = row;
    }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
#pragma unroll
    for (int w = 1; w < kWarps; ++w) { join(warp_maxima[w], warp_parts[w], warp_rows[w]); }
    // No finite or infinite maximum (every row NaN or excluded) leaves the first row and a NaN.
    if (row == INT32_MAX) {
        row = 0;
        sum = CUDART_NAN_F;
    }
    out[column]      = ids != nullptr ? ids[row] : row;
    logprobs[column] = -logf(sum);
}

} // namespace ninfer::ops
