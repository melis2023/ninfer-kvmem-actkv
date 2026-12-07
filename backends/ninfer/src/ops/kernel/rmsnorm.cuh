#pragma once

// ninfer::ops - RMSNorm kernels over contiguous BF16 rows.

#include "ops/common/math.cuh"
#include "core/pdl.cuh"
#include "core/pdl_arch.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops {

enum class RmsEpilogue {
    Offset,
    Plain,
    Gated,        // SiLU gate
    GatedSigmoid, // sigmoid gate
};

// Whether the epilogue reads a gate row z.
__host__ __device__ constexpr bool rms_has_gate(RmsEpilogue epilogue) {
    return epilogue == RmsEpilogue::Gated || epilogue == RmsEpilogue::GatedSigmoid;
}

template <RmsEpilogue Epilogue>
__device__ __forceinline__ float rmsnorm_epilogue(float x, float inv, float weight, float z) {
    if constexpr (Epilogue == RmsEpilogue::Offset) { weight += 1.0f; }
    float value = x * inv * weight;
    if constexpr (Epilogue == RmsEpilogue::Gated) { value *= silu(z); }
    if constexpr (Epilogue == RmsEpilogue::GatedSigmoid) { value *= 1.0f / (1.0f + __expf(-z)); }
    return value;
}

// The q8 activation a normed output also lands in (gguf::Q8Sink): the output read as
// [k, out.numel() / k] columns, the bytes gguf::quantize_vector_activation would write from the
// stored BF16 output. Output pair `pair` of row `row` (d values a row) is element (row d + 2 pair)
// of the activation, below 2^31 (the launcher admits no larger q8 output). The 16 lanes of each
// half of the warp hold the 16 pairs of one 32-value block (every route that writes q8 lays its
// pairs out so); a lane collects its pairs of every trip and writes them in one
// gguf::quantize_q8_1_pairs call, the first `count` of them (the same count in every lane).
template <int N>
struct RmsQ8Pairs {
    float2 value[N];
    int at[N];
    int column[N];

    __device__ __forceinline__ void hold(int n, const gguf::Q8Sink& q8, __nv_bfloat162 stored,
                                         std::int64_t row, int d, int pair) {
        const int element = static_cast<int>(row) * d + 2 * pair;
        value[n]          = __bfloat1622float2(stored);
        at[n]             = element % q8.k;
        column[n]         = element / q8.k;
    }
    __device__ __forceinline__ void write(const gguf::Q8Sink& q8, int count) const {
        q8.pairs(value, at, column, count);
    }
};

// Fast geometry for D in {64, 128, 192, 256}. One warp owns one row, keeps the input in
// registers, and uses only warp shuffles for the reduction. Block is a scheduling choice rather
// than part of the row geometry. Quantize also writes the output's q8 form (gguf::Q8Sink; D a
// multiple of 64, so that every lane holds a pair of each trip).
template <RmsEpilogue Epilogue, int Block, bool Prefetch, int FixedD = 0, bool Quantize = false>
__launch_bounds__(Block) __global__
    void rmsnorm_warp_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out,
                                    std::int32_t input_d, std::int64_t rows, float eps,
                                    gguf::Q8Sink q8) {
    pdl::enter();
    pdl::arch_release_wait();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock   = Block / kWarpSize;
    constexpr int kMaxPairsPerLane = 4;
    const int lane                 = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp                 = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row         = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[kMaxPairsPerLane];
    __nv_bfloat162 weights[kMaxPairsPerLane];
    __nv_bfloat162 gates[kMaxPairsPerLane];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            values[k] = x[row_base + pair];
            if constexpr (Prefetch) {
                weights[k] = weight[pair];
                if constexpr (rms_has_gate(Epilogue)) { gates[k] = z[row_base + pair]; }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);

    [[maybe_unused]] RmsQ8Pairs<kMaxPairsPerLane> q8_pairs;
#pragma unroll
    for (int k = 0; k < kMaxPairsPerLane; ++k) {
        const int pair = lane + k * kWarpSize;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_has_gate(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_has_gate(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_has_gate(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            const __nv_bfloat162 value =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
            out[row_base + pair] = value;
            if constexpr (Quantize) { q8_pairs.hold(k, q8, value, row, d, pair); }
        }
    }
    // D is a multiple of 64, so every lane holds the same number of pairs.
    if constexpr (Quantize) { q8_pairs.write(q8, pairs / kWarpSize); }
}

// Implements: include/ninfer/ops/rmsnorm.h
// Match: aligned contiguous BF16, plain epilogue, D=128, sm_120a.
// Algorithm assumptions: exactly two BF16x2 values per lane; one warp owns one logical row.
template <RmsEpilogue Epilogue, int Block>
__launch_bounds__(Block) __global__
    void rmsnorm_d128_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                    const __nv_bfloat162* z, __nv_bfloat162* out, std::int64_t rows,
                                    float eps) {
    static_assert(Block % kWarpSize == 0);
    constexpr int kWarpsPerBlock = Block / kWarpSize;
    constexpr int kPairsPerRow   = 64;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t row       = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = lane;
    const int pair1             = lane + kWarpSize;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    float sum                   = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    sum                         = warp_reduce_sum(sum);
    float inv                   = lane == 0 ? rsqrtf(sum * (1.0f / 128.0f) + eps) : 0.0f;
    inv                         = __shfl_sync(kFullWarpMask, inv, 0);

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_has_gate(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// Fast geometry for wide rows. One CTA owns one row and keeps up to MaxPairsPerThread BF16x2
// values per lane. The launcher admits only widths evenly divisible by the CTA vector span.
// Quantize also writes the output's q8 form (gguf::Q8Sink): a trip's pairs are 32 consecutive ones
// a warp. With Slices > 1 (a fixed width of MaxPairsPerThread trips) CTA (row, s) of the grid
// reduces the whole row as the one CTA does, so the sum has the same bits, and normalizes and
// stores only trips [s, s + 1) * MaxPairsPerThread / Slices: the trips' q8 writes, a latency chain
// of shuffles each, are then spread over Slices multiprocessors.
template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread, bool Prefetch, int FixedD = 0,
          bool Quantize = false, int Slices = 1>
__launch_bounds__(Block) __global__
    void rmsnorm_cta_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                   const __nv_bfloat162* z, __nv_bfloat162* out,
                                   std::int32_t input_d, std::int64_t rows, float eps,
                                   gguf::Q8Sink q8) {
    pdl::enter();
    const int d = FixedD ? FixedD : input_d;
    static_assert(Block % kWarpSize == 0);
    static_assert(Slices == 1 || (FixedD / 2 == MaxPairsPerThread * Block &&
                                  MaxPairsPerThread % Slices == 0));
    constexpr int kSliceTrips = MaxPairsPerThread / Slices;
    const int slice           = Slices > 1 ? static_cast<int>(blockIdx.y) : 0;
    // Whether trip k is this CTA's to normalize and store.
    const auto owns = [slice](int k) { return Slices == 1 || k / kSliceTrips == slice; };
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const int pairs_per_thread  = pairs / Block;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    // Neither the weight nor the gate depends on the sum of squares, so under Prefetch both
    // are issued in the same pass as x and the two trips to memory overlap instead of running
    // back to back across the reduction. They cost registers, so the launcher turns this off
    // once the grid is wide enough that occupancy is worth more than the overlap.
    __nv_bfloat162 weights[MaxPairsPerThread];
    __nv_bfloat162 gates[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            values[k]      = x[row_base + pair];
            if constexpr (Prefetch) {
                if (owns(k)) {
                    weights[k] = weight[pair];
                    if constexpr (rms_has_gate(Epilogue)) { gates[k] = z[row_base + pair]; }
                }
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    [[maybe_unused]] RmsQ8Pairs<kSliceTrips> q8_pairs;
#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread && owns(k)) {
            const int pair  = static_cast<int>(threadIdx.x) + k * Block;
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            __nv_bfloat162 z_pair{};
            if constexpr (Prefetch) {
                w_pair = weights[k];
                if constexpr (rms_has_gate(Epilogue)) { z_pair = gates[k]; }
            } else {
                w_pair = weight[pair];
                if constexpr (rms_has_gate(Epilogue)) { z_pair = z[row_base + pair]; }
            }
            const float2 wf = __bfloat1622float2(w_pair);
            float2 zf{0.0f, 0.0f};
            if constexpr (rms_has_gate(Epilogue)) { zf = __bfloat1622float2(z_pair); }
            const __nv_bfloat162 value =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
            out[row_base + pair] = value;
            if constexpr (Quantize) { q8_pairs.hold(k % kSliceTrips, q8, value, row, d, pair); }
        }
    }
    if constexpr (Quantize) { q8_pairs.write(q8, Slices > 1 ? kSliceTrips : pairs_per_thread); }
}

// Implements: include/ninfer/ops/rmsnorm.h
// Match: aligned contiguous BF16, plain epilogue, D=2048, sm_120a.
// Algorithm assumptions: exactly two BF16x2 values per thread; one 512-thread CTA owns one row.
template <RmsEpilogue Epilogue>
__launch_bounds__(512) __global__
    void rmsnorm_d2048_bf16x2_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                     const __nv_bfloat162* z, __nv_bfloat162* out,
                                     std::int64_t rows, float eps) {
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    const float2 w0 = __bfloat1622float2(weight[pair0]);
    const float2 w1 = __bfloat1622float2(weight[pair1]);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (rms_has_gate(Epilogue)) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// Functional fallback outside the aligned fast domains. It intentionally favors a simple complete
// implementation over another family of shape-specific paths.
template <RmsEpilogue Epilogue, typename Weight = __nv_bfloat16, typename Value = __nv_bfloat16>
__launch_bounds__(256) __global__
    void rmsnorm_generic_kernel(const Value* x, const Weight* weight, const __nv_bfloat16* z,
                                Value* out, std::int32_t d, std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t base = row * static_cast<std::int64_t>(d);
    float sum               = 0.0f;
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const float xv = static_cast<float>(x[base + i]);
        sum += xv * xv;
    }

    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }

    const float inv = rsqrtf(scratch[0] / static_cast<float>(d) + eps);
    for (std::int64_t i = threadIdx.x; i < static_cast<std::int64_t>(d); i += blockDim.x) {
        const std::int64_t index = base + i;
        const float xv           = static_cast<float>(x[index]);
        const float wv           = static_cast<float>(weight[i]);
        float zv                 = 0.0f;
        if constexpr (rms_has_gate(Epilogue)) { zv = __bfloat162float(z[index]); }
        const float result = rmsnorm_epilogue<Epilogue>(xv, inv, wv, zv);
        if constexpr (std::is_same_v<Value, float>) {
            out[index] = result;
        } else {
            out[index] = __float2bfloat16_rn(result);
        }
    }
}

} // namespace ninfer::ops
