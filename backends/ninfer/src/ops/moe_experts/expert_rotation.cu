#include "ops/moe_experts/expert_rotation.h"

#include "core/device_launch.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarps   = 4;
constexpr int kPerLane = 4;
constexpr int kPart    = 32 * kPerLane; // a warp's values

// Four warps take 512 values, a lane four consecutive ones: one block of 512 or four of 128. The
// first stages stay in the lane, the next exchange with the lane as many lanes away as the distance
// holds lanes' values. A block of 512 then crosses its warps through shared memory, where warp p
// takes the values 32 p .. 32 p + 31 of each of the four parts, a lane one value a part.
template <int Block, bool Quantize>
__launch_bounds__(kWarps * 32) __global__
    void rotate_kernel(const __nv_bfloat16* __restrict__ in, const float* __restrict__ signs,
                       int blocks_per_column, std::int64_t blocks, __nv_bfloat16* out,
                       RotatedQ8 q8) {
    constexpr int kParts    = Block / kPart; // warps a block
    constexpr float kFactor = kRotationFactor<Block>;
    static_assert(kParts == 1 || kParts == kWarps);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, part = warp % kParts;
    const std::int64_t block = std::int64_t(blockIdx.x) * (kWarps / kParts) + warp / kParts;
    if (block >= blocks) { return; }
    const std::int64_t base = block * Block;
    const int own           = part * kPart + lane * kPerLane;
    const float* s          = signs + (block % blocks_per_column) * Block + own;
    float v[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { v[i] = __bfloat162float(in[base + own + i]) * s[i]; }
#pragma unroll
    for (int half = 1; half < kPerLane; half *= 2) {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            if ((i & half) != 0) { continue; }
            const float a = v[i], b = v[i + half];
            v[i]        = a + b;
            v[i + half] = a - b;
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const float other = __shfl_xor_sync(0xffffffffU, v[i], step);
            v[i]              = (lane & step) != 0 ? other - v[i] : v[i] + other;
        }
    }
    // Where value i of the lane is within the block.
    int at[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { at[i] = own + i; }
    if constexpr (kParts > 1) {
        __shared__ __align__(16) float crossing[Block];
        *reinterpret_cast<float4*>(crossing + own) = make_float4(v[0], v[1], v[2], v[3]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            at[i] = i * kPart + part * 32 + lane;
            v[i]  = crossing[at[i]];
        }
#pragma unroll
        for (int half = 1; half < kPerLane; half *= 2) {
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                if ((i & half) != 0) { continue; }
                const float a = v[i], b = v[i + half];
                v[i]        = a + b;
                v[i + half] = a - b;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const __nv_bfloat16 stored = __float2bfloat16(v[i] * kFactor);
        out[base + at[i]]          = stored;
        v[i]                       = __bfloat162float(stored);
    }
    if constexpr (Quantize) {
        // A 32-value group is a warp's lanes, one value each of part i, or eight lanes' four
        // consecutive values. Its sum is the warp butterfly's of quantize_vector_kernel (offsets
        // 16, 8, 4, 2, 1 over the values).
        constexpr int kGroups = kParts > 1 ? kPerLane : 1;
        constexpr int kEach   = kPerLane / kGroups; // values of a group a lane
        constexpr int kLanes  = 32 / kEach;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            float t[kEach];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < kEach; ++i) {
                t[i] = v[g + i];
                amax = fmaxf(amax, fabsf(t[i]));
            }
#pragma unroll
            for (int step = kLanes / 2; step > 0; step /= 2) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, step));
#pragma unroll
                for (int i = 0; i < kEach; ++i) {
                    t[i] += __shfl_xor_sync(0xffffffffU, t[i], step);
                }
            }
#pragma unroll
            for (int half = kEach / 2; half > 0; half /= 2) {
#pragma unroll
                for (int i = 0; i < half; ++i) { t[i] += t[i + half]; }
            }
            const float d = amax / 127.0f;
            int total     = 0;
#pragma unroll
            for (int i = 0; i < kEach; ++i) {
                const auto code =
                    amax == 0.0f ? std::int8_t(0) : static_cast<std::int8_t>(roundf(v[g + i] / d));
                q8.qs[base + at[g + i]] = code;
                total += code;
            }
#pragma unroll
            for (int step = kLanes / 2; step > 0; step /= 2) {
                total += __shfl_xor_sync(0xffffffffU, total, step);
            }
            if (lane % kLanes == 0) {
                const std::int64_t group = (base + at[g]) / 32;
                q8.ds[group]             = make_half2(d, t[0]);
                q8.qsum[group]           = total;
            }
        }
    }
}

template <int Block, bool Quantize>
void launch_block(const __nv_bfloat16* in, const float* signs, int k, std::int64_t columns,
                  __nv_bfloat16* out, const RotatedQ8& q8, cudaStream_t stream) {
    if (in == nullptr || signs == nullptr || out == nullptr || k <= 0 || k % Block != 0 ||
        columns <= 0 ||
        (Quantize && (q8.qs == nullptr || q8.ds == nullptr || q8.qsum == nullptr))) {
        throw std::invalid_argument("expert rotation: K must be whole blocks");
    }
    const std::int64_t blocks = columns * (k / Block);
    constexpr int kBlocks     = kWarps * kPart / Block; // a CTA's
    const auto grid           = static_cast<unsigned>((blocks + kBlocks - 1) / kBlocks);
    rotate_kernel<Block, Quantize>
        <<<grid, kWarps * 32, 0, stream>>>(in, signs, k / Block, blocks, out, q8);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Quantize>
void launch(const __nv_bfloat16* in, const float* signs, int block, int k, std::int64_t columns,
            __nv_bfloat16* out, const RotatedQ8& q8, cudaStream_t stream) {
    switch (block) {
    case 128:
        return launch_block<128, Quantize>(in, signs, k, columns, out, q8, stream);
    case 512:
        return launch_block<512, Quantize>(in, signs, k, columns, out, q8, stream);
    default:
        throw std::invalid_argument("expert rotation: blocks hold 128 or 512 values");
    }
}

} // namespace

void rotate_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                    std::int64_t columns, __nv_bfloat16* out, cudaStream_t stream) {
    launch<false>(in, signs, block, k, columns, out, {}, stream);
}

void rotate_quantize_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                             std::int64_t columns, __nv_bfloat16* out, const RotatedQ8& q8,
                             cudaStream_t stream) {
    launch<true>(in, signs, block, k, columns, out, q8, stream);
}

} // namespace ninfer::ops::detail
