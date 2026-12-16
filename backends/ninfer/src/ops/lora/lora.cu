// The draft pass's LoRA product: z = A x, then y += scale * B z. Both products
// are warp reductions over the narrow dimension, one warp a row of the output
// for one token.

#include "ninfer/ops/lora.h"

#include "core/device_launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kWarps = 4;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    return value;
}

// z [rank, tokens] = A [rank, in] * x [in, tokens]. One CTA a token, a warp a row.
__global__ void lora_down_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ a,
                                 float* __restrict__ z, int in, int rank, int tokens) {
    const int token = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    for (int row = warp; row < rank; row += kWarps) {
        float sum = 0.0f;
        for (int i = lane; i < in; i += 32) {
            sum += __bfloat162float(a[static_cast<std::int64_t>(row) * in + i]) *
                   __bfloat162float(x[static_cast<std::int64_t>(i) * tokens + token]);
        }
        sum = warp_sum(sum);
        if (lane == 0) { z[static_cast<std::int64_t>(row) * tokens + token] = sum; }
    }
}

// y [out, tokens] += scale * B [out, rank] * z [rank, tokens]. A warp an output row
// of one token; a token's rows run as a block's warps over the grid's y dimension.
template <bool Bf16>
__global__ void lora_up_kernel(const float* __restrict__ z, const __nv_bfloat16* __restrict__ b,
                               void* __restrict__ y, float scale, int rank, int out,
                               int tokens) {
    const int token = static_cast<int>(blockIdx.x);
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    for (int row = static_cast<int>(blockIdx.y) * kWarps + warp; row < out;
         row += static_cast<int>(gridDim.y) * kWarps) {
        float sum = 0.0f;
        for (int r = lane; r < rank; r += 32) {
            sum += __bfloat162float(b[static_cast<std::int64_t>(row) * rank + r]) *
                   z[static_cast<std::int64_t>(r) * tokens + token];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const std::int64_t at = static_cast<std::int64_t>(row) * tokens + token;
            if constexpr (Bf16) {
                auto* out    = static_cast<__nv_bfloat16*>(y);
                out[at]      = __float2bfloat16_rn(__bfloat162float(out[at]) + scale * sum);
            } else {
                static_cast<float*>(y)[at] += scale * sum;
            }
        }
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("lora_apply: ") + message); }
}

// One thread an element of the hidden width, for one row: the weighted sum of the
// row's top-k embedding rows.
__global__ void blend_embedding_kernel(const __nv_bfloat16* __restrict__ table, int hidden,
                                       const int* __restrict__ ids,
                                       const float* __restrict__ weights,
                                       __nv_bfloat16* __restrict__ out, int rows, int topk) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (d >= hidden) { return; }
    const int row = static_cast<int>(blockIdx.y);
    float sum     = 0.0f;
    for (int i = 0; i < topk; ++i) {
        const int id = ids[static_cast<std::int64_t>(row) * topk + i];
        if (id < 0) { continue; }
        sum += __bfloat162float(table[static_cast<std::int64_t>(id) * hidden + d]) *
               weights[static_cast<std::int64_t>(row) * topk + i];
    }
    out[static_cast<std::int64_t>(d) * rows + row] = __float2bfloat16_rn(sum);
}

} // namespace

void lora_apply(const Tensor& x, const Tensor& a, const Tensor& b, Tensor& y, Tensor& z,
                float scale, cudaStream_t stream) {
    require(x.dtype == DType::BF16 && a.dtype == DType::BF16 && b.dtype == DType::BF16 &&
                (y.dtype == DType::FP32 || y.dtype == DType::BF16) && z.dtype == DType::FP32,
            "x, a and b must be BF16, y FP32 or BF16, and z FP32");
    const int in     = static_cast<int>(x.ne[0]);
    const int tokens = static_cast<int>(x.ne[1]);
    const int rank   = static_cast<int>(a.ne[0]);
    const int out    = static_cast<int>(b.ne[0]);
    require(a.ne[1] == in && b.ne[1] == rank, "a is [rank, in] and b [out, rank]");
    require(y.ne[0] == out && y.ne[1] == tokens && z.ne[0] == rank && z.ne[1] == tokens,
            "y is [out, tokens] and z [rank, tokens]");
    require(in > 0 && rank > 0 && out > 0 && tokens > 0, "sizes must be positive");

    lora_down_kernel<<<static_cast<unsigned>(tokens), kWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(a.data),
        static_cast<float*>(z.data), in, rank, tokens);
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((out + kWarps - 1) / kWarps));
    if (y.dtype == DType::BF16) {
        lora_up_kernel<true><<<grid, kWarps * 32, 0, stream>>>(
            static_cast<const float*>(z.data), static_cast<const __nv_bfloat16*>(b.data), y.data,
            scale, rank, out, tokens);
    } else {
        lora_up_kernel<false><<<grid, kWarps * 32, 0, stream>>>(
            static_cast<const float*>(z.data), static_cast<const __nv_bfloat16*>(b.data), y.data,
            scale, rank, out, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void blend_embedding(const Tensor& table, const Tensor& ids, const Tensor& weights, Tensor& out,
                     int width, int topk, cudaStream_t stream) {
    require(table.dtype == DType::BF16 && ids.dtype == DType::I32 && weights.dtype == DType::FP32 &&
                out.dtype == DType::BF16,
            "table and out must be BF16, ids I32 and weights FP32");
    const int vocab  = static_cast<int>(table.ne[0]);
    const int hidden = static_cast<int>(table.ne[1]);
    require(vocab > 0 && hidden > 0 && width > 0 && topk > 0, "sizes must be positive");
    require(ids.numel() >= static_cast<std::int64_t>(width) * topk &&
                weights.numel() >= static_cast<std::int64_t>(width) * topk,
            "ids and weights must hold width * topk entries");
    require(out.ne[0] == hidden && out.ne[1] == width, "out must be [hidden, width]");
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned>((hidden + kThreads - 1) / kThreads),
                    static_cast<unsigned>(width));
    blend_embedding_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(table.data), hidden,
        static_cast<const int*>(ids.data), static_cast<const float*>(weights.data),
        static_cast<__nv_bfloat16*>(out.data), width, topk);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
