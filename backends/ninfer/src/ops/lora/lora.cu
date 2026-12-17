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
    const int row   = static_cast<int>(blockIdx.y) * kWarps + warp;
    if (row >= rank) { return; }
    float sum = 0.0f;
    for (int i = lane; i < in; i += 32) {
        sum += __bfloat162float(a[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(in) * row]) *
               __bfloat162float(x[static_cast<std::int64_t>(i) + static_cast<std::int64_t>(in) * token]);
    }
    sum = warp_sum(sum);
    if (lane == 0) { z[static_cast<std::int64_t>(row) + static_cast<std::int64_t>(rank) * token] = sum; }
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
            sum += __bfloat162float(b[static_cast<std::int64_t>(r) + static_cast<std::int64_t>(rank) * row]) *
                   z[static_cast<std::int64_t>(r) + static_cast<std::int64_t>(rank) * token];
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const std::int64_t at = static_cast<std::int64_t>(row) + static_cast<std::int64_t>(out) * token;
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
    const int rank   = static_cast<int>(a.ne[1]);
    const int out    = static_cast<int>(b.ne[1]);
    require(a.ne[0] == in && b.ne[0] == rank, "a is [in, rank] and b [rank, out]");
    require(y.ne[0] == out && y.ne[1] == tokens && z.ne[0] == rank && z.ne[1] == tokens,
            "y is [out, tokens] and z [rank, tokens]");
    require(in > 0 && rank > 0 && out > 0 && tokens > 0, "sizes must be positive");

    const dim3 down_grid(static_cast<unsigned>(tokens),
                         static_cast<unsigned>((rank + kWarps - 1) / kWarps));
    lora_down_kernel<<<down_grid, kWarps * 32, 0, stream>>>(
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

namespace {

// One thread an element of the hidden width for one draft row: the BF16 product of each
// gathered slot with its BF16 weight, summed in FP32, matching the reference's
// `(embed(ids) * weights.to(bf16)).sum(-2)`.
__global__ void blend_weighted_embeddings_kernel(const __nv_bfloat16* __restrict__ gathered,
                                                 const float* __restrict__ weights, int hidden,
                                                 __nv_bfloat16* __restrict__ out, int width,
                                                 int topk) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (d >= hidden) { return; }
    const int row = static_cast<int>(blockIdx.y);
    float sum     = 0.0f;
    for (int k = 0; k < topk; ++k) {
        const float value =
            __bfloat162float(gathered[(static_cast<std::int64_t>(k) * width + row) * hidden + d]);
        const float weight =
            __bfloat162float(__float2bfloat16_rn(weights[static_cast<std::int64_t>(k) * width + row]));
        sum += __bfloat162float(__float2bfloat16_rn(value * weight));
    }
    out[static_cast<std::int64_t>(d) * width + row] = __float2bfloat16_rn(sum);
}

} // namespace

namespace {

struct BestPair {
    float value;
    int id;
};

__device__ __forceinline__ bool better_pair(float value, int id, float other_value, int other_id) {
    return value > other_value || (value == other_value && id < other_id);
}

template <typename T>
__device__ __forceinline__ float load_logit(const T* logits, std::int64_t index);

template <>
__device__ __forceinline__ float load_logit<__nv_bfloat16>(const __nv_bfloat16* logits,
                                                           std::int64_t index) {
    return __bfloat162float(logits[index]);
}

template <>
__device__ __forceinline__ float load_logit<float>(const float* logits, std::int64_t index) {
    return logits[index];
}

template <typename T>
__global__ void solospec_proposals_kernel(const T* __restrict__ logits, int* __restrict__ drafts,
                                          int vocab, int width, int mask_id) {
    const int column = static_cast<int>(blockIdx.x) + 1;
    if (column >= width) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    float best    = -INFINITY;
    int best_id   = 0x7fffffff;
    const T* row  = logits + static_cast<std::int64_t>(column) * vocab;
    for (int v = tid; v < vocab; v += static_cast<int>(blockDim.x)) {
        const float value = v == mask_id ? -1.0e4f : load_logit(row, v);
        if (better_pair(value, v, best, best_id)) {
            best    = value;
            best_id = v;
        }
    }
    __shared__ float shared_value[256];
    __shared__ int shared_id[256];
    shared_value[tid] = best;
    shared_id[tid]    = best_id;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && better_pair(shared_value[tid + stride], shared_id[tid + stride],
                                        shared_value[tid], shared_id[tid])) {
            shared_value[tid] = shared_value[tid + stride];
            shared_id[tid]    = shared_id[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) { drafts[column - 1] = shared_id[0]; }
}

__global__ void solospec_draft_ids_kernel(const int* __restrict__ root, int* __restrict__ ids,
                                          int width, int mask_id) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < width) { ids[i] = i == 0 ? root[0] : mask_id; }
}

__global__ void solospec_draft_positions_kernel(const int* __restrict__ base,
                                                int* __restrict__ positions,
                                                int* __restrict__ attention_positions, int width) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < width) {
        const int b        = base[0];
        positions[i]       = b + i;
        attention_positions[i] = b + width - 1;
    }
}

__global__ void solospec_carry_init_kernel(const int* __restrict__ pending, int* __restrict__ ids,
                                           float* __restrict__ weights, int width, int topk,
                                           int mask_id) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total = width * topk;
    if (tid < total) {
        ids[tid]     = mask_id;
        weights[tid] = tid < width ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (tid == 0) { ids[0] = pending[0]; }
}

template <typename T>
__global__ void solospec_carry_update_kernel(const T* __restrict__ logits,
                                             const int* __restrict__ licensed_count,
                                             const int* __restrict__ next_pending,
                                             int* __restrict__ ids, float* __restrict__ weights,
                                             int vocab, int width, int topk, int mask_id) {
    const int block = static_cast<int>(blockIdx.x);
    const int count = licensed_count[0];
    const int carry_length = width - count - 1;
    if (block >= carry_length) { return; }
    const int source_row = count + block;
    const int destination = 1 + block;
    const int tid = static_cast<int>(threadIdx.x);
    const T* row  = logits + static_cast<std::int64_t>(source_row) * vocab;
    __shared__ float shared_value[256];
    __shared__ int shared_id[256];
    __shared__ float top_value[8];
    __shared__ int top_id[8];
    __shared__ float previous_value;
    __shared__ int previous_id;
    if (tid == 0) { previous_value = INFINITY; }
    __syncthreads();
    for (int k = 0; k < topk; ++k) {
        float best  = -INFINITY;
        int best_id = 0x7fffffff;
        for (int v = tid; v < vocab; v += static_cast<int>(blockDim.x)) {
            if (v == mask_id) { continue; }
            const float value = load_logit(row, v);
            if (k > 0 && !(value < previous_value ||
                           (value == previous_value && v > previous_id))) {
                continue;
            }
            if (better_pair(value, v, best, best_id)) {
                best    = value;
                best_id = v;
            }
        }
        shared_value[tid] = best;
        shared_id[tid]    = best_id;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && better_pair(shared_value[tid + stride], shared_id[tid + stride],
                                            shared_value[tid], shared_id[tid])) {
                shared_value[tid] = shared_value[tid + stride];
                shared_id[tid]    = shared_id[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            top_value[k]    = shared_value[0];
            top_id[k]       = shared_id[0];
            previous_value  = top_value[k];
            previous_id     = top_id[k];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float largest = -INFINITY;
        for (int k = 0; k < topk; ++k) { largest = fmaxf(largest, top_value[k]); }
        float total = 0.0f;
        float terms[8];
        for (int k = 0; k < topk; ++k) {
            terms[k] = top_value[k] == -INFINITY ? 0.0f : expf(top_value[k] - largest);
            total += terms[k];
        }
        for (int k = 0; k < topk; ++k) {
            ids[static_cast<std::int64_t>(k) * width + destination]     = top_id[k];
            weights[static_cast<std::int64_t>(k) * width + destination] =
                total > 0.0f ? terms[k] / total : 0.0f;
        }
    }
}

} // namespace

void solospec_draft_ids(const Tensor& root, std::int32_t mask_id, std::int32_t width, Tensor& ids,
                        cudaStream_t stream) {
    require(root.dtype == DType::I32 && root.data != nullptr && root.numel() >= 1 &&
                root.is_contiguous(),
            "draft root must be a contiguous I32 scalar");
    require(ids.dtype == DType::I32 && ids.is_contiguous() && ids.numel() >= width && width > 0,
            "draft ids must be I32 [width]");
    constexpr int kThreads = 64;
    solospec_draft_ids_kernel<<<(width + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const int*>(root.data), static_cast<int*>(ids.data), width, mask_id);
    CUDA_CHECK(cudaGetLastError());
}

void solospec_draft_positions(const Tensor& base_frontier, std::int32_t width, Tensor& positions,
                              Tensor& attention_positions, cudaStream_t stream) {
    require(base_frontier.dtype == DType::I32 && base_frontier.data != nullptr &&
                base_frontier.numel() >= 1 && base_frontier.is_contiguous(),
            "draft base frontier must be a contiguous I32 scalar");
    require(positions.dtype == DType::I32 && positions.is_contiguous() &&
                positions.numel() >= width && width > 0,
            "draft positions must be I32 [width]");
    require(attention_positions.dtype == DType::I32 && attention_positions.is_contiguous() &&
                attention_positions.numel() >= width,
            "draft attention positions must be I32 [width]");
    constexpr int kThreads = 64;
    solospec_draft_positions_kernel<<<(width + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const int*>(base_frontier.data), static_cast<int*>(positions.data),
        static_cast<int*>(attention_positions.data), width);
    CUDA_CHECK(cudaGetLastError());
}

void solospec_draft_proposals(const Tensor& logits, Tensor& drafts, std::int32_t mask_id,
                              cudaStream_t stream) {
    require(logits.is_contiguous() && drafts.dtype == DType::I32 && drafts.is_contiguous() &&
                drafts.data != nullptr,
            "solospec_draft_proposals: invalid tensors");
    const int vocab = static_cast<int>(logits.ne[0]);
    const int width = static_cast<int>(logits.ne[1]);
    require(width >= 2 && drafts.ne[0] == width - 1, "solospec_draft_proposals: width mismatch");
    require(logits.ne[2] == 1 && logits.ne[3] == 1 &&
                (logits.dtype == DType::BF16 || logits.dtype == DType::FP32),
            "solospec_draft_proposals: logits must be BF16 or FP32");
    if (logits.dtype == DType::BF16) {
        solospec_proposals_kernel<__nv_bfloat16><<<static_cast<unsigned>(width - 1), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<int*>(drafts.data), vocab,
            width, mask_id);
    } else {
        solospec_proposals_kernel<float><<<static_cast<unsigned>(width - 1), 256, 0, stream>>>(
            static_cast<const float*>(logits.data), static_cast<int*>(drafts.data), vocab, width,
            mask_id);
    }
    CUDA_CHECK(cudaGetLastError());
}

void solospec_carry_init(const Tensor& pending, Tensor& ids, Tensor& weights, std::int32_t mask_id,
                         cudaStream_t stream) {
    require(pending.dtype == DType::I32 && pending.is_contiguous() && pending.numel() >= 1 &&
                ids.dtype == DType::I32 && weights.dtype == DType::FP32 && ids.is_contiguous() &&
                weights.is_contiguous() && ids.data != nullptr && weights.data != nullptr,
            "solospec_carry_init: invalid tensors");
    const int width = static_cast<int>(ids.ne[0]);
    const int topk  = static_cast<int>(ids.ne[1]);
    require(width > 0 && topk > 0 && topk <= 8 && ids.ne[2] == 1 && ids.ne[3] == 1 &&
                weights.ne[0] == width && weights.ne[1] == topk && weights.ne[2] == 1 &&
                weights.ne[3] == 1,
            "solospec_carry_init: carry shape mismatch");
    const int total = width * topk;
    require(total <= 256, "solospec_carry_init: carry exceeds one block");
    solospec_carry_init_kernel<<<1, 256, 0, stream>>>(
        static_cast<const int*>(pending.data), static_cast<int*>(ids.data),
        static_cast<float*>(weights.data), width, topk, mask_id);
    CUDA_CHECK(cudaGetLastError());
}

void solospec_carry_update(const Tensor& logits, const Tensor& licensed_count,
                           const Tensor& next_pending, Tensor& ids, Tensor& weights,
                           std::int32_t mask_id, cudaStream_t stream) {
    require(logits.is_contiguous() && (logits.dtype == DType::BF16 || logits.dtype == DType::FP32) &&
                licensed_count.dtype == DType::I32 && next_pending.dtype == DType::I32 &&
                ids.dtype == DType::I32 && weights.dtype == DType::FP32 && ids.is_contiguous() &&
                weights.is_contiguous() && licensed_count.numel() >= 1 &&
                next_pending.numel() >= 1 && ids.data != nullptr && weights.data != nullptr,
            "solospec_carry_update: invalid tensors");
    const int vocab = static_cast<int>(logits.ne[0]);
    const int width = static_cast<int>(logits.ne[1]);
    const int topk  = static_cast<int>(ids.ne[1]);
    require(width >= 2 && logits.ne[2] == 1 && logits.ne[3] == 1 && ids.ne[0] == width &&
                weights.ne[0] == width && weights.ne[1] == topk && topk > 0 && topk <= 8 &&
                ids.ne[2] == 1 && ids.ne[3] == 1 && weights.ne[2] == 1 && weights.ne[3] == 1,
            "solospec_carry_update: carry shape mismatch");
    solospec_carry_init_kernel<<<1, 256, 0, stream>>>(
        static_cast<const int*>(next_pending.data), static_cast<int*>(ids.data),
        static_cast<float*>(weights.data), width, topk, mask_id);
    const auto launch = [&](const auto* logits_ptr) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(logits_ptr)>>;
        solospec_carry_update_kernel<T><<<static_cast<unsigned>(width - 1), 256, 0, stream>>>(
            logits_ptr, static_cast<const int*>(licensed_count.data),
            static_cast<const int*>(next_pending.data), static_cast<int*>(ids.data),
            static_cast<float*>(weights.data), vocab, width, topk, mask_id);
    };
    if (logits.dtype == DType::BF16) {
        launch(static_cast<const __nv_bfloat16*>(logits.data));
    } else {
        launch(static_cast<const float*>(logits.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void blend_weighted_embeddings(const Tensor& gathered, const Tensor& weights, Tensor& out,
                               int width, int topk, cudaStream_t stream) {
    require(gathered.dtype == DType::BF16 && weights.dtype == DType::FP32 &&
                out.dtype == DType::BF16,
            "gathered and out must be BF16 and weights FP32");
    const int hidden = static_cast<int>(gathered.ne[0]);
    require(hidden > 0 && width > 0 && topk > 0, "sizes must be positive");
    require(gathered.is_contiguous() && gathered.ne[1] == width && gathered.ne[2] == topk &&
                gathered.ne[3] == 1,
            "gathered must be [hidden, width, topk]");
    require(weights.is_contiguous() && weights.numel() == static_cast<std::int64_t>(width) * topk,
            "weights must be [topk, width]");
    require(out.ne[0] == hidden && out.ne[1] == width && out.is_contiguous(),
            "out must be [hidden, width]");
    constexpr int kThreads = 256;
    const dim3 grid(static_cast<unsigned>((hidden + kThreads - 1) / kThreads),
                    static_cast<unsigned>(width));
    blend_weighted_embeddings_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gathered.data),
        static_cast<const float*>(weights.data), hidden, static_cast<__nv_bfloat16*>(out.data),
        width, topk);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
