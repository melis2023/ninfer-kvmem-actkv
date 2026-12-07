// ninfer::ops - candidate_topk: each column's 16 largest logits (contract in
// include/ninfer/ops/candidate_selector.h). A column's vocabulary splits over kSplit CTAs. A warp
// keeps its best 16 across lanes 0..15 (lane k the k-th) and offers it a load of 32 logits at a
// time: only the logits better than its 16th pass a ballot, and each of those is inserted at its
// rank by one more ballot. A CTA merges its warps' lists the same way, and one warp per column
// merges the CTAs' lists.
#include "ninfer/ops/candidate_selector.h"

#include "core/device_launch.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

constexpr int kTop = 16, kWarps = 4, kBlock = 32 * kWarps, kSplit = 32, kLoads = 4;
constexpr unsigned kFull = 0xFFFFFFFFu;

struct Candidate {
    float value;
    std::int32_t id;
};

// A larger value first, the lower id first on a tie; NaN is never better than anything.
__device__ __forceinline__ bool better(const Candidate& a, const Candidate& b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

// What an empty rank holds, and what a lane with nothing to offer offers (better than nothing).
__device__ __forceinline__ Candidate empty() { return Candidate{-CUDART_INF_F, INT_MAX}; }
__device__ __forceinline__ Candidate nothing() { return Candidate{CUDART_NAN_F, INT_MAX}; }

__device__ __forceinline__ Candidate shuffle(const Candidate& c, int lane) {
    return Candidate{__shfl_sync(kFull, c.value, lane), __shfl_sync(kFull, c.id, lane)};
}

// Offers each lane's `c` to the warp's list `top` (lane k < 16 holds rank k, `worst` rank 15 on
// every lane), in lane order. Every lane calls. Ids are distinct, so `better` orders the list
// totally and the result is the 16 best of the list and the offers whatever their order.
__device__ __forceinline__ void offer(Candidate& top, Candidate& worst, const Candidate& c,
                                      int lane) {
    unsigned pending = __ballot_sync(kFull, better(c, worst));
    while (pending != 0) {
        const int from      = __ffs(pending) - 1;
        const Candidate x   = shuffle(c, from);
        const int rank      = __popc(__ballot_sync(kFull, lane < kTop && better(top, x)));
        const Candidate up  = Candidate{__shfl_up_sync(kFull, top.value, 1),
                                        __shfl_up_sync(kFull, top.id, 1)};
        if (lane < kTop && lane >= rank) { top = lane == rank ? x : up; }
        worst = shuffle(top, kTop - 1);
        pending &= ~(1u << from);
        pending &= __ballot_sync(kFull, better(c, worst));
    }
}

template <typename T>
__device__ __forceinline__ float logit(const T* p, std::int64_t i) {
    if constexpr (std::is_same_v<T, float>) {
        return p[i];
    } else {
        return __bfloat162float(p[i]);
    }
}

// Partial blockIdx.x of column blockIdx.y.
template <typename T>
__global__ void __launch_bounds__(kBlock)
    candidate_topk_partials(const T* __restrict__ logits, std::int64_t rows,
                            std::int32_t valid_rows, Candidate* __restrict__ partials) {
    __shared__ Candidate lists[kWarps][kTop];
    const int column = static_cast<int>(blockIdx.y);
    const int chunk  = (valid_rows + kSplit - 1) / kSplit;
    const int begin  = static_cast<int>(blockIdx.x) * chunk;
    const int end    = min(begin + chunk, valid_rows);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const T* source  = logits + std::int64_t(column) * rows;
    Candidate top = empty(), worst = empty();
    for (int base = begin + warp * 32 * kLoads; base < end; base += kBlock * kLoads) {
        Candidate c[kLoads];
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int v = base + 32 * j + lane;
            c[j]        = v < end ? Candidate{logit(source, v), v} : nothing();
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) { offer(top, worst, c[j], lane); }
    }
    if (lane < kTop) { lists[warp][lane] = top; }
    __syncthreads();
    if (warp != 0) { return; }
#pragma unroll 1
    for (int w = 1; w < kWarps; ++w) {
        offer(top, worst, lane < kTop ? lists[w][lane] : nothing(), lane);
    }
    if (lane < kTop) {
        partials[(std::int64_t(column) * kSplit + blockIdx.x) * kTop + lane] = top;
    }
}

// Column blockIdx.x's partials into its candidates, one warp. A slot no finite or infinite logit
// filled (a column of NaN) names token 0, so a consumer never reads past the vocabulary.
__global__ void __launch_bounds__(32)
    candidate_topk_combine(const Candidate* __restrict__ partials, std::int32_t* __restrict__ ids,
                           float* __restrict__ scores) {
    const int column = static_cast<int>(blockIdx.x);
    const int lane   = static_cast<int>(threadIdx.x);
    const Candidate* own = partials + std::int64_t(column) * kSplit * kTop;
    Candidate top = empty(), worst = empty();
#pragma unroll 1
    for (int p = 0; p < kSplit; p += 2) { offer(top, worst, own[p * kTop + lane], lane); }
    if (lane < kTop) {
        ids[std::int64_t(column) * kTop + lane]    = top.id == INT_MAX ? 0 : top.id;
        scores[std::int64_t(column) * kTop + lane] = top.value;
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("candidate_topk: ") + message); }
}

} // namespace

std::size_t candidate_topk_workspace_capacity_bytes(std::int32_t columns) {
    require(columns > 0, "columns must be positive");
    return std::size_t(columns) * kSplit * kTop * sizeof(Candidate) + 256;
}

void candidate_topk(const Tensor& logits, std::int32_t valid_rows, Tensor& candidate_ids,
                    Tensor& candidate_scores, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t rows = logits.ne[0], columns = logits.ne[1];
    require(logits.data != nullptr && logits.is_contiguous() && logits.ne[2] == 1 &&
                logits.ne[3] == 1 && (logits.dtype == DType::BF16 || logits.dtype == DType::FP32),
            "logits must be contiguous BF16 or FP32 [rows,U]");
    require(columns > 0 && valid_rows >= kTop && valid_rows <= rows,
            "U must be positive and valid_rows in [16,rows]");
    require(candidate_ids.dtype == DType::I32 && candidate_ids.is_contiguous() &&
                candidate_ids.ne[0] == kTop &&
                std::int64_t(candidate_ids.ne[1]) * candidate_ids.ne[2] * candidate_ids.ne[3] ==
                    columns,
            "candidate_ids must be contiguous I32 [16,U]");
    require(candidate_scores.dtype == DType::FP32 && candidate_scores.is_contiguous() &&
                candidate_scores.ne[0] == kTop &&
                std::int64_t(candidate_scores.ne[1]) * candidate_scores.ne[2] *
                        candidate_scores.ne[3] ==
                    columns,
            "candidate_scores must be contiguous FP32 [16,U]");
    auto scope         = workspace.scope();
    Tensor raw         = workspace.alloc(DType::I32, {columns * kSplit * kTop * 2});
    auto* partials     = static_cast<Candidate*>(raw.data);
    const dim3 grid(kSplit, static_cast<unsigned>(columns));
    if (logits.dtype == DType::FP32) {
        candidate_topk_partials<float><<<grid, kBlock, 0, stream>>>(
            static_cast<const float*>(logits.data), rows, valid_rows, partials);
    } else {
        candidate_topk_partials<__nv_bfloat16><<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), rows, valid_rows, partials);
    }
    CUDA_CHECK(cudaGetLastError());
    candidate_topk_combine<<<static_cast<unsigned>(columns), 32, 0, stream>>>(
        partials, static_cast<std::int32_t*>(candidate_ids.data),
        static_cast<float*>(candidate_scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
