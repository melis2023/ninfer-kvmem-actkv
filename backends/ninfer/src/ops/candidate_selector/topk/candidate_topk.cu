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
    const unsigned chunk = (static_cast<unsigned>(valid_rows) + kSplit - 1) / kSplit;
    const unsigned begin = blockIdx.x * chunk;
    const unsigned end   = min(begin + chunk, static_cast<unsigned>(valid_rows));
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const T* source  = logits + std::int64_t(column) * rows;
    Candidate top = empty(), worst = empty();
    for (unsigned base = begin + warp * 32 * kLoads; base < end; base += kBlock * kLoads) {
        Candidate c[kLoads];
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const auto v = base + 32 * j + lane;
            c[j]         = v < end ? Candidate{logit(source, v), static_cast<int>(v)} : nothing();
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

// Each pair of 16-entry lists occupies a complete warp load.
__device__ __forceinline__ Candidate column_topk(const Candidate* partials, int column, int lane) {
    const Candidate* own = partials + std::int64_t(column) * kSplit * kTop;
    Candidate top = empty(), worst = empty();
#pragma unroll 1
    for (int p = 0; p < kSplit; p += 2) { offer(top, worst, own[p * kTop + lane], lane); }
    return top;
}

__global__ void __launch_bounds__(32)
    candidate_topk_combine(const Candidate* __restrict__ partials, std::int32_t* __restrict__ ids,
                           float* __restrict__ scores) {
    const int column = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    const Candidate top = column_topk(partials, column, lane);
    if (lane < kTop) {
        ids[std::int64_t(column) * kTop + lane]    = top.id == INT_MAX ? 0 : top.id;
        scores[std::int64_t(column) * kTop + lane] = top.value;
    }
}

static_assert(sizeof(Candidate) == sizeof(std::int64_t));

__global__ void __launch_bounds__(32)
    pack_shard(const Candidate* partials, int first_id, Candidate* out) {
    const int column = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    Candidate top = column_topk(partials, column, lane);
    if (lane < kTop) {
        if (top.id != INT_MAX) { top.id += first_id; }
        out[std::int64_t(column) * kTop + lane] = top;
    }
}

__global__ void __launch_bounds__(32)
    merge_shards(const Candidate* lists, int columns, int ranks, int* ids, float* scores) {
    const int column = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    Candidate top = empty(), worst = empty();
    for (int rank = 0; rank < ranks; ++rank) {
        const auto offset = (std::int64_t(rank) * columns + column) * kTop;
        offer(top, worst, lane < kTop ? lists[offset + lane] : nothing(), lane);
    }
    if (lane < kTop) {
        const auto i = std::int64_t(column) * kTop + lane;
        ids[i]       = top.id == INT_MAX ? 0 : top.id;
        scores[i]    = top.value;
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

void candidate_topk_shard(const Tensor& logits, std::int32_t first_id, std::int32_t valid_rows,
                          Tensor& list, WorkspaceArena& workspace, cudaStream_t stream) {
    const int columns = logits.ne[1];
    require(logits.data && logits.is_contiguous() && logits.dtype == DType::BF16 &&
                logits.ne[0] > 0 && columns > 0 && columns <= 65535 && logits.ne[2] == 1 &&
                logits.ne[3] == 1 && valid_rows >= 0 && valid_rows <= logits.ne[0] &&
                first_id >= 0 && first_id <= INT_MAX - valid_rows,
            "invalid BF16 shard, global interval or column count");
    require(list.data && list.is_contiguous() && list.dtype == DType::I64 && list.ne[0] == kTop &&
                list.ne[1] == columns && list.ne[2] == 1 && list.ne[3] == 1,
            "shard list must be I64 [16,U]");
    auto scope     = workspace.scope();
    Tensor tmp     = workspace.alloc(DType::I64, {kTop, kSplit, columns});
    auto* partials = static_cast<Candidate*>(tmp.data);
    candidate_topk_partials<<<dim3(kSplit, columns), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], valid_rows, partials);
    CUDA_CHECK(cudaGetLastError());
    pack_shard<<<columns, 32, 0, stream>>>(partials, first_id, static_cast<Candidate*>(list.data));
    CUDA_CHECK(cudaGetLastError());
}

void candidate_topk_merge(const Tensor& lists, Tensor& ids, Tensor& scores, cudaStream_t stream) {
    const int columns = lists.ne[1], ranks = lists.ne[2];
    require(lists.data && lists.is_contiguous() && lists.dtype == DType::I64 &&
                lists.ne[0] == kTop && columns > 0 && ranks > 0 && ranks <= 8 && lists.ne[3] == 1,
            "shard lists must be contiguous I64 [16,U,ranks]");
    const auto output = [&](const Tensor& t, DType type) {
        return t.data && t.is_contiguous() && t.dtype == type && t.ne[0] == kTop &&
               t.numel() == std::int64_t(kTop) * columns;
    };
    require(output(ids, DType::I32) && output(scores, DType::FP32), "invalid merged ids or scores");
    merge_shards<<<columns, 32, 0, stream>>>(static_cast<const Candidate*>(lists.data), columns,
                                             ranks, static_cast<int*>(ids.data),
                                             static_cast<float*>(scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
