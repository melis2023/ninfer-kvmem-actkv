// ninfer::ops - the MoE router of Qwen3.8-Flash-Next and Qwen4-35B-A3B (contract in
// include/ninfer/ops/moe_route.h). Two steps: the E + 1 logits (the experts and the shared gate) as
// a GEMV with one warp per row and the router streamed in 16-byte vectors by every CTA of the
// device (or, for a BF16 input of more than eight tokens, as cuBLAS tensor-core GEMMs with FP32
// accumulation), then one warp per token whose lanes sort their logits once and take top-k rounds
// of the lanes' best heads, preferring the lower index on ties (softmax is monotonic). Given a
// completion counter, a call of up to eight tokens runs the second step in the GEMV's last CTA
// instead of a launch of its own, with the same code. On Blackwell a block stages its inputs when
// they fit in shared memory and the device profile has not selected the two-column split. A
// low-rank logit update joins each expert logit as the GEMV stores it, or in a
// launch of its own after the GEMMs.
#include "ninfer/ops/moe_route.h"
#include "ninfer/expert_limits.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/common/route_order.cuh"
#include "ops/linear/sm70/sm70_gemm.h"

#include <cublas_v2.h>
#include <cuda/atomic>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

constexpr int kMaxExperts = 512;
// The logits GEMV: one warp per row, four rows and eight token columns per CTA, so a decode
// step's 513 rows spread over every multiprocessor.
constexpr int kRowWarps    = 4;
constexpr int kColumnChunk = 8;

// One implemented geometry: hidden 2560 with ten experts a token (Qwen3.8-Flash-Next), or hidden
// 2048 with eight (Qwen4-35B-A3B). Every kernel is instantiated for each.
template <int Hidden, int TopK>
struct Geometry {
    static constexpr int kHidden         = Hidden;
    static constexpr int kTopK           = TopK;
    static constexpr int kVectors        = Hidden / 8; // 16-byte vectors per router row
    static constexpr int kVectorsPerLane = kVectors / 32;
    static_assert(kVectors % 32 == 0);
};
using FlashNext = Geometry<2560, 10>;
using MoeA3B    = Geometry<2048, 8>;
// On Blackwell the unsplit kernel for up to eight tokens stages its inputs once per CTA when
// they fit in shared memory. Every row's warp then reads them there instead of from L2 in
// its product loop, where each of the lane's steps waited on its own input loads. On an RTX 5090
// staging took 1.2 us off the GEMV's 5.5 at one token. From five tokens on the CTA holds eight rows
// and selects eight tokens at once: Qwen4-35B-A3B's rounds of eight tokens ran 1.3% faster than
// with four rows and inputs from L2 (0.3% of that without the staging). Ampere code reads the
// inputs from L2 at every width: on an RTX 3090 staging added 0.45-1.1 us at one to four.
constexpr int kStagedBytes = 40960;
// The selection: one warp per token, eight logits per lane up to 256 experts, else sixteen.
constexpr int kSelectWarps = 4;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

template <typename Input>
__device__ __forceinline__ void load_input(const Input* p, float (&out)[8]) {
    if constexpr (std::is_same_v<Input, float>) {
        const float4 a = *reinterpret_cast<const float4*>(p);
        const float4 b = *reinterpret_cast<const float4*>(p + 4);
        out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
        out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
    } else {
        unpack_bf16x8(*reinterpret_cast<const uint4*>(p), out);
    }
}

// A logit as an unsigned key in the logits' order, both zeros one key (they tie in `better`).
__device__ __forceinline__ unsigned int order_key(float value) {
    const unsigned int u = __float_as_uint(value == 0.0f ? 0.0f : value);
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

// The logit of an ordered key: order_key's inverse, both zeros coming back as +0.
__device__ __forceinline__ float key_value(unsigned int key) {
    return __uint_as_float((key & 0x80000000u) != 0 ? (key & 0x7fffffffu) : ~key);
}

// The warp's best of the lanes' (key, expert) heads: the largest key, then the lowest expert
// holding it.
__device__ __forceinline__ void warp_best(unsigned int key, int index, unsigned int& top,
                                          int& win) {
#if __CUDA_ARCH__ >= 800
    top = __reduce_max_sync(0xffffffffu, key);
    win = int(__reduce_min_sync(0xffffffffu, key == top ? unsigned(index) : 0xffffffffu));
#else
    top = key;
    win = index;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned int other = __shfl_xor_sync(0xffffffffu, top, offset);
        const int other_index    = __shfl_xor_sync(0xffffffffu, win, offset);
        if (other > top || (other == top && other_index < win)) {
            top = other;
            win = other_index;
        }
    }
#endif
}

// One pass of the lane's odd-even transposition sort: pairs (First, First + 1), (First + 2, ...),
// the strictly larger key moved forward.
template <int First, int PerLane>
__device__ __forceinline__ void exchange_pairs(unsigned int (&key)[PerLane], int (&index)[PerLane]) {
#pragma unroll
    for (int i = First; i + 1 < PerLane; i += 2) {
        if (key[i + 1] > key[i]) {
            const unsigned int k = key[i];
            const int j          = index[i];
            key[i]               = key[i + 1];
            index[i]             = index[i + 1];
            key[i + 1]           = k;
            index[i + 1]         = j;
        }
    }
}

// Token t's selection from its logits `row` (the E experts, then the shared gate), by one warp
// whose lanes hold PerLane logits each (32 * PerLane >= E). The loads bypass L1: in the GEMV's
// last CTA, other CTAs wrote the row.
// With `held` (the route bias), the selection ranks p = softmax(logits) plus held.bias for each
// held expert, and `chosen` takes the chosen experts' logits back for their weights.
template <int Top, int PerLane>
__device__ __forceinline__ void select_token(const float* __restrict__ row, int experts, int t,
                                             int lane, int* __restrict__ ids,
                                             float* __restrict__ weights,
                                             float* __restrict__ shared,
                                             const ExpertRouteBias& held, int top_k, int norm_k) {
    // Lane l holds experts l, l + 32, ...: ascending within a lane.
    float values[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        values[i]   = e < experts ? route_order(__ldcg(row + e)) : -INFINITY;
    }
    if (held.enabled()) {
        float top = -INFINITY;
#pragma unroll
        for (int i = 0; i < PerLane; ++i) { top = fmaxf(top, values[i]); }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            if (lane + 32 * i < experts) { sum += __expf(values[i] - top); }
        }
        sum = warp_sum(sum);
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            const int e = lane + 32 * i;
            if (e < experts) {
                values[i] = __expf(values[i] - top) / sum + expert_route_bonus(held, e);
            }
        }
    }
    // The lane's (key, expert) pairs, sorted once: an odd-even transposition sort that moves only
    // a strictly larger key forward, so equal keys keep the lower expert first. Past the experts,
    // key 0 sorts below every score and an index past every expert marks the lane.
    unsigned int key[PerLane];
    int index[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        key[i]      = e < experts ? order_key(values[i]) : 0u;
        index[i]    = e < experts ? e : kMaxExperts + lane;
    }
#pragma unroll 1
    for (int pass = 0; pass < PerLane; pass += 2) {
        exchange_pairs<0>(key, index);
        exchange_pairs<1>(key, index);
    }
    // Lane k keeps the k-th choice. Each round takes the warp's best head and its lane drops it; a
    // lane wins at most top-k rounds, so only its first top-k pairs ever reach the head. The sort's
    // passes and the rounds stay loops: in a Qwen4-35B-A3B decode step on an RTX 3090 the fused
    // launch took 7.8 us with them, 9.2 with both unrolled and 11.9 with unrolled rounds of an
    // arg-max over sixteen logits a lane, while the loops and the unrolled sort ran equally fast
    // in launches measured alone.
    constexpr int kHeads = Top == 0 || PerLane < Top ? PerLane : Top;
    unsigned int mine = 0u;
    int mine_index    = 0;
#pragma unroll 1
    for (int k = 0; k < max(top_k, norm_k); ++k) {
        unsigned int top;
        int win;
        warp_best(key[0], index[0], top, win);
        if (lane == k) {
            mine       = top;
            mine_index = win;
        }
        if (index[0] == win) {
#pragma unroll
            for (int i = 0; i + 1 < kHeads; ++i) {
                key[i]   = key[i + 1];
                index[i] = index[i + 1];
            }
            key[kHeads - 1]   = 0u;
            index[kHeads - 1] = kMaxExperts + lane;
        }
    }
    if (lane == 0) { shared[t] = 1.0f / (1.0f + __expf(-__ldcg(row + experts))); }
    // For token-alpha, divide by the trained top-k sum even when returning fewer or more
    // routes. The full softmax denominator cancels, including for the extra routes. Under a
    // route bias, the chosen logits come back, relative to the largest of them. The sum adds the
    // choices in order.
    float chosen = key_value(mine);
    float top    = __shfl_sync(0xffffffffu, chosen, 0);
    if (held.enabled()) {
        chosen = lane < top_k ? route_order(__ldcg(row + mine_index)) : -INFINITY;
        top    = chosen;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
        }
    }
    const float e = __expf(chosen - top);
    float sum     = 0.0f;
#pragma unroll
    for (int k = 0; k < norm_k; ++k) { sum += __shfl_sync(0xffffffffu, e, k); }
    if (lane < top_k) {
        ids[t * top_k + lane]     = mine_index;
        weights[t * top_k + lane] = e / sum;
    }
}

// select_token with eight logits a lane up to 256 experts, else sixteen.
template <int Top>
__device__ __forceinline__ void select_any(const float* __restrict__ row, int experts, int t,
                                           int lane, int* __restrict__ ids,
                                           float* __restrict__ weights, float* __restrict__ shared,
                                           const ExpertRouteBias& held, int top_k, int norm_k) {
    if (experts <= 256) {
        select_token<Top, 8>(row, experts, t, lane, ids, weights, shared, held, Top ? Top : top_k,
                             Top ? Top : norm_k);
    } else {
        select_token<Top, kMaxExperts / 32>(row, experts, t, lane, ids, weights, shared, held,
                                            Top ? Top : top_k, Top ? Top : norm_k);
    }
}

// The low-rank logit update (RouteLogitUpdate) as the kernels read it; a null `up` is none.
struct LogitUpdate {
    const float* u         = nullptr;
    const float* up        = nullptr;
    const float* pass      = nullptr;
    const float* remaining = nullptr;
    float scale            = 1.0f;
    int u_rows = 0, offset = 0, rank = 0;
};

// The update of expert e's logit of token t: its rank values in ascending order, one FMA each.
__device__ __forceinline__ float logit_update(const LogitUpdate& d, int e, int t) {
    const float* row    = d.up + static_cast<std::int64_t>(e) * d.rank;
    const float* column = d.u + static_cast<std::int64_t>(t) * d.u_rows + d.offset;
    float sum           = 0.0f;
    for (int r = 0; r < d.rank; ++r) {
        float g = 1.0f;
        if (d.pass != nullptr) { g += d.pass[r]; }
        if (d.remaining != nullptr) { g += d.remaining[r]; }
        sum = fmaf(row[r], d.scale * g * column[r], sum);
    }
    return sum;
}

// The update added into the logits of a call whose logits a GEMM wrote: a thread a logit.
__global__ void moe_route_update_kernel(float* __restrict__ logits, int experts, int tokens,
                                        LogitUpdate update) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::int64_t>(experts) * tokens) { return; }
    const int e = static_cast<int>(i % experts);
    const int t = static_cast<int>(i / experts);
    logits[static_cast<std::int64_t>(t) * (experts + 1) + e] += logit_update(update, e, t);
}

template <int Top>
__global__ void __launch_bounds__(kSelectWarps * 32)
    moe_route_select_kernel(const float* __restrict__ logits, int experts, int tokens,
                            int* __restrict__ ids, float* __restrict__ weights,
                            float* __restrict__ shared, ExpertRouteBias held, int top_k, int norm_k) {
    const int t    = blockIdx.x * kSelectWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= tokens) { return; }
    select_any<Top>(logits + static_cast<std::int64_t>(t) * (experts + 1), experts, t, lane, ids,
                  weights, shared, held, top_k, norm_k);
}

// logits[t, row] for rows 0..E (row E the shared gate), FP32 [E + 1, tokens]. With Select (one
// column chunk, a grid of one row of CTAs), each CTA counts itself in `done` once its logits have
// reached the device, and the last one counted selects every token, a warp a token, and leaves
// `done` at zero. A CTA takes Columns token columns (at least its chunk's count): every column's
// input load is unconditional (a column past the chunk's last token reads that token again), so
// the loads go out together instead of each step waiting on its own, and only the kept columns'
// sums are reduced and stored. A column's sum is the same at every Columns.
template <class G, typename Input, bool Select, bool Staged, int Columns, int Warps,
          bool Split = false>
__global__ void __launch_bounds__(Warps * 32)
    moe_route_logits_kernel(const Input* __restrict__ m, const __nv_bfloat16* __restrict__ router,
                            const __nv_bfloat16* __restrict__ shared_gate, int experts, int tokens,
                            float* __restrict__ logits, unsigned int* __restrict__ done,
                            int* __restrict__ ids, float* __restrict__ weights,
                            float* __restrict__ shared, ExpertRouteBias held, LogitUpdate update) {
    const int row    = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int lane   = threadIdx.x & 31;
    constexpr int tile = Split ? Columns : kColumnChunk;
    const int t0       = blockIdx.y * tile;
    const int count    = min(tile, tokens - t0);
    const bool owned = row <= experts;
    if (!Select && !Staged && !owned) { return; }
    // The staged inputs: count rows of G::kHidden values, 16-byte vectors.
    constexpr int kRowVectors = G::kHidden * static_cast<int>(sizeof(Input)) / 16;
    __shared__ uint4 staged[Staged ? Columns * kRowVectors : 1];
    // Every weight load of the lane is in flight before the first product (and the staging).
    uint4 wv[G::kVectorsPerLane];
    if (owned) {
        const auto* w = reinterpret_cast<const uint4*>(
            row < experts ? router + static_cast<std::int64_t>(row) * G::kHidden : shared_gate);
#pragma unroll
        for (int i = 0; i < G::kVectorsPerLane; ++i) {
            wv[i] = ninfer::pdl::arch_load_weights(w + lane + 32 * i);
        }
    }
    // The router's rows are stored data: read ahead of the wait for the call's inputs.
    ninfer::pdl::arch_wait_release();
    m = ninfer::pdl::arch_coherent(m);
    if constexpr (Staged) {
        const auto* x =
            reinterpret_cast<const uint4*>(m + static_cast<std::int64_t>(t0) * G::kHidden);
        for (int v = threadIdx.x; v < count * kRowVectors; v += Warps * 32) { staged[v] = x[v]; }
        __syncthreads();
    }
    if (owned) {
        float acc[Columns] = {};
#pragma unroll
        for (int i = 0; i < G::kVectorsPerLane; ++i) {
            const int v = lane + 32 * i;
            float wf[8];
            unpack_bf16x8(wv[i], wf);
#pragma unroll
            for (int j = 0; j < Columns; ++j) {
                const int c = min(j, count - 1);
                float x[8];
                if constexpr (Staged) {
                    load_input(reinterpret_cast<const Input*>(staged) +
                                   static_cast<std::int64_t>(c) * G::kHidden + 8 * v,
                               x);
                } else {
                    load_input(m + static_cast<std::int64_t>(t0 + c) * G::kHidden + 8 * v, x);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[j] = fmaf(wf[e], x[e], acc[j]); }
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int j = 0; j < Columns; ++j) {
            if (j < count) { // uniform across the warp
                const float v = warp_sum(acc[j]);
                if (j == lane) { mine = v; }
            }
        }
        if (lane < count) {
            if (update.up != nullptr && row < experts) {
                mine += logit_update(update, row, t0 + lane);
            }
            logits[static_cast<std::int64_t>(t0 + lane) * (experts + 1) + row] = mine;
        }
    }
    if constexpr (Select) {
        // The barrier orders the CTA's logits before thread 0's release; its acquire, before the
        // barrier, orders every CTA's logits before the last CTA's reads.
        __shared__ bool last;
        __syncthreads();
        if (threadIdx.x == 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> counter(*done);
            // Column tiles publish disjoint logits. The last CTA sees every tile.
            const unsigned blocks = Split ? gridDim.x * gridDim.y : gridDim.x;
            last = counter.fetch_add(1u, cuda::memory_order_acq_rel) + 1u == blocks;
        }
        __syncthreads();
        if (!last) { return; }
        for (int t = threadIdx.x >> 5; t < (Split ? tokens : count); t += Warps) {
            select_any<G::kTopK>(logits + static_cast<std::int64_t>(t) * (experts + 1), experts, t,
                          lane, ids, weights, shared, held, G::kTopK, G::kTopK);
        }
        if (threadIdx.x == 0) { *done = 0; }
    }
}

bool aligned16(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }

// One handle per device, created on first use and kept: the stream is set per call.
cublasHandle_t blas_handle() {
    static constexpr int kMaxDevices = 16;
    static cublasHandle_t handles[kMaxDevices]{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("moe_route: device index out of range");
    }
    if (handles[device] == nullptr && cublasCreate(&handles[device]) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("moe_route: cublasCreate failed");
    }
    return handles[device];
}

// logits rows [first, first + rows) of every token (column-major, ldc = experts + 1) = W . m for
// W BF16 [rows][hidden] and m BF16 [tokens][hidden].
void logits_gemm(cudaStream_t stream, const __nv_bfloat16* w, int rows, const __nv_bfloat16* m,
                 int tokens, int hidden, float* logits, int ldc) {
    const cublasHandle_t handle = blas_handle();
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("moe_route: cublasSetStream failed");
    }
    const float one = 1.0f, zero = 0.0f;
    if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, hidden, &one, w, CUDA_R_16BF,
                     hidden, m, CUDA_R_16BF, hidden, &zero, logits, CUDA_R_32F, ldc,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("moe_route: logits GEMM failed");
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("moe_route: ") + message); }
}

// The geometry of a call: the input's width selects it, and the routes must hold its top-k.
template <class F>
void with_geometry(std::int64_t hidden, std::int64_t top, F&& f) {
    require(top >= 1 && top <= kMaxExpertsPerToken, "expected 1..16 routes per token");
    if (hidden == FlashNext::kHidden) { return f(FlashNext{}); }
    if (hidden == MoeA3B::kHidden) { return f(MoeA3B{}); }
    throw std::invalid_argument("moe_route: hidden must be 2560 or 2048");
}

} // namespace

std::size_t moe_route_workspace_bytes(std::int32_t tokens, std::int32_t experts,
                                      std::int32_t hidden) {
    require(tokens > 0 && hidden > 0 && experts >= MoeA3B::kTopK && experts <= kMaxExperts,
            "tokens and hidden must be positive and experts in [8, 512]");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::FP32, {experts + 1, tokens});
    if (tokens > kColumnChunk && detail::sm70::takes_bf16_product()) {
        (void)layout.alloc_bytes(detail::sm70::bf16_product_bytes(experts, hidden, tokens));
    }
    return layout.peak_bytes(1);
}

void moe_route(const Tensor& m, const Tensor& router, const Tensor& shared_gate,
               WorkspaceArena& workspace, Tensor& ids, Tensor& weights, Tensor& shared,
               cudaStream_t stream, std::uint32_t* done, const ExpertRouteBias& held,
               const RouteLogitUpdate* update, bool early, std::int32_t normalization_top) {
    with_geometry(m.ne[0], ids.ne[0], [&]<class G>(G) {
        constexpr int kHidden = G::kHidden;
        const int top_k = ids.ne[0];
        const int norm_k = normalization_top ? normalization_top : top_k;
        require(norm_k >= 1 && norm_k <= kMaxExpertsPerToken && norm_k <= router.ne[1] &&
                    (norm_k == top_k || !held.enabled()),
                "invalid normalization count or biased token-alpha routing");
        const bool trained = top_k == G::kTopK && norm_k == top_k;
        require((m.dtype == DType::BF16 || m.dtype == DType::FP32) && m.is_contiguous() &&
                    m.data != nullptr && aligned16(m.data) && m.ne[1] > 0 && m.ne[2] == 1,
                "m must be contiguous 16-byte aligned BF16 or FP32 [hidden, tokens]");
        const std::int32_t tokens  = m.ne[1];
        const std::int32_t experts = router.ne[1];
        require(router.dtype == DType::BF16 && router.is_contiguous() && router.data != nullptr &&
                    aligned16(router.data) && router.ne[0] == kHidden && experts >= top_k &&
                    experts <= kMaxExperts && router.ne[2] == 1,
                "router must be 16-byte aligned BF16 [hidden, experts] with top-k to 512 experts");
        require(shared_gate.dtype == DType::BF16 && shared_gate.is_contiguous() &&
                    shared_gate.data != nullptr && aligned16(shared_gate.data) &&
                    shared_gate.ne[0] == kHidden && shared_gate.ne[1] == 1,
                "shared_gate must be 16-byte aligned BF16 [hidden]");
        require(ids.dtype == DType::I32 && ids.is_contiguous() && ids.data != nullptr &&
                    ids.ne[1] == tokens,
                "ids must be I32 [top-k, tokens]");
        require(weights.dtype == DType::FP32 && weights.is_contiguous() &&
                    weights.data != nullptr && weights.ne[0] == top_k && weights.ne[1] == tokens,
                "weights must be FP32 [top-k, tokens]");
        require(shared.dtype == DType::FP32 && shared.is_contiguous() && shared.data != nullptr &&
                    shared.ne[0] == tokens,
                "shared must be FP32 [tokens]");
        LogitUpdate lowrank;
        if (update != nullptr) {
            const auto vector = [](const Tensor& t, std::int32_t n) {
                return t.data == nullptr ||
                       (t.dtype == DType::FP32 && t.is_contiguous() && t.numel() == n);
            };
            const std::int32_t rank = update->up.ne[0];
            require(update->up.dtype == DType::FP32 && update->up.is_contiguous() &&
                        update->up.data != nullptr && rank > 0 && rank <= 128 && rank % 4 == 0 &&
                        update->up.ne[1] == experts && update->up.ne[2] == 1,
                    "an update's up must be a contiguous FP32 [R, experts] tensor, R a multiple "
                    "of four up to 128");
            require(update->u.dtype == DType::FP32 && update->u.is_contiguous() &&
                        update->u.data != nullptr && update->rank_offset >= 0 &&
                        update->rank_offset + rank <= update->u.ne[0] && update->u.ne[1] == tokens,
                    "an update's u must be a contiguous FP32 [>= offset + R, tokens] tensor");
            require(vector(update->pass, rank) && vector(update->remaining, rank),
                    "an update's gate rows must be FP32 [R] or empty");
            lowrank = {static_cast<const float*>(update->u.data),
                       static_cast<const float*>(update->up.data),
                       static_cast<const float*>(update->pass.data),
                       static_cast<const float*>(update->remaining.data),
                       update->scale,
                       update->u.ne[0],
                       update->rank_offset,
                       rank};
        }
        auto scope      = workspace.scope();
        Tensor logits   = workspace.alloc(DType::FP32, {experts + 1, tokens});
        const auto* r   = static_cast<const __nv_bfloat16*>(router.data);
        const auto* g   = static_cast<const __nv_bfloat16*>(shared_gate.data);
        auto* logits_p  = static_cast<float*>(logits.data);
        auto* ids_p     = static_cast<int*>(ids.data);
        auto* weights_p = static_cast<float*>(weights.data);
        auto* shared_p  = static_cast<float*>(shared.data);
        // One column chunk with a counter: the GEMV's last CTA selects.
        // Keep the trained widths on their fused specializations. Other widths reuse the
        // logits pass and select from the complete row in a separate warp.
        const bool fused = done != nullptr && tokens <= kColumnChunk && trained;
        const bool stages =
            tokens <= kColumnChunk && current_device_tier() == DeviceTier::Blackwell;
        const auto gemv = [&]<typename Input, bool Select>(const Input* x) {
            // The fewest columns that hold a chunk: a narrow call's loads are its own.
            const auto with = [&]<int Columns, int Warps = kRowWarps, bool Split = false>() {
                constexpr bool kStages =
                    Columns * kHidden * static_cast<int>(sizeof(Input)) <= kStagedBytes;
                auto* const kernel =
                    stages && kStages && !Split
                        ? moe_route_logits_kernel<G, Input, Select, kStages, Columns, Warps, Split>
                        : moe_route_logits_kernel<G, Input, Select, false, Columns, Warps, Split>;
                constexpr int tile = Split ? Columns : kColumnChunk;
                const dim3 grid(static_cast<unsigned>((experts + Warps) / Warps),
                                static_cast<unsigned>((tokens + tile - 1) / tile));
                ninfer::pdl::launch_arch_if(early || tokens > 1, grid, dim3(Warps * 32), 0, stream,
                                            kernel, x, r, g, experts, tokens, logits_p, done, ids_p,
                                            weights_p, shared_p, held, lowrank);
            };
            if constexpr (Select && std::is_same_v<Input, __nv_bfloat16>) {
                constexpr const char* key =
                    kHidden == 2048 ? "moe_route/bf16/2048" : "moe_route/bf16/2560";
                if (tokens >= 3 && device_route_schedule(key, tokens) == "two_columns") {
                    return with.template operator()<2, kRowWarps, true>();
                }
            }
            if (tokens > 4 && stages) {
                return with.template operator()<kColumnChunk, 2 * kRowWarps>();
            }
            if (tokens == 1) { return with.template operator()<1>(); }
            if (tokens == 2) { return with.template operator()<2>(); }
            if (tokens <= 4) { return with.template operator()<4>(); }
            with.template operator()<kColumnChunk>();
        };
        if (m.dtype == DType::FP32) {
            const auto* x = static_cast<const float*>(m.data);
            fused ? gemv.template operator()<float, true>(x)
                  : gemv.template operator()<float, false>(x);
        } else if (tokens > kColumnChunk) {
            const auto* x = static_cast<const __nv_bfloat16*>(m.data);
            if (detail::sm70::takes_bf16_product()) {
                const DeviceSpan scratch = workspace.alloc_bytes(
                    detail::sm70::bf16_product_bytes(experts, kHidden, tokens));
                detail::sm70::bf16_product(r, experts, kHidden, x, tokens, logits_p, experts + 1,
                                           scratch.data, stream);
            } else {
                logits_gemm(stream, r, experts, x, tokens, kHidden, logits_p, experts + 1);
            }
            logits_gemm(stream, g, 1, x, tokens, kHidden, logits_p + experts, experts + 1);
            if (lowrank.up != nullptr) {
                const std::int64_t count = std::int64_t(experts) * tokens;
                moe_route_update_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                                          stream>>>(logits_p, experts, tokens, lowrank);
            }
        } else {
            const auto* x = static_cast<const __nv_bfloat16*>(m.data);
            fused ? gemv.template operator()<__nv_bfloat16, true>(x)
                  : gemv.template operator()<__nv_bfloat16, false>(x);
        }
        CUDA_CHECK(cudaGetLastError());
        if (fused) { return; }
        const auto select =
            trained ? moe_route_select_kernel<G::kTopK> : moe_route_select_kernel<0>;
        select<<<static_cast<unsigned>((tokens + kSelectWarps - 1) / kSelectWarps), kSelectWarps * 32,
               0, stream>>>(logits_p, experts, tokens, ids_p, weights_p, shared_p, held, top_k, norm_k);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace ninfer::ops
