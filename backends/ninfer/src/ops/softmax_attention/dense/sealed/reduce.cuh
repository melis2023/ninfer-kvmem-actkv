#pragma once

// The key splits of one query row merged: each weighted by its maximum, summed, normalized and
// rotated back into a BF16 output row (docs/maintainer/sealed-kv.md). A CTA a row.

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/dense/sealed/launch.h"
#include "ops/softmax_attention/dense/sealed/rotate.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <stdexcept>

namespace ninfer::ops::sealed {

inline constexpr int kReduceWarps   = 16;
inline constexpr int kMaximumSplits = 512;

// One output row's gate (Gate): either pointer, or neither. A BF16 gate multiplies the stored BF16,
// as a standalone multiply after the attention would.
struct GateRow {
    const __nv_bfloat16* stored = nullptr;
    const float* exact          = nullptr;
};

template <int D>
__device__ __forceinline__ GateRow gate_row(const Call& call, int column, int q_head) {
    if (call.gate.data == nullptr) { return {}; }
    if (call.gate.type == RowType::Fp32) {
        return {nullptr,
                static_cast<const float*>(call.gate.data) + column * call.gate.stride + q_head * D};
    }
    return {static_cast<const __nv_bfloat16*>(call.gate.data) +
                (static_cast<std::int64_t>(column) * call.q_heads + q_head) * D,
            nullptr};
}

__device__ __forceinline__ void store_gated(const GateRow& gate, __nv_bfloat16* out, int d,
                                            float value) {
    if (gate.exact != nullptr) { value *= sigmoid(gate.exact[d]); }
    const __nv_bfloat16 reduced = __float2bfloat16(value);
    out[d]                      = gate.stored == nullptr
                                      ? reduced
                                      : __float2bfloat16_rn(__bfloat162float(reduced) *
                                                            sigmoid(__bfloat162float(gate.stored[d])));
}

template <int D>
__device__ __forceinline__ void reduce_hidden_row(const GateRow& gate, __nv_bfloat16* out) {
    for (int d = static_cast<int>(threadIdx.x); d < D; d += kReduceWarps * 32) {
        store_gated(gate, out, d, 0.0F);
    }
}

// The logit of query head `q_head`'s sink at a column, in a score's log2 unit, or -inf without one.
__device__ __forceinline__ float sink_score(const Call& call, int column, int q_head) {
    return call.sinks == nullptr ? -CUDART_INF_F
                                 : call.sinks[column * call.sink_stride + q_head] * kLog2e;
}

// Split s of the row lies at partial row `row` + s * `stride`.
template <int D>
__device__ __forceinline__ void reduce_row(const Partials& partials, std::int64_t row,
                                           std::int64_t stride, int splits, float sink,
                                           const GateRow& gate, __nv_bfloat16* out) {
    constexpr int W     = D / 32;
    constexpr int Block = kReduceWarps * 32;
    const int tid       = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ float weight[kMaximumSplits], offset[kMaximumSplits];
    __shared__ float gathered[kReduceWarps][D];
    __shared__ float scalar[kReduceWarps];
    float own_mass[kMaximumSplits / Block + 1];
    float widest = -CUDART_INF_F;
    for (int split = tid; split < splits; split += Block) {
        const float4 stats      = partials.stats[row + split * stride];
        const float top         = stats.y > 0.0F ? stats.x : -CUDART_INF_F;
        weight[split]           = top;
        offset[split]           = stats.z;
        own_mass[split / Block] = stats.y;
        widest                  = fmaxf(widest, top);
    }
    widest = warp_max(widest);
    if (lane == 0) { scalar[warp] = widest; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kReduceWarps; ++w) { widest = fmaxf(widest, scalar[w]); }
    widest     = fmaxf(widest, sink);
    float mass = 0.0F;
    for (int split = tid; split < splits; split += Block) {
        const float top = weight[split];
        const float w   = top > -CUDART_INF_F ? exp2_approx(top - widest) : 0.0F;
        weight[split]   = w;
        mass += w * own_mass[split / Block];
    }
    mass = warp_sum(mass);
    __syncthreads();
    if (lane == 0) { scalar[warp] = mass; }

    float sums[W] = {};
    for (int split = warp; split < splits; split += kReduceWarps) {
        const float w     = weight[split];
        const float shift = offset[split];
        const float* from = partials.sums + (row + split * stride) * D;
        if (w == 0.0F) { continue; }
        float value[W];
#pragma unroll
        for (int i = 0; i < W; ++i) { value[i] = from[lane + 32 * i]; }
#pragma unroll
        for (int i = 0; i < W; ++i) { sums[i] = __fmaf_rn(w, value[i] - shift, sums[i]); }
    }
#pragma unroll
    for (int i = 0; i < W; ++i) { gathered[warp][lane + 32 * i] = sums[i]; }
    __syncthreads();
    if (warp != 0) { return; }
    mass = sink > -CUDART_INF_F ? exp2_approx(sink - widest) : 0.0F;
#pragma unroll
    for (int w = 0; w < kReduceWarps; ++w) { mass += scalar[w]; }
    const float inverse = mass > 0.0F ? 1.0F / mass : 0.0F;
#pragma unroll
    for (int i = 0; i < W; ++i) {
        float total = gathered[0][lane + 32 * i];
#pragma unroll
        for (int w = 1; w < kReduceWarps; ++w) { total += gathered[w][lane + 32 * i]; }
        sums[i] = total * inverse;
    }
    rotate_row<D>(sums, lane);
#pragma unroll
    for (int i = 0; i < W; ++i) { store_gated(gate, out, lane + 32 * i, sums[i]); }
}

// Calls body<D>() for a head dimension the sealed caches serve.
template <class Body>
void with_head_dim(std::int32_t head_dim, Body&& body) {
    if (head_dim == 256) { return body.template operator()<256>(); }
    if (head_dim == 128) { return body.template operator()<128>(); }
    throw std::invalid_argument("sealed KV: unsupported head dimension");
}

// Calls body<Biased>(): the kernels with a relative bias exist for head dimension 128.
template <int D, class Body>
void with_bias(bool biased, Body&& body) {
    if (!biased) { return body.template operator()<false>(); }
    if constexpr (D == 128) {
        body.template operator()<true>();
    } else {
        throw std::invalid_argument("sealed KV: a relative bias takes heads of 128 values");
    }
}

// Calls body<KeyBits, ValueBits>() for a format's widths.
template <class Body>
void with_format(Format format, Body&& body) {
    if (format.value_bits == 4) { return body.template operator()<4, 4>(); }
    if (format.key_bits == 4) { return body.template operator()<4, 2>(); }
    return body.template operator()<2, 2>();
}

} // namespace ninfer::ops::sealed
