#pragma once

namespace ninfer::ops {

// Top-k ranks of a block's expert values (larger first, lower id on equal values) without every
// thread reading every value. Thread e holds expert e's value, so lane order is id order inside a
// warp. Each warp keeps its best top_k (warp_route_rank below top_k) as candidates; an expert's
// rank among all candidates is its rank among all experts whenever that is below top_k, since
// whatever beats it is among its own warp's best top_k, and it is top_k or more otherwise.

// The number of lanes of the calling warp whose value beats `mine`. Every lane calls it.
__device__ __forceinline__ int warp_route_rank(float mine) {
    const int lane = int(threadIdx.x & 31);
    int rank       = 0;
#pragma unroll
    for (int o = 1; o < 32; ++o) {
        const int src     = (lane + o) & 31;
        const float other = __shfl_sync(0xFFFFFFFFu, mine, src);
        rank += (other > mine) | ((other == mine) & (src < lane));
    }
    return rank;
}

// The number of the `count` candidates (values and expert ids) that beat `mine`, expert e's value.
__device__ __forceinline__ int candidate_route_rank(const float* values, const int* ids, int count,
                                                    float mine, int e) {
    int rank = 0;
    for (int c = 0; c < count; ++c) {
        const float other = values[c];
        rank += (other > mine) | ((other == mine) & (ids[c] < e));
    }
    return rank;
}

} // namespace ninfer::ops
