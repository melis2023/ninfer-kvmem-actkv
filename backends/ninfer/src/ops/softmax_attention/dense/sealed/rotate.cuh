#pragma once

// The normalized Sylvester transform of one row on one warp, for the head dimensions of the sealed
// caches: lane l holds dimension l + 32 * i in values[i].

#include "ops/kv_cache/hadamard_d256.cuh"

namespace ninfer::ops::sealed {

template <int D>
__device__ __forceinline__ void rotate_row(float (&values)[D / 32], int lane) {
    if constexpr (D == 256) {
        normalized_hadamard_d256_inplace(values, lane);
    } else {
        static_assert(D == 128);
        hadamard_d32_columns_inplace(values, lane);
        const float a = values[0] + values[1], b = values[0] - values[1];
        const float c = values[2] + values[3], e = values[2] - values[3];
        constexpr float Norm = 0.08838834764831845F; // 1 / sqrt(128)
        values[0]            = (a + c) * Norm;
        values[1]            = (b + e) * Norm;
        values[2]            = (a - c) * Norm;
        values[3]            = (b - e) * Norm;
    }
}

} // namespace ninfer::ops::sealed
