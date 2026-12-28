#pragma once

// The Hadamard blocks of an RPBH round (core/weight.h) over values in shared memory.

namespace ninfer::ops::detail {

// Every `block` consecutive of the `dim` values at `v` through the unnormalized Walsh-Hadamard
// transform in Sylvester order. All threads of a CUDA block call it together; it begins and ends
// with a barrier.
__device__ __forceinline__ void hadamard_blocks(float* v, int dim, int block) {
    __syncthreads();
    for (int width = 1; width < block; width *= 2) {
        for (int pair = int(threadIdx.x); pair < dim / 2; pair += int(blockDim.x)) {
            const int low    = pair & (width - 1);
            const int i      = 2 * (pair - low) + low;
            const float left = v[i], right = v[i + width];
            v[i]         = left + right;
            v[i + width] = left - right;
        }
        __syncthreads();
    }
}

} // namespace ninfer::ops::detail
