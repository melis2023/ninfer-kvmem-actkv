// gguf::q8_1_scale and gguf::q8_1_round, the q8_1 numbers that the vector activation's quantizers
// and the producer kernels write without a division, against the divisions they stand for (ggml's
// d = amax / 127 and q = round(x / d)) over every finite BF16 amax and every BF16 x with
// |x| <= amax, on the device the test runs on.

#include "cuda_availability.h"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

__device__ unsigned long long scale_mismatches;
__device__ unsigned long long value_mismatches;
__device__ unsigned first_mismatch; // (amax bits << 16) | x bits, the first one found

__device__ float bf16_value(unsigned bits) { return __uint_as_float(bits << 16); }

// ggml's scale, by the division.
__device__ __noinline__ float ggml_d(float amax) { return amax / 127.0f; }

// Block b takes amax = the BF16 number of bits b (zero and the positive finite numbers); its
// threads take every BF16 x of magnitude at most amax.
__global__ void check_q8_1() {
    const unsigned amax_bits = blockIdx.x;
    const float amax         = bf16_value(amax_bits);
    const float d            = ggml_d(amax);
    const float scale        = ninfer::ops::gguf::q8_1_scale(amax);
    if (threadIdx.x == 0 && scale != d && !(scale == 0.0f && d == 0.0f)) {
        atomicAdd(&scale_mismatches, 1ull);
    }
    for (unsigned x_bits = threadIdx.x; x_bits < 0x10000u; x_bits += blockDim.x) {
        const float x = bf16_value(x_bits);
        if (!(fabsf(x) <= amax)) { continue; }
        const int expected = amax == 0.0f ? 0 : int(static_cast<std::int8_t>(roundf(x / d)));
        std::int8_t q0 = 0, q1 = 0;
        ninfer::ops::gguf::q8_1_round<true>(x, -x, amax, d, q0, q1);
        if (q0 != expected || q1 != -expected) {
            if (atomicAdd(&value_mismatches, 1ull) == 0) {
                first_mismatch = (amax_bits << 16) | x_bits;
            }
        }
    }
}

} // namespace

int main() {
    int count             = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && count == 0)) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    // Zero and every positive finite BF16 number (0x7f80 is +inf).
    check_q8_1<<<0x7f80, 256>>>();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL q8_1_value: launch failed\n");
        return 1;
    }
    unsigned long long scales = 0, values = 0;
    unsigned first = 0;
    cudaMemcpyFromSymbol(&scales, scale_mismatches, sizeof(scales));
    cudaMemcpyFromSymbol(&values, value_mismatches, sizeof(values));
    cudaMemcpyFromSymbol(&first, first_mismatch, sizeof(first));
    if (scales != 0 || values != 0) {
        std::printf("FAIL q8_1_value: %llu scales and %llu values differ from the divisions "
                    "(first amax 0x%04x x 0x%04x)\n",
                    scales, values, first >> 16, first & 0xffffu);
        return 1;
    }
    std::printf("OK q8_1_value\n");
    return 0;
}
