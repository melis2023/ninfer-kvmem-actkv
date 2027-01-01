// The exponential, reciprocal and gate of ops/common/math.cuh without the branches for denormal
// values: on every float, the bits of the general forms wherever the result is a normal number, and
// the stated value elsewhere; on a sample, the FP64 function.
#include "core/device_launch.h"
#include "largest_error.h"
#include "ops/common/math.cuh"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer::test;

constexpr float kLeastNormal = 0x1p-126f;

enum Failure { kExp, kReciprocal, kSigmoid, kFailures };

constexpr const char* kNames[kFailures] = {"exp_approx", "reciprocal_from_one", "sigmoid_approx"};

__device__ __forceinline__ bool same(float a, float b) {
    return __float_as_uint(a) == __float_as_uint(b) || (isnan(a) && isnan(b));
}

// Floats [i << 12, (i + 1) << 12) by their bits, i the thread's index; counts the differences.
__global__ void every_float(unsigned long long* different) {
    const unsigned first      = (blockIdx.x * blockDim.x + threadIdx.x) << 12;
    unsigned count[kFailures] = {};
    for (unsigned i = 0; i < 4096; ++i) {
        const float x       = __uint_as_float(first + i);
        const float power   = __expf(x);
        const float flushed = power < kLeastNormal ? 0.0f : power;
        count[kExp] += !same(ninfer::ops::exp_approx(x), flushed);
        if (x >= 1.0f && x <= 0x1p126f) {
            count[kReciprocal] += !same(ninfer::ops::reciprocal_from_one(x), 1.0f / x);
        }
        const float gate = 1.0f / (1.0f + __expf(-x));
        count[kSigmoid] +=
            !same(ninfer::ops::sigmoid_approx(x), gate < kLeastNormal ? kLeastNormal : gate);
    }
    for (int f = 0; f < kFailures; ++f) {
        if (count[f] != 0) { atomicAdd(different + f, static_cast<unsigned long long>(count[f])); }
    }
}

__global__ void sample(const float* x, float* power, float* gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        power[i] = ninfer::ops::exp_approx(x[i]);
        gate[i]  = ninfer::ops::sigmoid_approx(x[i]);
    }
}

} // namespace

int main() {
    try {
        if (cuda_unavailable()) { return 77; }
        int failures               = 0;
        unsigned long long *device = nullptr, different[kFailures] = {};
        CUDA_CHECK(cudaMalloc(&device, sizeof(different)));
        CUDA_CHECK(cudaMemset(device, 0, sizeof(different)));
        every_float<<<4096, 256>>>(device);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(different, device, sizeof(different), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device));
        for (int f = 0; f < kFailures; ++f) {
            if (different[f] != 0) {
                std::cerr << kNames[f] << ": " << different[f] << " floats differ\n";
                ++failures;
            }
        }

        std::vector<float> x;
        for (int i = -69600; i <= 69600; ++i) { x.push_back(static_cast<float>(i) * 0.00125f); }
        const int n = static_cast<int>(x.size());
        std::vector<float> power(x.size()), gate(x.size());
        float* planes = nullptr;
        CUDA_CHECK(cudaMalloc(&planes, 3 * x.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(planes, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        sample<<<(n + 255) / 256, 256>>>(planes, planes + n, planes + 2 * n, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(
            cudaMemcpy(power.data(), planes + n, x.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gate.data(), planes + 2 * n, x.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(planes));
        double worst = 0.0;
        int outside  = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            // The rounded product x log2(e) moves a large exponent by up to |x| 2^-23.
            const double bound = 4.0e-7 + 1.3e-7 * std::fabs(double(x[i]));
            const double e = std::exp(double(x[i])), g = 1.0 / (1.0 + std::exp(-double(x[i])));
            for (const double error : {std::fabs(power[i] - e) / e, std::fabs(gate[i] - g) / g}) {
                outside += !(error <= bound);
                ninfer::test::keep_largest(worst, error / bound);
            }
        }
        std::cout << "worst error " << worst << " of its bound, " << outside << " outside\n";
        if (outside != 0) { ++failures; }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " device math\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
