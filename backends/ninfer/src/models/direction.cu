#include "models/direction.h"
#include "core/device_launch.h"
#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::models {
namespace {
struct Scales {
    float values[kMaximumLoraAdapters];
};

__global__ void set_scales(float* out, Scales scales, int count) {
    if (threadIdx.x < count) { out[threadIdx.x] = scales.values[threadIdx.x]; }
}

// Each block owns a complete writer output. All dots use the original row, including when
// the request combines adapters whose directions are not orthogonal to one another.
template <class T>
__global__ void project_rows(T* values, int width, const int* lanes, int slot, const float* scales,
                             int adapters, const float* basis, const int* owners,
                             const float* factors, int count) {
    __shared__ float partial[256], coeff[2 * kMaximumLoraAdapters];
    const int tid = threadIdx.x;
    T* row        = values + std::size_t(blockIdx.x) * width;
    scales += (lanes ? lanes[blockIdx.x] : slot) * adapters;
    bool active = false;
    for (int d = 0; d < count; ++d) {
        const float scale = scales[owners[d]];
        if (scale == 0.f) {
            if (!tid) { coeff[d] = 0.f; }
            continue;
        }
        active    = true;
        float sum = 0;
        for (int i = tid; i < width; i += 256) { sum += float(row[i]) * basis[d * width + i]; }
        partial[tid] = sum;
        __syncthreads();
        for (int n = 128; n; n >>= 1) {
            if (tid < n) { partial[tid] += partial[tid + n]; }
            __syncthreads();
        }
        if (!tid) { coeff[d] = scale * factors[d] * partial[0]; }
        __syncthreads();
    }
    if (!active) { return; }
    __syncthreads();
    for (int i = tid; i < width; i += 256) {
        float x = float(row[i]);
        for (int d = 0; d < count; ++d) { x -= coeff[d] * basis[d * width + i]; }
        row[i] = T(x);
    }
}
} // namespace

void DirectionState::set(unsigned slot, std::span<const float> scales, cudaStream_t stream) {
    if (!plan_) { return; }
    if (scales.size() < std::size_t(plan_->adapters) ||
        slot >= scales_.bytes / sizeof(float) / plan_->adapters) {
        throw std::invalid_argument("invalid LoRA slot or scale count");
    }
    Scales payload{};
    for (int i = 0; i < plan_->adapters; ++i) { payload.values[i] = scales[i]; }
    set_scales<<<1, 32, 0, stream>>>(static_cast<float*>(scales_.p) + slot * plan_->adapters,
                                     payload, plan_->adapters);
    CUDA_CHECK(cudaGetLastError());
}

void DirectionState::project(unsigned layer, DirectionSite site, void* values, bool bf16, int rows,
                             const int* lanes, int slot, cudaStream_t stream) const {
    if (!plan_ || rows == 0) { return; }
    const auto range = plan_->layers.at(layer)[int(site)];
    if (!range.count) { return; }
    const auto launch = [&](auto* data) {
        project_rows<<<rows, 256, 0, stream>>>(
            data, plan_->width, lanes, slot, static_cast<const float*>(scales_.p), plan_->adapters,
            static_cast<const float*>(basis_.p) + range.first * plan_->width,
            static_cast<const int*>(owners_.p) + range.first,
            static_cast<const float*>(factors_.p) + range.first, range.count);
    };
    if (bf16) {
        launch(static_cast<__nv_bfloat16*>(values));
    } else {
        launch(static_cast<float*>(values));
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::models
