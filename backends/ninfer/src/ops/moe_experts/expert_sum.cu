#include "ops/moe_experts/expert_sum.h"

#include "core/device_launch.h"
#include "ops/common/fixed_point.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kValues  = 4;   // rows a thread
constexpr int kThreads = 128; // block (512 rows of one token)

// The planes of a prompt call are larger than the caches: a token's rows are read once, and its
// sum is written once.
template <int Top, bool Scaled, bool Shared, SumTo To>
__global__ void __launch_bounds__(kThreads)
    expert_sum_kernel(const float* __restrict__ products, const float* __restrict__ weights,
                      const std::int32_t* __restrict__ ids, const float* __restrict__ scales,
                      const float* __restrict__ shared, const float* __restrict__ shared_weights,
                      int per_token, int rows, void* __restrict__ out) {
    const int blocks = (rows + kValues * kThreads - 1) / (kValues * kThreads); // a token
    const int t = blockIdx.x / blocks, r = kValues * (blockIdx.x % blocks * kThreads + threadIdx.x);
    if (r >= rows) { return; }
    const int top                   = Top != 0 ? Top : per_token;
    const std::int64_t first        = std::int64_t(t) * top;
    const std::int64_t at           = std::int64_t(t) * rows + r;
    unsigned long long sum[kValues] = {};
    const auto add                  = [&](const float* source, float scale, float weight) {
        const float4 v              = *reinterpret_cast<const float4*>(source);
        const float values[kValues] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int x = 0; x < kValues; ++x) {
            const float value = Scaled ? values[x] * scale : values[x];
            sum[x] += static_cast<unsigned long long>(fixed_product(value, weight));
        }
    };
    for (int j = 0; j < top; ++j) {
        const int id = ids[first + j];
        if (id < 0) { continue; }
        add(products + (first + j) * rows + r, Scaled ? scales[3 * id + 2] : 1.0f,
            weights[first + j]);
    }
    if constexpr (Shared) { add(shared + at, 1.0f, shared_weights[t]); }
    if constexpr (To == SumTo::Values) {
        float y[kValues];
#pragma unroll
        for (int x = 0; x < kValues; ++x) {
            y[x] = static_cast<float>(static_cast<double>(static_cast<long long>(sum[x])) *
                                      (1.0 / 4294967296.0));
        }
        *reinterpret_cast<float4*>(static_cast<float*>(out) + at) =
            make_float4(y[0], y[1], y[2], y[3]);
    } else {
        auto* const fixed = static_cast<unsigned long long*>(out) + at;
#pragma unroll
        for (int x = 0; x < kValues; ++x) {
            fixed[x] = To == SumTo::AddFixed ? fixed[x] + sum[x] : sum[x];
        }
    }
}

template <int Top, bool Scaled, bool Shared, SumTo To>
void launch(const ExpertSum& sum, cudaStream_t stream) {
    // One dimension: a span of a lone request holds more tokens than the others count.
    const unsigned grid =
        unsigned((sum.rows + kValues * kThreads - 1) / (kValues * kThreads)) * unsigned(sum.tokens);
    expert_sum_kernel<Top, Scaled, Shared, To><<<grid, kThreads, 0, stream>>>(
        sum.products, sum.weights, sum.ids, sum.scales, sum.shared, sum.shared_weights,
        sum.per_token, sum.rows, sum.out);
    CUDA_CHECK(cudaGetLastError());
}

template <int Top, bool Scaled, bool Shared>
void with_output(const ExpertSum& sum, cudaStream_t stream) {
    switch (sum.to) {
    case SumTo::Values:
        return launch<Top, Scaled, Shared, SumTo::Values>(sum, stream);
    case SumTo::Fixed:
        return launch<Top, Scaled, Shared, SumTo::Fixed>(sum, stream);
    case SumTo::AddFixed:
        return launch<Top, Scaled, Shared, SumTo::AddFixed>(sum, stream);
    }
}

template <int Top, bool Scaled>
void with_shared(const ExpertSum& sum, cudaStream_t stream) {
    if (sum.shared != nullptr) {
        with_output<Top, Scaled, true>(sum, stream);
    } else {
        with_output<Top, Scaled, false>(sum, stream);
    }
}

} // namespace

void launch_expert_sum(const ExpertSum& sum, cudaStream_t stream) {
    if (sum.rows % kValues != 0 || sum.tokens <= 0 || sum.per_token <= 0) {
        throw std::invalid_argument("expert sum: unsupported shape");
    }
    if (sum.scales != nullptr) { return with_shared<0, true>(sum, stream); }
    switch (sum.per_token) { // the models' experts a token
    case 8:
        return with_shared<8, false>(sum, stream);
    case 10:
        return with_shared<10, false>(sum, stream);
    default:
        return with_shared<0, false>(sum, stream);
    }
}

} // namespace ninfer::ops::detail
