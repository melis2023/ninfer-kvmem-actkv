// quantize_moe_glu_activation (ops/linear/gguf/matrix_activation.cuh) against the two passes it
// replaces: a kernel that writes the BF16 middle plane, then quantize_moe_matrix_activation over
// it. The activation's bytes must be equal for every schedule (D4, DS4, D2S6, Volta's FP16 plane on
// a device that runs sm_70 code, and NVFP4's 4-bit activations on one that runs the 120a code),
// widths with and without a padded 256-value step, and columns of extreme and non-finite values.

#include "ops/common/silu.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/matrix_activation.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gguf = ninfer::ops::gguf;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

// silu(g) * u of [gate; up] FP32 rows, rounded to BF16.
struct Swiglu {
    const float* gu;
    int width;

    __device__ __forceinline__ float one(float g, float u) const {
        return __bfloat162float(__float2bfloat16(ninfer::ops::portable_silu(g) * u));
    }
    __device__ __forceinline__ float4 operator()(int p, int i0) const {
        const float* row = gu + std::int64_t(p) * 2 * width;
        const float4 g   = *reinterpret_cast<const float4*>(row + i0);
        const float4 u   = *reinterpret_cast<const float4*>(row + width + i0);
        return make_float4(one(g.x, u.x), one(g.y, u.y), one(g.z, u.z), one(g.w, u.w));
    }
};

__global__ void middle_kernel(Swiglu act, int pairs, __nv_bfloat16* out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::int64_t(pairs) * act.width) { return; }
    const int p = int(i / act.width), r = int(i % act.width);
    const float* row = act.gu + std::int64_t(p) * 2 * act.width;
    out[i]           = __float2bfloat16(ninfer::ops::portable_silu(row[r]) * row[act.width + r]);
}

template <class T>
T* device(std::size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return p;
}

int run_case(gguf::GgmlType type, const char* name, int width, int pairs, int experts,
             std::uint32_t seed, bool extremes) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<float> gu(std::size_t(pairs) * 2 * width);
    for (float& v : gu) { v = normal(rng); }
    if (extremes) {
        // A column past F16's range, one with an infinity and one with a NaN, and zeros.
        for (int r = 0; r < 2 * width; ++r) { gu[std::size_t(1) * 2 * width + r] *= 4.0e4f; }
        gu[std::size_t(2) * 2 * width + 5]         = INFINITY;
        gu[std::size_t(3) * 2 * width + width + 7] = NAN;
        for (int r = 0; r < 2 * width; ++r) { gu[std::size_t(4) * 2 * width + r] = 0.0f; }
    }
    std::vector<std::int32_t> ids(pairs);
    std::uniform_int_distribution<int> pick(0, experts - 1);
    for (auto& id : ids) { id = pick(rng); }

    float* d_gu         = device<float>(gu.size());
    std::int32_t* d_ids = device<std::int32_t>(ids.size());
    auto* d_middle      = device<__nv_bfloat16>(std::size_t(pairs) * width);
    const std::size_t routing_bytes = gguf::moe_routing_bytes(experts, pairs);
    auto* d_routing                 = device<std::uint8_t>(routing_bytes);
    const std::size_t bytes         = gguf::moe_matrix_activation_bytes(width, pairs);
    const auto plan                 = gguf::moe_matrix_activation(type, width, true);
    auto* d_two  = device<std::uint8_t>(bytes);
    auto* d_one  = device<std::uint8_t>(bytes);
    check(cudaMemcpy(d_gu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "copy gu");
    check(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "copy ids");
    check(cudaMemset(d_two, 0xA5, bytes), "memset");
    check(cudaMemset(d_one, 0xA5, bytes), "memset");

    const gguf::MoeRouting routing = gguf::moe_sort_routes(d_ids, pairs, experts, d_routing, nullptr);
    const Swiglu act{d_gu, width};
    const std::int64_t n = std::int64_t(pairs) * width;
    middle_kernel<<<unsigned((n + 255) / 256), 256>>>(act, pairs, d_middle);
    check(cudaGetLastError(), "middle kernel");
    gguf::quantize_moe_matrix_activation(plan, d_middle, routing, pairs, 1, d_two, nullptr);
    gguf::quantize_moe_glu_activation(plan, routing, pairs, act, d_one, nullptr);
    check(cudaDeviceSynchronize(), "sync");

    std::vector<std::uint8_t> two(bytes), one(bytes);
    check(cudaMemcpy(two.data(), d_two, bytes, cudaMemcpyDeviceToHost), "copy two");
    check(cudaMemcpy(one.data(), d_one, bytes, cudaMemcpyDeviceToHost), "copy one");
    std::size_t differ = 0, first = bytes;
    for (std::size_t i = 0; i < bytes; ++i) {
        if (two[i] != one[i]) {
            if (differ == 0) { first = i; }
            ++differ;
        }
    }
    std::printf("%s %-7s layout=%d sm70=%d fp4=%d width=%d pairs=%d%s: %zu of %zu bytes differ%s\n",
                differ == 0 ? "ok  " : "FAIL", name, plan.layout, int(plan.sm70), int(plan.fp4),
                width, pairs, extremes ? " extremes" : "", differ, bytes,
                differ == 0 ? "" : (" (first at " + std::to_string(first) + ")").c_str());
    cudaFree(d_gu);
    cudaFree(d_ids);
    cudaFree(d_middle);
    cudaFree(d_routing);
    cudaFree(d_two);
    cudaFree(d_one);
    return differ == 0 ? 0 : 1;
}

} // namespace

int main() {
    struct Type {
        gguf::GgmlType type;
        const char* name;
    };
    // One type of each schedule: Q8_0 D4, Q4_K DS4, Q2_K D2S6.
    const Type types[] = {{gguf::GgmlType::Q8_0, "q8_0"},     {gguf::GgmlType::Q4_K, "q4_k"},
                          {gguf::GgmlType::Q2_K, "q2_k"},     {gguf::GgmlType::Q6_K, "q6_k"},
                          {gguf::GgmlType::IQ4_XS, "iq4_xs"}, {gguf::GgmlType::NVFP4, "nvfp4"}};
    int failures = 0;
    try {
        for (const Type& t : types) {
            // Inkling 2's, Gemma 4 26B's and DeepSeek's widths, and a width of one 32-value block
            // past a 256-value step.
            for (const int width : {1152, 704, 2048, 288}) {
                failures += run_case(t.type, t.name, width, 517, 128, 1234u + width, false);
            }
            failures += run_case(t.type, t.name, 704, 64, 8, 99u, true);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
