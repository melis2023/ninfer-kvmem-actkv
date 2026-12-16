#pragma once

// An optional zero-workspace BF16 product for projection callers that already take cuBLAS.
#include "device_route_lookup.h"
#include "device_tier.h"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace ninfer::ops::detail::bf16_lt {

struct Plan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t x{}, w{}, y{};
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;

    ~Plan() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    Plan(cublasLtHandle_t handle, int m, int n, int k, int ld, cudaDataType_t out) {
        const cublasOperation_t trans = CUBLAS_OP_T;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                          sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&y, out, n, m, ld) != CUBLAS_STATUS_SUCCESS) {
            return;
        }

        cublasLtMatmulPreference_t preference{};
        if (cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS) { return; }
        const auto configure = [&](auto attribute, auto value) {
            return cublasLtMatmulPreferenceSetAttribute(preference, attribute, &value,
                                                        sizeof(value)) == CUBLAS_STATUS_SUCCESS;
        };
        cublasLtMatmulHeuristicResult_t candidate{};
        int count = 0;
        valid = configure(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, std::uint64_t{0}) &&
                configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, std::uint32_t{16}) &&
                configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, std::uint32_t{16}) &&
                configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, std::uint32_t{16}) &&
                configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, std::uint32_t{16}) &&
                configure(CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                          std::uint32_t{CUBLASLT_REDUCTION_SCHEME_NONE}) &&
                cublasLtMatmulAlgoGetHeuristic(handle, desc, w, x, y, y, preference, 1, &candidate,
                                              &count) == CUBLAS_STATUS_SUCCESS &&
                count == 1 && candidate.state == CUBLAS_STATUS_SUCCESS &&
                candidate.workspaceSize == 0;
        cublasLtMatmulPreferenceDestroy(preference);
        if (valid) { algo = candidate.algo; }
    }

    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;
};

struct Device {
    cublasLtHandle_t handle{};
    using Key = std::tuple<int, int, int, int, int>;
    std::map<Key, std::unique_ptr<Plan>> plans;

    Device() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { handle = nullptr; }
    }

    ~Device() {
        plans.clear();
        if (handle) cublasLtDestroy(handle);
    }

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

// Pick a plan on an eager call. A capture can reuse an existing zero-workspace plan. One host
// cache per thread keeps devices and concurrent callers independent.
inline bool try_projection(const void* x, const void* w, void* y, int m, int n, int k, int ld,
                           cudaDataType_t out, cudaStream_t stream) {
    if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0 || k % 8 != 0 || ld < n ||
        (out != CUDA_R_16BF && out != CUDA_R_32F) || ld % (out == CUDA_R_16BF ? 8 : 4) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
         reinterpret_cast<std::uintptr_t>(y)) % 16 != 0) {
        return false;
    }
    char key_name[96];
    std::snprintf(key_name, sizeof(key_name), "bf16_projection/%s/%dx%d/%d",
                  out == CUDA_R_16BF ? "bf16" : "fp32", n, k, ld);
    if (device_route_schedule(key_name, m) != "lt") { return false; }
    const auto tier = current_device_tier();
    if (tier != DeviceTier::Ampere && tier != DeviceTier::Blackwell) { return false; }
    cudaStreamCaptureStatus capture{};
    int ordinal{};
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        cudaGetDevice(&ordinal) != cudaSuccess) {
        return false;
    }
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    static thread_local std::map<int, std::unique_ptr<Device>> devices;
    auto device = devices.find(ordinal);
    if (device == devices.end()) {
        if (capturing) { return false; }
        device = devices.emplace(ordinal, std::make_unique<Device>()).first;
    }
    const auto& d = device->second;
    if (!d->handle) { return false; }
    Device::Key key{m, n, k, ld, int(out)};
    auto found = d->plans.find(key);
    if (found == d->plans.end()) {
        if (capturing || d->plans.size() >= 128) { return false; }
        found = d->plans.emplace(key, std::make_unique<Plan>(d->handle, m, n, k, ld, out)).first;
    }
    const auto& p = *found->second;
    if (!p.valid) return false;
    const float one = 1.f, zero = 0.f;
    auto status = cublasLtMatmul(d->handle, p.desc, &one, w, p.w, x, p.x, &zero, y, p.y, y, p.y,
                                 &p.algo, nullptr, 0, stream);
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE)
        return false;
    throw std::runtime_error("bf16 projection: cuBLASLt launch failed");
}
} // namespace ninfer::ops::detail::bf16_lt
