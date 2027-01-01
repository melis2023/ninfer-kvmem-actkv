#pragma once

// cuBLAS on one caller's stream. A process keeps one cuBLAS handle a device, which every Engine on
// the device shares, and a handle runs its products on the stream it was last given. Engines launch
// from threads of their own, so a CublasCall keeps the handle, and with it the stream, to itself
// until it goes out of scope. Let one live over the launches it serves and no longer, and open no
// second one for the same device meanwhile.

#include "../../core/device_buffer.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

// What a product depends on besides its arguments. Every CublasCall sets all of it.
struct CublasModes {
    cublasPointerMode_t scalars = CUBLAS_POINTER_MODE_HOST;
    cublasMath_t math           = CUBLAS_DEFAULT_MATH;
};

class CublasCall {
public:
    // Throws where cuBLAS cannot start: DeviceMemoryExhausted where its handle lacks memory.
    explicit CublasCall(cudaStream_t stream, CublasModes modes = {})
        : CublasCall(shared(), stream, modes, true) {}

    // False instead of an exception where cuBLAS cannot start: for a caller with kernels of its
    // own. Such callers ask once: the memory that a handle lacked does not come back mid-run.
    CublasCall(cudaStream_t stream, const std::nothrow_t&, CublasModes modes = {})
        : CublasCall(shared(), stream, modes, false) {}

    CublasCall(const CublasCall&)            = delete;
    CublasCall& operator=(const CublasCall&) = delete;

    // Whether cuBLAS runs on the current device, which this call starts if need be.
    [[nodiscard]] static bool starts() { return bool(CublasCall(nullptr, std::nothrow)); }

    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] cublasHandle_t handle() const noexcept { return handle_; }

private:
    struct Device {
        std::mutex mutex;
        cublasHandle_t handle = nullptr;
        bool given_up         = false;
    };

    [[noreturn]] static void fail(const char* what, const char* reason) {
        throw std::runtime_error(std::string("cuBLAS: ") + what + " failed (" + reason + ")");
    }
    static void check(cublasStatus_t status, const char* what) {
        if (status != CUBLAS_STATUS_SUCCESS) { fail(what, cublasGetStatusString(status)); }
    }
    static void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) { fail(what, cudaGetErrorString(status)); }
    }

    static Device& shared() {
        static std::array<Device, 16> devices;
        int device = 0;
        check(cudaGetDevice(&device), "cudaGetDevice");
        if (device < 0 || device >= int(devices.size())) { fail("a handle", "device out of range"); }
        return devices[device];
    }

    CublasCall(Device& device, cudaStream_t stream, CublasModes modes, bool required)
        : lock_(device.mutex) {
        if (device.handle == nullptr && (required || !device.given_up)) { start(device, required); }
        if (device.handle == nullptr) { return; }
        check(cublasSetStream(device.handle, stream), "cublasSetStream");
        check(cublasSetPointerMode(device.handle, modes.scalars), "cublasSetPointerMode");
        check(cublasSetMathMode(device.handle, modes.math), "cublasSetMathMode");
        handle_ = device.handle;
    }

    // The first product may come inside a stream capture. The handle allocates its workspace as it
    // is created, which the capture's global mode forbids, so this thread relaxes the mode for the
    // call. Captured products do not use that workspace: cublasSetStream returns the handle to its
    // default pool, from which each of them takes memory nodes of its own in the graph, at most
    // 32 MiB a device together.
    static void start(Device& device, bool required) {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        check(cudaThreadExchangeStreamCaptureMode(&mode), "cudaThreadExchangeStreamCaptureMode");
        const cublasStatus_t created = cublasCreate(&device.handle);
        check(cudaThreadExchangeStreamCaptureMode(&mode), "cudaThreadExchangeStreamCaptureMode");
        if (created == CUBLAS_STATUS_SUCCESS) { return; }
        device.handle = nullptr;
        if (required && created == CUBLAS_STATUS_ALLOC_FAILED) {
            (void)cudaGetLastError();
            device.given_up = false; // a caller with less in memory may try again
            throw DeviceMemoryExhausted(
                std::string("cuBLAS: no device memory left for its handle (cublasCreate: ") +
                cublasGetStatusString(created) + "); lower --max-context or --max-concurrency");
        }
        if (required) { check(created, "cublasCreate"); }
        device.given_up = true;
        std::fprintf(stderr,
                     "ninfer: cublasCreate failed (%s); wide products fall back to slower kernels - "
                     "a smaller CUBLAS_WORKSPACE_CONFIG or more free VRAM would restore cuBLAS\n",
                     cublasGetStatusString(created));
    }

    std::unique_lock<std::mutex> lock_;
    cublasHandle_t handle_ = nullptr;
};

} // namespace ninfer::ops::detail
