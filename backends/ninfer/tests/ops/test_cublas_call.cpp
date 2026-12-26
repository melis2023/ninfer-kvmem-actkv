// Two threads with streams of their own on one device, as two Engines or two ranks of one card run.
//
// They share the device's cuBLAS handle, and a handle has one stream. A thread that set its stream
// and then launched could have the other one's stream under its product. Here one thread rewrites
// its input behind a long fill and multiplies it, while the other opens calls on an idle stream
// without a pause: a product that slips onto that stream runs at once and reads the input of the
// round before, as 918 of 2,000 did on an RTX 3090 without the lock.

#include "core/device_buffer.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ops/common/cublas_call.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;

class Stream {
public:
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

int fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    return 1;
}

// A call keeps the handle on its stream until it ends, and leaves none of its modes to the next.
int exclusive_call() {
    const Stream mine, other;
    int failures = 0;
    std::atomic<bool> taken{false};
    std::thread second;
    {
        const ops::detail::CublasCall call(
            mine, {.scalars = CUBLAS_POINTER_MODE_DEVICE, .math = CUBLAS_PEDANTIC_MATH});
        second = std::thread([&] {
            const ops::detail::CublasCall late(other);
            taken = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (taken) { failures += fail("a second call took the handle under the first one"); }
        cudaStream_t stream = nullptr;
        cublasGetStream(call.handle(), &stream);
        if (stream != mine) { failures += fail("the handle left the call's stream"); }
    }
    second.join();
    const ops::detail::CublasCall call(mine);
    cublasPointerMode_t scalars = CUBLAS_POINTER_MODE_DEVICE;
    cublasMath_t math           = CUBLAS_PEDANTIC_MATH;
    cublasGetPointerMode(call.handle(), &scalars);
    cublasGetMathMode(call.handle(), &math);
    if (scalars != CUBLAS_POINTER_MODE_HOST || math != CUBLAS_DEFAULT_MATH) {
        failures += fail("a call left its modes to the next one");
    }
    return failures;
}

constexpr int kRounds = 400;

// The rounds whose product was not that of the input written just before it.
int multiply_behind_fills() {
    constexpr std::int32_t rows = 256, inputs = 1024, tokens = 128; // a width that takes cuBLAS
    const Stream stream;
    direct_bf16_weight::HostWeight ones;
    ones.n = rows;
    ones.k = inputs;
    ones.bits.assign(std::size_t(rows) * inputs, f32_to_bf16(1.0F));
    const direct_bf16_weight::DeviceWeight weight(std::move(ones));
    const std::size_t count = std::size_t(inputs) * tokens;
    std::array<DeviceBuffer, 2> values{DeviceBuffer(count * 2), DeviceBuffer(count * 2)};
    for (int i = 0; i < 2; ++i) {
        const std::vector<std::uint16_t> bits(count, f32_to_bf16(float(i + 1)));
        values[i].copy_from_host(bits.data(), count * 2);
    }
    std::vector<float> got(std::size_t(rows) * tokens);
    DeviceBuffer x(count * 2), y(got.size() * sizeof(float)), work(std::size_t(64) << 20);
    x.fill(0);
    const Tensor input(x.p, DType::BF16, {inputs, tokens});
    Tensor output(y.p, DType::FP32, {rows, tokens});
    int wrong = 0;
    for (int round = 0; round < kRounds; ++round) {
        const int which = round % 2;
        cuda_check(cudaMemsetAsync(work.p, round & 0xff, work.bytes, stream), "work");
        cuda_check(cudaMemcpyAsync(x.p, values[which].p, x.bytes, cudaMemcpyDeviceToDevice, stream),
                   "input");
        ops::linear(input, weight.view(), output, stream);
        cuda_check(cudaDeviceSynchronize(), "product");
        y.copy_to_host(got.data(), y.bytes);
        const float expected = float(inputs * (which + 1));
        wrong += std::any_of(got.begin(), got.end(), [&](float v) { return v != expected; });
    }
    return wrong;
}

int concurrent_products() {
    std::atomic<bool> stop{false};
    std::string error;
    std::thread other([&] {
        try {
            const Stream stream;
            while (!stop) { const ops::detail::CublasCall call(stream); }
        } catch (const std::exception& e) { error = e.what(); }
    });
    int wrong = 0;
    try {
        wrong = multiply_behind_fills();
    } catch (...) {
        stop = true;
        other.join();
        throw;
    }
    stop = true;
    other.join();
    if (!error.empty()) { return fail(error); }
    if (wrong == 0) { return 0; }
    return fail(std::to_string(wrong) + " of " + std::to_string(kRounds) +
                " products read the input of the round before");
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = concurrent_products() + exclusive_call();
        if (failures == 0) { std::cout << "cuBLAS calls of two threads: OK\n"; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
