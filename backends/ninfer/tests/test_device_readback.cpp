// DeviceReadback (core/device_readback.h): what its pieces and host copies carry arrives whole and
// in place, with more pieces under way than the ring holds, after work that is still queued on the
// stream, and a failed issue leaves the reader usable.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_readback.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> noise(std::size_t bytes, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::vector<std::uint8_t> out(bytes);
    for (std::uint8_t& byte : out) { byte = static_cast<std::uint8_t>(random()); }
    return out;
}

void reads(ninfer::DeviceContext& context) {
    constexpr std::size_t kPiece             = 1U << 20U;
    constexpr std::size_t kBytes             = 41 * kPiece + 4'321;
    const std::vector<std::uint8_t> expected = noise(kBytes, 1), host = noise(kBytes, 2);
    ninfer::DeviceBuffer source(kBytes), memory(kBytes);
    source.copy_from_host(expected.data(), kBytes);

    for (const std::uint64_t total : {std::uint64_t{kBytes}, std::uint64_t{1} << 40U}) {
        const std::string name = total == kBytes ? "one thread" : "every thread";
        memory.fill(0);
        // The readback's copies wait for this one in the stream.
        CUDA_CHECK(
            cudaMemcpyAsync(memory.p, source.p, kBytes, cudaMemcpyDeviceToDevice, context.stream));
        std::vector<std::uint8_t> from_device(kBytes + 1), from_host(kBytes + 1);
        ninfer::DeviceReadback readback(context, context.stream, kPiece, total);
        for (std::size_t at = 0; at < kBytes;) {
            // Full pieces and short ones.
            const std::size_t count = std::min(at % 3 == 0 ? kPiece : kPiece / 3 + 1, kBytes - at);
            readback.read(from_device.data() + at, count, [&](std::byte* staging) {
                CUDA_CHECK(cudaMemcpyAsync(staging, static_cast<const std::byte*>(memory.p) + at,
                                           count, cudaMemcpyDeviceToHost, context.stream));
            });
            readback.copy(from_host.data() + at, host.data() + at, count);
            at += count;
        }
        readback.finish();
        check(std::equal(expected.begin(), expected.end(), from_device.begin()) &&
                  from_device.back() == 0,
              name + ": device bytes");
        check(std::equal(host.begin(), host.end(), from_host.begin()) && from_host.back() == 0,
              name + ": host bytes");

        bool threw = false;
        try {
            readback.read(from_device.data(), 1,
                          [](std::byte*) { throw std::runtime_error("no"); });
        } catch (const std::runtime_error&) { threw = true; }
        check(threw, name + ": a failed issue reaches the caller");
        readback.finish();
        threw = false;
        try {
            readback.read(from_device.data(), kPiece + 1, [](std::byte*) {});
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, name + ": more than a piece is refused");
    }
}

} // namespace

int main() {
    try {
        int devices             = 0;
        const cudaError_t count = cudaGetDeviceCount(&devices);
        if (ninfer::test::cuda_unavailable(count) || (count == cudaSuccess && devices == 0)) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        ninfer::DeviceContext context(0);
        reads(context);
    } catch (const std::exception& error) {
        std::cerr << "device readback test: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "device readback: pieces, host copies and failures ok\n";
    return 0;
}
