#include "core/device_probe.h"
#include "core/gpu_telemetry.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace ninfer {
namespace {

enum Product { Simt, Half, Mixed, Bfloat, Integer, E4m3 };

#if __CUDA_ARCH__ >= 700
template <class Input, class Sum, int K>
__device__ float tensor_product(int rounds, float seed) {
    using namespace nvcuda::wmma;
    fragment<matrix_a, 16, 16, K, Input, row_major> a;
    fragment<matrix_b, 16, 16, K, Input, col_major> b;
    fragment<accumulator, 16, 16, K, Sum> c[4];
    fill_fragment(a, Input(seed));
    fill_fragment(b, Input(seed));
#pragma unroll
    for (int j = 0; j < 4; ++j) { fill_fragment(c[j], Sum(j)); }
    for (int i = 0; i < rounds; ++i) {
#pragma unroll
        for (auto& f : c) { mma_sync(f, a, b, f); }
    }
    float result = 0;
    // Consume every subtile. With x[0] alone ptxas can remove three of four IMMA instructions.
    for (auto& f : c) {
#pragma unroll
        for (int j = 0; j < f.num_elements; ++j) { result += float(f.x[j]); }
    }
    return result;
}
#endif

template <Product P>
__global__ void products(float* sink, int rounds, float seed) {
    float result = 0;
    if constexpr (P == Simt) {
        float a[8];
        for (int j = 0; j < 8; ++j) { a[j] = seed + j; }
        for (int i = 0; i < rounds; ++i) {
#pragma unroll
            for (float& x : a) { x = fmaf(x, seed, seed); }
        }
        for (float x : a) { result += x; }
    }
#if __CUDA_ARCH__ >= 700
    if constexpr (P == Half) { result = tensor_product<half, half, 16>(rounds, seed); }
    if constexpr (P == Mixed) { result = tensor_product<half, float, 16>(rounds, seed); }
#endif
#if __CUDA_ARCH__ >= 750
    if constexpr (P == Integer) { result = tensor_product<signed char, int, 16>(rounds, seed + 1); }
#endif
#if __CUDA_ARCH__ >= 800
    if constexpr (P == Bfloat) { result = tensor_product<__nv_bfloat16, float, 16>(rounds, seed); }
#endif
#if __CUDA_ARCH__ >= 890
    if constexpr (P == E4m3) {
        float acc[4][4]{};
        unsigned x = __float_as_uint(seed);
        for (int i = 0; i < rounds; ++i) {
#pragma unroll
            for (auto& v : acc) {
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3},{%4,%4,%4,%4},{%4,%4},{%0,%1,%2,%3};"
                             : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "r"(x));
            }
        }
        for (auto& v : acc) { result += v[0]; }
    }
#endif
    sink[blockIdx.x * blockDim.x + threadIdx.x] = result;
}

__global__ void pattern(unsigned* dst, std::size_t count) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        dst[i] = unsigned(i) * 2654435761U;
    }
}

struct Sample {
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    void *data{}, *host{};
    ~Sample() {
        if (stream) { cudaStreamDestroy(stream); }
        if (start) { cudaEventDestroy(start); }
        if (stop) { cudaEventDestroy(stop); }
        if (data) { cudaFree(data); }
        if (host) { cudaFreeHost(host); }
    }
    template <class Run>
    double rate(Run run, double work, double& spread) {
        float ms[3]{};
        if (run() != cudaSuccess) { return 0; }
        for (float& sample : ms) {
            if (cudaEventRecord(start, stream) != cudaSuccess || run() != cudaSuccess ||
                cudaEventRecord(stop, stream) != cudaSuccess ||
                cudaEventSynchronize(stop) != cudaSuccess ||
                cudaEventElapsedTime(&sample, start, stop) != cudaSuccess || !(sample > 0)) {
                return 0;
            }
        }
        std::sort(ms, ms + 3);
        spread = std::max(spread, double((ms[2] - ms[0]) / ms[1]));
        return work / ms[1];
    }
};

} // namespace

DeviceRates probe_device_rates(bool host_transfers, std::chrono::milliseconds load,
                               GpuReading* during_load) {
    DeviceRates r;
    int device = 0;
    cudaDeviceProp p{};
    cudaFuncAttributes attr{};
    std::size_t total = 0;
    Sample s;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess ||
        cudaMemGetInfo(&r.free_bytes, &total) != cudaSuccess ||
        cudaFuncGetAttributes(&attr, products<Simt>) != cudaSuccess ||
        cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&s.start) != cudaSuccess || cudaEventCreate(&s.stop) != cudaSuccess) {
        (void)cudaGetLastError();
        return r;
    }
    r.image = attr.ptxVersion;
    const int blocks = p.multiProcessorCount * 8;
    const std::size_t bytes = std::clamp<std::size_t>(p.l2CacheSize * 2ULL, 16U << 20, 128U << 20);
    if (r.free_bytes < 4 * bytes || cudaMalloc(&s.data, bytes * 2) != cudaSuccess) {
        (void)cudaGetLastError();
        return r;
    }
    pattern<<<blocks, 128, 0, s.stream>>>(static_cast<unsigned*>(s.data), bytes / 4);
    // Queue short batches on the measurement stream. Reuse its buffers and keep the last
    // batch adjacent to the first timed product. Ordinary startup does not run this loop.
    if (load.count() > 0) {
        auto* sink = static_cast<float*>(s.data);
        auto* second = static_cast<char*>(s.data) + bytes;
        if (cudaEventRecord(s.start, s.stream) != cudaSuccess) { return {}; }
        float elapsed = 0;
        do {
            for (int i = 0; i < 8; ++i) {
                products<Simt><<<blocks, 128, 0, s.stream>>>(sink, 4096, 0.125f);
                if (r.image >= 70) {
                    products<Mixed><<<blocks, 128, 0, s.stream>>>(sink, 512, 0.125f);
                }
                if (cudaGetLastError() != cudaSuccess ||
                    cudaMemcpyAsync(second, s.data, bytes, cudaMemcpyDeviceToDevice, s.stream) !=
                        cudaSuccess) { return {}; }
            }
            // Query NVML with work in flight, before waiting for this batch.
            if (during_load && (elapsed == 0 || elapsed >= 0.75 * load.count())) {
                for (const auto& g : read_gpu_telemetry()) {
                    if (g.device == device) { *during_load = g; break; }
                }
                if (elapsed > 0) { during_load = nullptr; }
            }
            if (cudaEventRecord(s.stop, s.stream) != cudaSuccess ||
                cudaEventSynchronize(s.stop) != cudaSuccess ||
                cudaEventElapsedTime(&elapsed, s.start, s.stop) != cudaSuccess) { return {}; }
        } while (elapsed < load.count());
    }
    const auto compute = [&]<Product P>() {
        constexpr int rounds = P == Simt ? 1024 : 128;
        constexpr double ops = P == Simt ? 16.0 : 4.0 * 8192 / 32;
        return s.rate([&] {
            products<P><<<blocks, 128, 0, s.stream>>>(static_cast<float*>(s.data), rounds, 0.125f);
            return cudaGetLastError();
        }, blocks * 128.0 * ops * rounds * 1e-9, r.spread);
    };
    // Discard the first burst while the GPU leaves idle clocks.
    (void)compute.operator()<Simt>();
    r.spread = 0;
    r.simt = compute.operator()<Simt>();
    if (r.image >= 70) {
        r.half = compute.operator()<Half>();
        r.mixed = compute.operator()<Mixed>();
    }
    if (r.image >= 75) { r.int8 = compute.operator()<Integer>(); }
    if (r.image >= 80) { r.bf16 = compute.operator()<Bfloat>(); }
    if (r.image >= 89) { r.fp8 = compute.operator()<E4m3>(); }
    // INT8 can straddle the transition to boost clocks even after the scalar warmup.
    // Revisit it after the other tensor products, and resolve a split with a third pass.
    if (r.image >= 75) {
        const double later = compute.operator()<Integer>();
        if (std::abs(later - r.int8) > 0.12 * std::max(later, r.int8)) {
            const double last = compute.operator()<Integer>();
            if (std::abs(last - later) > 0.12 * std::max(last, later)) { r.spread = 1; }
            r.int8 = std::clamp(last, std::min(later, r.int8), std::max(later, r.int8));
        }
    }
    const auto copy = [&](void* dst, const void* src, std::size_t n, cudaMemcpyKind kind) {
        double spread = 0;
        const double gbps = s.rate([&] { return cudaMemcpyAsync(dst, src, n, kind, s.stream); },
                                   n * 1e-6, spread);
        if (kind == cudaMemcpyDeviceToDevice) {
            r.spread = std::max(r.spread, spread);
        } else if (spread > 0.30) {
            // A congested PCIe link must not invalidate an on-device kernel decision.
            return 0.0;
        }
        return gbps;
    };
    r.d2d = copy(static_cast<char*>(s.data) + bytes, s.data, bytes, cudaMemcpyDeviceToDevice);
    constexpr std::size_t transfer = 4U << 20;
    if (host_transfers && cudaMallocHost(&s.host, transfer) == cudaSuccess) {
        r.d2h = copy(s.host, s.data, transfer, cudaMemcpyDeviceToHost);
        r.h2d = copy(s.data, s.host, transfer, cudaMemcpyHostToDevice);
    }
    (void)cudaGetLastError();
    return r;
}

} // namespace ninfer
