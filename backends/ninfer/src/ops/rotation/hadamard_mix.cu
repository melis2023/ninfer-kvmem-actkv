// ninfer::ops - the rotation of ops/rotation/hadamard_mix.h: a block of 256 threads a row.
#include "ops/rotation/hadamard_mix.cuh"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"

#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr float kLargest = 16256.0F; // 127 * 128

__device__ __forceinline__ float wide(float x) { return x; }

__device__ __forceinline__ float wide(__nv_bfloat16 x) { return __bfloat162float(x); }

// The place of value `i` of a row of k in what hadamard_mix_rows writes.
__device__ __forceinline__ int lane_place(int i, int k) {
    const int first = i & ~255;
    return first + 256 <= k ? first + (i / 4 % 8) * 32 + (i / 32 % 8) * 4 + i % 4 : i;
}

template <class R, class X>
__global__ void __launch_bounds__(mixed::kThreads)
    rotate_kernel(HadamardMix basis, const X* x, std::int64_t x_stride, float* out) {
    ninfer::pdl::arch_enter();
    __shared__ typename R::Shared v;
    const X* row = x + blockIdx.x * x_stride;
    float* to    = out + std::int64_t(blockIdx.x) * R::kK;
    R::forward(
        v, basis, int(threadIdx.x), [&](int i) { return wide(row[i]); },
        [&](int, int i, float y) { to[lane_place(i, R::kK)] = y; });
}

// The place of four values among a row's `fours` in SplitRows::planes.
__device__ __forceinline__ int split_place(int four, int fours, bool by_lanes) {
    const int own = four % 288, span = four - own;
    return by_lanes && span + 288 <= fours ? span + own % 9 * 32 + own / 9 : four;
}

template <class R, class X>
__global__ void __launch_bounds__(mixed::kThreads)
    rotate_split_kernel(HadamardMix basis, const X* x, std::int64_t x_stride, SplitRows out) {
    ninfer::pdl::arch_enter();
    __shared__ typename R::Shared v;
    __shared__ float peaks[mixed::kThreads / 32];
    const int thread = int(threadIdx.x), lane = thread % 32;
    const X* row = x + blockIdx.x * x_stride;
    float y[R::kOwn * R::kBlocks];
#pragma unroll
    for (float& value : y) { value = 0.0F; }
    R::forward(
        v, basis, thread, [&](int i) { return wide(row[i]); },
        [&](int at, int, float value) { y[at] = value; });
    float peak = 0.0F;
#pragma unroll
    for (const float value : y) { peak = fmaxf(peak, fabsf(value)); }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) { peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, d)); }
    if (lane == 0) { peaks[thread / 32] = peak; }
    __syncthreads();
#pragma unroll
    for (const float value : peaks) { peak = fmaxf(peak, value); }
    if (thread == 0) { out.scales[blockIdx.x] = peak / kLargest; }
    const float by = peak > 0.0F ? kLargest / peak : 0.0F;
    // Four consecutive values are four lanes': each writes its byte of the two words.
    auto* to = reinterpret_cast<std::int8_t*>(out.planes) + std::int64_t(blockIdx.x) * 2 * R::kK;
#pragma unroll
    for (int o = 0; o < R::kOwn; ++o) {
        const int n = thread + o * mixed::kThreads;
        if (n >= R::kB) { break; }
#pragma unroll
        for (int i = 0; i < R::kBlocks; ++i) {
            const int q = __float2int_rn(y[o * R::kBlocks + i] * by), h = (q + 64) >> 7;
            const int at    = i * R::kB + n,
                      place = split_place(at / 4, R::kK / 4, out.by_lanes) * 8 + at % 4;
            to[place]       = std::int8_t(q - 128 * h);
            to[place + 4]   = std::int8_t(h);
        }
    }
}

void check(const HadamardMix& basis, int rows) {
    if (rows < 0 || basis.signs == nullptr || !hadamard_mix_supported(basis.k, basis.blocks)) {
        throw std::invalid_argument(
            "hadamard_mix: rows of nine blocks of 128 or 256 or three of 1024");
    }
}

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

template <class X>
void rotate(const X* x, int rows, const HadamardMix& basis, float* out, cudaStream_t stream,
            std::int64_t x_stride) {
    check(basis, rows);
    if (rows == 0) { return; }
    mixed::with_row(basis, [&](auto row) {
        ninfer::pdl::launch_arch(rows, mixed::kThreads, 0, stream, rotate_kernel<decltype(row), X>,
                                 basis, x, x_stride == 0 ? basis.k : x_stride, out);
    });
    CUDA_CHECK(cudaGetLastError());
}

template <class X>
void rotate_split(const X* x, int rows, const HadamardMix& basis, const SplitRows& out,
                  cudaStream_t stream, std::int64_t x_stride) {
    check(basis, rows);
    if (rows == 0) { return; }
    mixed::with_row(basis, [&](auto row) {
        ninfer::pdl::launch_arch(rows, mixed::kThreads, 0, stream,
                                 rotate_split_kernel<decltype(row), X>, basis, x,
                                 x_stride == 0 ? basis.k : x_stride, out);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool hadamard_mix_supported(int k, int blocks) {
    return blocks == 9 ? k == 9 * 128 || k == 9 * 256 : blocks == 3 && k == 3 * 1024;
}

void hadamard_mix_rows(const float* x, int rows, const HadamardMix& basis, float* out,
                       cudaStream_t stream, std::int64_t x_stride) {
    rotate(x, rows, basis, out, stream, x_stride);
}

void hadamard_mix_rows(const __nv_bfloat16* x, int rows, const HadamardMix& basis, float* out,
                       cudaStream_t stream, std::int64_t x_stride) {
    rotate(x, rows, basis, out, stream, x_stride);
}

std::size_t split_rows_bytes(int rows, int k) {
    return aligned(std::size_t(rows) * std::size_t(k) * 2) +
           aligned(std::size_t(rows) * sizeof(float));
}

SplitRows split_rows_at(void* memory, int rows, int k, bool by_lanes) {
    auto* bytes = static_cast<std::byte*>(memory);
    return {reinterpret_cast<std::uint32_t*>(bytes),
            reinterpret_cast<float*>(bytes + aligned(std::size_t(rows) * std::size_t(k) * 2)),
            by_lanes};
}

void hadamard_mix_split(const float* x, int rows, const HadamardMix& basis, const SplitRows& out,
                        cudaStream_t stream, std::int64_t x_stride) {
    rotate_split(x, rows, basis, out, stream, x_stride);
}

void hadamard_mix_split(const __nv_bfloat16* x, int rows, const HadamardMix& basis,
                        const SplitRows& out, cudaStream_t stream, std::int64_t x_stride) {
    rotate_split(x, rows, basis, out, stream, x_stride);
}

} // namespace ninfer::ops
