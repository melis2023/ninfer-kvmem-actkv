// ninfer::ops - rotation and quantization of a few long rows (contract in orbit_long_rows.h).
#include "ops/linear/stq/orbit_long_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_multiprocessors.h"
#include "ops/linear/stq/orbit_codes.cuh"

#include <orbitquant/rpbh_cells.cuh>

#include <algorithm>
#include <bit>
#include <cmath>

namespace ninfer::ops::detail {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kValues      = 1 << orbit::cuda::kCellBits; // of a thread
constexpr int kCodeThreads = 128;
constexpr int kShortest    = 8192; // up to this length one block turns a row as fast
constexpr int kLongestPart = 4096;
constexpr int kMostRows    = 16;
constexpr int kValuesEach  = 2048; // of a multiprocessor, see rows_fit

struct Round {
    const std::int32_t* permutation; // [k]
    const std::int8_t* signs;        // [k]
    int k;
    int stages; // of a Hadamard block
    int part;   // values of a CUDA block, whole Hadamard blocks
    int parts;
    float normalization;
};

// Block [p, column]: values [p * part, (p + 1) * part) of a turned row, not normalized, and their
// largest magnitude. The grid is [parts, columns].
__global__ void turn_kernel(const __nv_bfloat16* __restrict__ x, Round r,
                            float* __restrict__ turned, float* __restrict__ peaks) {
    ninfer::pdl::arch_enter_glue();
    extern __shared__ float shared[];
    const int thread = int(threadIdx.x), lane = thread % 32, warps = int(blockDim.x) / 32;
    const int base = int(blockIdx.x) * r.part, first = base + thread * kValues;
    const std::int64_t row = std::int64_t(blockIdx.y) * r.k;
    float v[kValues]       = {};
    if (first < r.k) {
        const auto* from  = reinterpret_cast<const int4*>(r.permutation + first);
        const uint2 signs = *reinterpret_cast<const uint2*>(r.signs + first);
        const int4 low = from[0], high = from[1];
        const int at[kValues] = {low.x, low.y, low.z, low.w, high.x, high.y, high.z, high.w};
        const auto* words     = reinterpret_cast<const std::uint16_t*>(x) + row;
#pragma unroll
        for (int i = 0; i < kValues; ++i) {
            const std::uint32_t four = i < 4 ? signs.x : signs.y;
            const std::uint32_t sign = (four << (24 - i % 4 * 8)) & 0x80000000U;
            v[i]                     = __uint_as_float((std::uint32_t(words[at[i]]) << 16) ^ sign);
        }
    }
    orbit::cuda::register_transform<1>(v, shared, r.stages);
    const int shift = orbit::cuda::last_cell_shift(r.stages);
    float peak      = 0.0F;
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const int to = base + orbit::cuda::cell_index(i, shift);
        if (to < r.k) { turned[row + to] = v[i]; }
        peak = fmaxf(peak, fabsf(v[i]));
    }
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, step));
    }
    __syncthreads();
    if (lane == 0) { shared[thread / 32] = peak; }
    __syncthreads();
    if (thread != 0) { return; }
    for (int w = 1; w < warps; ++w) { peak = fmaxf(peak, shared[w]); }
    peaks[int(blockIdx.y) * r.parts + int(blockIdx.x)] = peak;
}

// The codes and the scale of every row. The grid is [blocks of kCodeThreads * 4 values, columns].
__global__ void codes_kernel(const float* __restrict__ turned, const float* __restrict__ peaks,
                             Round r, std::uint32_t* __restrict__ codes,
                             float* __restrict__ scales) {
    ninfer::pdl::arch_enter_glue();
    const int word = int(blockIdx.x) * kCodeThreads + int(threadIdx.x), row = int(blockIdx.y);
    const bool own = word < r.k / 4;
    const auto at  = std::int64_t(row) * (r.k / 4) + word;
    const float4 v = own ? reinterpret_cast<const float4*>(turned)[at] : float4{};
    float peak     = 0.0F;
    for (int p = int(threadIdx.x) % 32; p < r.parts; p += 32) {
        peak = fmaxf(peak, peaks[row * r.parts + p]);
    }
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, step));
    }
    const PeakCodes code(peak * r.normalization);
    if (word == 0) { scales[row] = code.scale; }
    if (!own) { return; }
    const auto of = [&](float value) { return code(value * r.normalization); };
    codes[at]     = __byte_perm(__byte_perm(of(v.x), of(v.y), 0x40),
                                __byte_perm(of(v.z), of(v.w), 0x40), 0x5410);
}

// Whether the parts of the rows fill the device once at most: beyond, a block a row keeps it as
// busy and reads less (RTX 4090: 19,968 values at 1, 8, 16 and 32 rows in 4.4, 5.6, 7.0 and 9.6 us
// against 9.9, 10.1, 10.1 and 9.6).
bool rows_fit(std::int32_t k, std::int32_t columns, int processors) {
    return columns <= kMostRows &&
           std::int64_t(columns) * k <= std::int64_t(processors) * kValuesEach;
}

} // namespace

std::size_t orbit_parts_bytes(std::int32_t k, std::int32_t columns) {
    if (k <= kShortest) { return 0; }
    const std::int32_t most = std::min(columns, kMostRows);
    // The turned rows and the largest value of every part.
    return std::size_t(most) * (std::size_t(k) + std::size_t(k) / 1024 + 1) * sizeof(float);
}

bool orbit_quantize_parts(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t k,
                          std::int32_t columns, void* workspace, std::int8_t* codes, float* scales,
                          cudaStream_t stream) {
    // A thread reads its cell's places and signs as vectors.
    const auto aligned = [](const void* p, std::size_t to) {
        return reinterpret_cast<std::uintptr_t>(p) % to == 0;
    };
    if (workspace == nullptr || k <= kShortest || basis.levels != 0 || basis.block > kLongestPart ||
        k % kValues != 0 || !aligned(basis.permutation, 16) || !aligned(basis.signs, 8) ||
        !rows_fit(k, columns, current_device_multiprocessors(1))) {
        return false;
    }
    const std::int64_t round = std::int64_t(basis.rounds - 1) * k;
    // Short parts leave no multiprocessor waiting, longer ones take fewer blocks for more rows.
    const int part  = std::max(basis.block, columns > 2 ? 2048 : 1024);
    const int parts = (k + part - 1) / part, threads = part / kValues;
    const Round r{basis.permutation + round,
                  basis.signs + round,
                  k,
                  std::countr_zero(unsigned(basis.block)),
                  part,
                  parts,
                  static_cast<float>(1.0 / std::sqrt(double(basis.block)))};
    auto* turned = static_cast<float*>(workspace);
    auto* peaks  = turned + std::int64_t(columns) * k;
    pdl::launch_arch(dim3(unsigned(parts), unsigned(columns)), unsigned(threads),
                     std::size_t(part) * sizeof(float), stream, turn_kernel, x, r, turned, peaks);
    pdl::launch_arch(dim3(unsigned((k / 4 + kCodeThreads - 1) / kCodeThreads), unsigned(columns)),
                     unsigned(kCodeThreads), 0, stream, codes_kernel, turned, peaks, r,
                     reinterpret_cast<std::uint32_t*>(codes), scales);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ninfer::ops::detail
