// ninfer::ops - RPBH rounds with long Hadamard blocks (contract in orbit_long_block.h).
#include "ops/linear/stq/orbit_long_block.h"

#include "core/device_launch.h"
#include "ops/linear/stq/orbit_hadamard.cuh"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads            = 256;
constexpr int kPart               = kOrbitLongPart;
constexpr std::size_t kPartShared = kPart * sizeof(float); // of the 48 KiB every device has

struct Round {
    const __nv_bfloat16* x;          // [columns][k]
    const std::int32_t* permutation; // [k]
    const std::int8_t* signs;        // [k]
    int k;
    int parts;  // of a Hadamard block
    float unit; // 1 / sqrt(block)
};

// Leaves values [part * kPart, (part + 1) * kPart) of a turned column in `values`, without `unit`.
__device__ __forceinline__ void turn_part(const Round& r, int column, int part, float* values) {
    const int row = part % r.parts, first = (part - row) * kPart;
    const __nv_bfloat16* x = r.x + std::int64_t(column) * r.k;
    for (int i = int(threadIdx.x); i < kPart; i += kThreads) {
        float sum = 0.0F;
        for (int from = 0; from < r.parts; ++from) {
            const int at      = first + from * kPart + i;
            const float value = __bfloat162float(x[r.permutation[at]]) * float(r.signs[at]);
            sum += (__popc(unsigned(row & from)) & 1) != 0 ? -value : value;
        }
        values[i] = sum;
    }
    hadamard_blocks(values, kPart, kPart);
}

// The grid of the part kernels is [columns, k / kPart].
__global__ void rotate_kernel(Round r, __nv_bfloat16* out) {
    extern __shared__ float values[];
    turn_part(r, int(blockIdx.x), int(blockIdx.y), values);
    out += std::int64_t(blockIdx.x) * r.k + int(blockIdx.y) * kPart;
    for (int i = int(threadIdx.x); i < kPart; i += kThreads) {
        out[i] = __float2bfloat16(values[i] * r.unit);
    }
}

// The largest magnitude of every column, in memory that starts as zeros: positive floats have the
// order of their bits.
__global__ void peak_kernel(Round r, float* peaks) {
    extern __shared__ float values[];
    turn_part(r, int(blockIdx.x), int(blockIdx.y), values);
    float peak = 0.0F;
    for (int i = int(threadIdx.x); i < kPart; i += kThreads) {
        peak = fmaxf(peak, fabsf(values[i] * r.unit));
    }
    for (int step = 16; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, step));
    }
    if (threadIdx.x % 32 == 0) {
        atomicMax(reinterpret_cast<unsigned*>(peaks) + blockIdx.x, __float_as_uint(peak));
    }
}

__global__ void peak_scale_kernel(float* scales, int columns) {
    const int column = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (column < columns) { scales[column] = fmaxf(scales[column], 1e-12F) / 127.0F; }
}

// The norm of every column, which a rotation keeps. A block adds a whole column, in one order.
__global__ void norm_kernel(Round r, float* norms) {
    __shared__ float sums[kThreads / 32];
    const __nv_bfloat16* x = r.x + std::int64_t(blockIdx.x) * r.k;
    float squares          = 0.0F;
    for (int i = int(threadIdx.x); i < r.k; i += kThreads) {
        const float value = __bfloat162float(x[i]);
        squares           = fmaf(value, value, squares);
    }
    for (int step = 16; step > 0; step /= 2) {
        squares += __shfl_xor_sync(0xFFFFFFFFU, squares, step);
    }
    if (threadIdx.x % 32 == 0) { sums[threadIdx.x / 32] = squares; }
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    float sum = 0.0F;
    for (const float part : sums) { sum += part; }
    norms[blockIdx.x] = sqrtf(sum);
}

__global__ void codes_kernel(Round r, const float* boundaries, const std::int8_t* cells, int levels,
                             float eps, const float* scales, std::uint32_t* out) {
    extern __shared__ float values[];
    turn_part(r, int(blockIdx.x), int(blockIdx.y), values);
    const float scale = scales[blockIdx.x], norm = r.unit / (scale + eps);
    out += (std::int64_t(blockIdx.x) * r.k + int(blockIdx.y) * kPart) / 4;
    for (int word = int(threadIdx.x); word < kPart / 4; word += kThreads) {
        std::uint32_t four = 0;
        for (int i = 0; i < 4; ++i) {
            const float value = values[word * 4 + i];
            int code;
            if (levels > 0) {
                int first = 0, last = levels - 1; // the cell: boundaries below the value
                while (first < last) {
                    const int middle = (first + last) / 2;
                    if (value * norm > boundaries[middle]) {
                        first = middle + 1;
                    } else {
                        last = middle;
                    }
                }
                code = cells[first];
            } else {
                code = int(fminf(fmaxf(rintf(value * r.unit / scale), -127.0F), 127.0F));
            }
            four |= std::uint32_t(code & 255) << (8 * i);
        }
        out[word] = four;
    }
}

Round round_of(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t round, std::int32_t k,
               std::int32_t columns) {
    if (x == nullptr || basis.permutation == nullptr || basis.signs == nullptr || round < 0 ||
        round >= basis.rounds || columns <= 0 || basis.block < kPart ||
        (basis.block & (basis.block - 1)) != 0 || k <= 0 || k % basis.block != 0) {
        throw std::invalid_argument(
            "RPBH round: a long block is a power of two from 8,192 on that divides the columns");
    }
    return {x,
            basis.permutation + std::int64_t(round) * k,
            basis.signs + std::int64_t(round) * k,
            k,
            basis.block / kPart,
            static_cast<float>(1.0 / std::sqrt(double(basis.block)))};
}

dim3 parts_of(std::int32_t k, std::int32_t columns) {
    return dim3(unsigned(columns), unsigned(k / kPart));
}

} // namespace

void orbit_rotate_long(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t round,
                       std::int32_t k, std::int32_t columns, __nv_bfloat16* out,
                       cudaStream_t stream) {
    const Round r = round_of(x, basis, round, k, columns);
    if (out == nullptr || out == x) {
        throw std::invalid_argument("RPBH round: a long block needs an output of its own");
    }
    rotate_kernel<<<parts_of(k, columns), kThreads, kPartShared, stream>>>(r, out);
    CUDA_CHECK(cudaGetLastError());
}

void orbit_quantize_long(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t k,
                         std::int32_t columns, std::int8_t* codes, float* scales,
                         cudaStream_t stream) {
    const Round r = round_of(x, basis, basis.rounds - 1, k, columns);
    if (codes == nullptr || scales == nullptr ||
        (basis.levels > 0 && (basis.boundaries == nullptr || basis.codes == nullptr))) {
        throw std::invalid_argument("RPBH round: codes need their scales and their codebook");
    }
    if (basis.levels > 0) {
        norm_kernel<<<unsigned(columns), kThreads, 0, stream>>>(r, scales);
    } else {
        CUDA_CHECK(cudaMemsetAsync(scales, 0, std::size_t(columns) * sizeof(float), stream));
        peak_kernel<<<parts_of(k, columns), kThreads, kPartShared, stream>>>(r, scales);
        peak_scale_kernel<<<unsigned((columns + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
            scales, columns);
    }
    codes_kernel<<<parts_of(k, columns), kThreads, kPartShared, stream>>>(
        r, basis.boundaries, basis.codes, basis.levels, basis.eps, scales,
        reinterpret_cast<std::uint32_t*>(codes));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
