#include "ops/hyper_connection/coded_bf16.cuh"

#include "core/arena.h"
#include "core/device_launch.h"
#include "core/pdl_arch.cuh"

#include <cuda_fp16.h>

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kStreams = 4;
// Hidden rows one up CTA takes.
constexpr int kUpRows = 8;

template <int Hidden>
struct Geometry {
    static constexpr int kHidden      = Hidden;
    static constexpr int kLowrank     = Hidden / 8;
    static constexpr int kWidth       = kStreams * Hidden;
    static constexpr int kBlock       = coded_bf16_block(kLowrank);
    static constexpr int kBytes       = coded_bf16_bytes(kBlock);
    static constexpr int kDownRowSize = kWidth / kBlock * kBytes;
    // A down CTA holds kDownRows rows, which share each activation load, 32 inputs a thread.
    static constexpr int kDownRows    = Hidden <= 2560 ? 4 : 2;
    static constexpr int kDownThreads = kWidth / 32;
    // An up CTA holds a warp's worth of gate rows (kUpRows of every stream), 64 inputs a thread.
    static constexpr int kUpParts   = kLowrank / 64;
    static constexpr int kUpThreads = kStreams * kUpRows * kUpParts;
    static_assert(kWidth % kBlock == 0 && kLowrank % kBlock == 0 && kBlock % 64 == 0);
    static_assert(kDownThreads % 32 == 0 && kDownThreads <= 1024);
};

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float bf16_float(unsigned bits) { return __uint_as_float(bits << 16); }

__device__ __forceinline__ void coded_values(unsigned low0, unsigned low1, unsigned codes,
                                             unsigned base4, float (&out)[8]) {
    const uint4 words = coded_words(low0, low1, codes, base4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = bf16_float(coded_word(words, i) & 0xffffu);
        out[2 * i + 1] = __uint_as_float(coded_word(words, i) & 0xffff0000u);
    }
}

// A value below the block's range: the value itself and what its code stands for, which the
// products added with the rest of the block.
struct Fix {
    int index      = -1; // in the block; none
    float value    = 0.0f;
    float replaced = 0.0f;
};

template <int Block>
__device__ __forceinline__ Fix read_fix(const std::uint8_t* block, const uint4& tail, int k) {
    Fix fix;
    if (k >= coded_exceptions(tail)) { return fix; }
    const unsigned record = coded_exception(tail, k);
    fix.index             = record & 511u;
    const int e           = fix.index & 7;
    const unsigned code   = block[Block + (fix.index >> 3) * 4 + (e & 3)] >> (e & 4);
    const unsigned rest   = block[fix.index] | (code & 8u) << 12;
    fix.value             = bf16_float(rest | (record >> 9) << 8);
    fix.replaced          = bf16_float(rest | (tail.x & 0xffu) << 8);
    return fix;
}

__device__ __forceinline__ float fixed(const Fix& fix, float x, float sum) {
    return fmaf(-fix.replaced, x, fmaf(fix.value, x, sum));
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&out)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

// One block per G::kDownRows rows of [down; inject], a thread 32 consecutive inputs of every one.
// The weights arrive ahead of the wait for the normalized stack (core/pdl_arch.cuh).
template <class G, int T>
__global__ void __launch_bounds__(G::kDownThreads)
    coded_down_kernel(const float* __restrict__ normalized, const std::uint8_t* __restrict__ down,
                      const std::uint8_t* __restrict__ inject, int rows, float* __restrict__ low,
                      float* __restrict__ inject_weights) {
    constexpr int kRows = G::kDownRows, kWarps = G::kDownThreads / 32, kParts = G::kBlock / 32;
    __shared__ float partial[kWarps][kRows][T];
    const int row0  = static_cast<int>(blockIdx.x) * kRows;
    const int block = threadIdx.x / kParts, part = threadIdx.x % kParts;
    uint4 bytes[kRows][2], codes[kRows];
    unsigned base4[kRows];
    Fix fix[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int row = min(row0 + r, rows - 1);
        const std::uint8_t* p =
            (row < G::kLowrank
                 ? down + static_cast<std::int64_t>(row) * G::kDownRowSize
                 : inject + static_cast<std::int64_t>(row - G::kLowrank) * G::kDownRowSize) +
            block * G::kBytes;
        bytes[r][0]      = ninfer::pdl::arch_load_weights(p + 32 * part);
        bytes[r][1]      = ninfer::pdl::arch_load_weights(p + 32 * part + 16);
        codes[r]         = ninfer::pdl::arch_load_weights(p + G::kBlock + 16 * part);
        const uint4 tail = ninfer::pdl::arch_load_weights(p + G::kBlock / 2 * 3);
        base4[r]         = coded_base4(tail);
        // Fewer exceptions than a block has threads.
        fix[r] = read_fix<G::kBlock>(p, tail, part);
    }
    ninfer::pdl::arch_wait_release();
    const float* const xn = ninfer::pdl::arch_coherent(normalized);
    float acc[kRows][T]   = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v[kRows][8];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const uint4& b = bytes[r][i >> 1];
            coded_values(coded_word(b, (i & 1) * 2), coded_word(b, (i & 1) * 2 + 1),
                         coded_word(codes[r], i), base4[r], v[r]);
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float x[8];
            load_f32x8(xn + static_cast<std::int64_t>(j) * G::kWidth + 32 * threadIdx.x + 8 * i, x);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[r][j] = fmaf(v[r][e], x[e], acc[r][j]); }
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        if (fix[r].index >= 0) {
            const float* const x = xn + block * G::kBlock + fix[r].index;
#pragma unroll
            for (int j = 0; j < T; ++j) {
                acc[r][j] = fixed(fix[r], x[static_cast<std::int64_t>(j) * G::kWidth], acc[r][j]);
            }
        }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float sum = acc[r][j];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) { partial[warp][r][j] = sum; }
        }
    }
    __syncthreads();
    if (threadIdx.x >= kRows * T) { return; }
    const int r = threadIdx.x / T, t = threadIdx.x % T;
    const int row = row0 + r;
    if (row >= rows) { return; }
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { v += partial[w][r][t]; }
    v /= kStreams;
    if (row < G::kLowrank) {
        low[static_cast<std::int64_t>(t) * G::kLowrank + row] = v * sigmoid_f(v);
    } else {
        inject_weights[static_cast<std::int64_t>(t) * kStreams + row - G::kLowrank] =
            2.0f * sigmoid_f(v);
    }
}

// One block per eight consecutive hidden indices: their gate rows of every stream, a thread 64
// consecutive inputs of a row, then mixed[d] = (1/n) sum_c sigmoid(gate_c) xn[c, d].
template <class G, int T>
__global__ void __launch_bounds__(G::kUpThreads)
    coded_up_kernel(const float* __restrict__ normalized, const float* __restrict__ low,
                    const std::uint8_t* __restrict__ up, __nv_bfloat16* __restrict__ mixed) {
    constexpr int kParts = G::kUpParts, kSubs = G::kBlock / 64, kFixes = (7 + kSubs - 1) / kSubs;
    __shared__ float gates[kStreams][kUpRows][T][kParts];
    __shared__ __align__(16) float staged[T][G::kLowrank];
    const int c = threadIdx.x / (kUpRows * kParts), r = threadIdx.x / kParts % kUpRows;
    const int part = threadIdx.x % kParts, block = part / kSubs, sub = part % kSubs;
    const int d0 = static_cast<int>(blockIdx.x) * kUpRows;
    const std::uint8_t* p =
        up +
        (static_cast<std::int64_t>(c * G::kHidden + d0 + r) * (G::kLowrank / G::kBlock) + block) *
            G::kBytes;
    uint4 bytes[4], codes[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bytes[i] = ninfer::pdl::arch_load_weights(p + 64 * sub + 16 * i);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        codes[i] = ninfer::pdl::arch_load_weights(p + G::kBlock + 32 * sub + 16 * i);
    }
    const uint4 tail     = ninfer::pdl::arch_load_weights(p + G::kBlock / 2 * 3);
    const unsigned base4 = coded_base4(tail);
    Fix fix[kFixes];
#pragma unroll
    for (int i = 0; i < kFixes; ++i) { fix[i] = read_fix<G::kBlock>(p, tail, sub + kSubs * i); }
    ninfer::pdl::arch_wait_release();
    normalized = ninfer::pdl::arch_coherent(normalized);
    low        = ninfer::pdl::arch_coherent(low);
    for (int i = threadIdx.x; i < T * G::kLowrank / 4; i += G::kUpThreads) {
        reinterpret_cast<float4*>(&staged[0][0])[i] = reinterpret_cast<const float4*>(low)[i];
    }
    __syncthreads();
    float acc[T] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v[8];
        coded_values(coded_word(bytes[i >> 1], (i & 1) * 2),
                     coded_word(bytes[i >> 1], (i & 1) * 2 + 1), coded_word(codes[i >> 2], i & 3),
                     base4, v);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float x[8];
            load_f32x8(&staged[j][64 * part + 8 * i], x);
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[j] = fmaf(v[e], x[e], acc[j]); }
        }
    }
#pragma unroll
    for (int i = 0; i < kFixes; ++i) {
        if (fix[i].index < 0) { continue; }
#pragma unroll
        for (int j = 0; j < T; ++j) {
            acc[j] = fixed(fix[i], staged[j][block * G::kBlock + fix[i].index], acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) { gates[c][r][j][part] = acc[j]; }
    __syncthreads();
    if (threadIdx.x >= kUpRows * T) { return; }
    const int d = threadIdx.x / T, t = threadIdx.x % T;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float gate = 0.0f;
#pragma unroll
        for (int q = 0; q < kParts; ++q) { gate += gates[s][d][t][q]; }
        sum += sigmoid_f(gate) *
               normalized[static_cast<std::int64_t>(t) * G::kWidth + s * G::kHidden + d0 + d];
    }
    mixed[static_cast<std::int64_t>(t) * G::kHidden + d0 + d] = __float2bfloat16_rn(sum / kStreams);
}

// A thread per 32 consecutive values.
template <int Block>
__global__ void __launch_bounds__(256)
    coded_decode_kernel(const unsigned char* __restrict__ coded, __nv_bfloat16* __restrict__ out,
                        std::int64_t runs) {
    const std::int64_t run = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (run < runs) { CodedRun<Block>::load(coded, run).store(out + run * 32); }
}

template <class F>
void with_geometry(int hidden, F&& f) {
    switch (hidden) {
    case 2048:
        return f(Geometry<2048>{});
    case 2560:
        return f(Geometry<2560>{});
    case 5120:
        return f(Geometry<5120>{});
    default:
        throw std::invalid_argument("hyper_connection: hidden must be 2048, 2560 or 5120");
    }
}

template <class F>
void with_tokens(int tokens, F&& f) {
    switch (tokens) {
    case 1:
        return f(std::integral_constant<int, 1>{});
    case 2:
        return f(std::integral_constant<int, 2>{});
    case 3:
        return f(std::integral_constant<int, 3>{});
    case 4:
        return f(std::integral_constant<int, 4>{});
    case 5:
        return f(std::integral_constant<int, 5>{});
    case 6:
        return f(std::integral_constant<int, 6>{});
    case 7:
        return f(std::integral_constant<int, 7>{});
    case 8:
        return f(std::integral_constant<int, 8>{});
    default:
        throw std::invalid_argument("hyper_connection: the narrow read takes 1 to 8 tokens");
    }
}

} // namespace

void launch_coded_down(int hidden, int tokens, const float* normalized, const void* down,
                       const void* inject, int rows, float* low, float* inject_out,
                       cudaStream_t stream) {
    with_geometry(hidden, [&](auto g) {
        with_tokens(tokens, [&](auto t) {
            using G = decltype(g);
            ninfer::pdl::launch_arch(
                dim3((rows + G::kDownRows - 1) / G::kDownRows), dim3(G::kDownThreads), 0, stream,
                coded_down_kernel<G, decltype(t)::value>, normalized,
                static_cast<const std::uint8_t*>(down), static_cast<const std::uint8_t*>(inject),
                rows, low, inject_out);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_coded_up(int hidden, int tokens, const float* normalized, const float* low,
                     const void* up, __nv_bfloat16* mixed, cudaStream_t stream) {
    with_geometry(hidden, [&](auto g) {
        with_tokens(tokens, [&](auto t) {
            using G = decltype(g);
            ninfer::pdl::launch_arch(dim3(G::kHidden / kUpRows), dim3(G::kUpThreads), 0, stream,
                                     coded_up_kernel<G, decltype(t)::value>, normalized, low,
                                     static_cast<const std::uint8_t*>(up), mixed);
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_coded_decode(int block, const void* coded, std::int64_t values, __nv_bfloat16* out,
                         cudaStream_t stream) {
    const std::int64_t runs = values / 32;
    const auto grid         = static_cast<unsigned>((runs + 255) / 256);
    const auto* bytes       = static_cast<const std::uint8_t*>(coded);
    if (block == 256) {
        coded_decode_kernel<256><<<grid, 256, 0, stream>>>(bytes, out, runs);
    } else if (block == 320) {
        coded_decode_kernel<320><<<grid, 256, 0, stream>>>(bytes, out, runs);
    } else {
        throw std::invalid_argument("hyper_connection: 12-bit BF16 blocks hold 256 or 320 values");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
