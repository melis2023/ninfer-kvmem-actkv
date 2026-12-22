#pragma once

// General-purpose BF16 x BF16 GEMM fallback for shapes the specialised bf16 linear path does not
// tile (for example a full-precision vocab projection kept as BF16 by a QAT checkpoint), and for
// every FP32 result. Computes out[T, N] = x[T, K] * weight[N, K]^T with an fp32 accumulation and a
// BF16 or FP32 store, matching the contiguous token-major layout of the specialised kernels. Tiling is fixed and the extents are
// runtime, so any (N, K, T) is handled without a per-shape instantiation. Up to 16 tokens over
// 16-byte rows take the GEMV form instead: one warp per output row streams the row once.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

__device__ __forceinline__ void store_result(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store_result(float* p, float v) { *p = v; }

constexpr std::int32_t kTileN         = 32;
constexpr std::int32_t kTileT         = 32;
constexpr std::int32_t kTileK         = 32;
constexpr std::int32_t kThreads       = 256;
constexpr std::int32_t kThreadCols    = kThreads / 16;      // 16
constexpr std::int32_t kRowsPerThread = kTileN / 16;        // 2
constexpr std::int32_t kColsPerThread = kTileT / kThreadCols;  // 2

template <class Out>
__global__ void bf16_general_gemm_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ weight,
                                         Out* __restrict__ out, std::int32_t N,
                                         std::int32_t K, std::int32_t T) {
    __shared__ __nv_bfloat16 ws[kTileN][kTileK + 1];
    __shared__ __nv_bfloat16 wx[kTileT][kTileK + 1];

    const std::int32_t out_row0 = static_cast<std::int32_t>(blockIdx.x) * kTileN;
    const std::int32_t token0   = static_cast<std::int32_t>(blockIdx.y) * kTileT;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);

    const std::int32_t trow = tid / kThreadCols;  // 0..15
    const std::int32_t tcol = tid % kThreadCols;  // 0..15

    float accum[kRowsPerThread][kColsPerThread] = {};

    for (std::int32_t k0 = 0; k0 < K; k0 += kTileK) {
        for (std::int32_t i = tid; i < kTileN * kTileK; i += kThreads) {
            const std::int32_t r  = i / kTileK;
            const std::int32_t c  = i % kTileK;
            const std::int32_t gr = out_row0 + r;
            const std::int32_t gc = k0 + c;
            ws[r][c + 1] = (gr < N && gc < K)
                               ? weight[static_cast<std::int64_t>(gr) * K + gc]
                               : __float2bfloat16_rn(0.0f);
        }
        for (std::int32_t i = tid; i < kTileT * kTileK; i += kThreads) {
            const std::int32_t r  = i / kTileK;
            const std::int32_t c  = i % kTileK;
            const std::int32_t gr = token0 + r;
            const std::int32_t gc = k0 + c;
            wx[r][c + 1] = (gr < T && gc < K)
                               ? x[static_cast<std::int64_t>(gr) * K + gc]
                               : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();

#pragma unroll
        for (std::int32_t rr = 0; rr < kRowsPerThread; ++rr) {
            const std::int32_t row = trow * kRowsPerThread + rr;
#pragma unroll
            for (std::int32_t cc = 0; cc < kColsPerThread; ++cc) {
                const std::int32_t col = tcol * kColsPerThread + cc;
                float sum = accum[rr][cc];
#pragma unroll
                for (std::int32_t kk = 0; kk < kTileK; ++kk) {
                    sum = fmaf(static_cast<float>(wx[col][kk + 1]),
                               static_cast<float>(ws[row][kk + 1]), sum);
                }
                accum[rr][cc] = sum;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (std::int32_t rr = 0; rr < kRowsPerThread; ++rr) {
        const std::int32_t row = out_row0 + trow * kRowsPerThread + rr;
        if (row < N) {
#pragma unroll
            for (std::int32_t cc = 0; cc < kColsPerThread; ++cc) {
                const std::int32_t col = token0 + tcol * kColsPerThread + cc;
                if (col < T) {
                    store_result(out + static_cast<std::int64_t>(col) * N + row, accum[rr][cc]);
                }
            }
        }
    }
}

// One warp per output row: the row in 16-byte vectors (K a multiple of 8), every token's sum in a
// register, FP32 accumulation and a BF16 or FP32 store. A token's sum does not depend on how many
// tokens share the launch, so every width gives each column the bits a one-token call gives it.
// Up to 16 tokens: past eight the SIMT tile took 2.8 ms a round on an RTX 5090 for a DSpine
// drafter's 15 bridge projections ([1024, 5120], [1536, 1024], [5120, 512]) at 16 columns, against
// 0.14 ms for this form at eight.
constexpr std::int32_t kGemvMaxTokens = 16;
constexpr std::int32_t kGemvWarps     = 8;

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

// Vectors of a row a lane keeps in flight: eight in the sm_89 and later images, one in the others.
// Qwen4-35B-A3B GSQ-RCO IQ2_S, one request: an RTX 4090 decoded 274.6 tok/s with eight and 273.5
// with one, an RTX 3090 182.5 and 183.4. No sm_80, Turing or Volta card has run eight.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
constexpr std::int32_t kGemvFlight = 8;
#else
constexpr std::int32_t kGemvFlight = 1;
#endif

// One warp's output row of the GEMV form: lane `lane` of the warp that owns `row`. A lane takes
// its vectors kGemvFlight at a time, the row's and then each token's all loaded before the first
// product. Each token sums the vectors in row order. Lane zero passes the sums to the output store.
template <int T, class Store>
__device__ __forceinline__ void bf16_general_gemv_row(const __nv_bfloat16* __restrict__ x,
                                                       const __nv_bfloat16* __restrict__ weight,
                                                       std::int32_t K, std::int32_t row,
                                                       std::int32_t lane, Store store) {
    const auto* w = reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(row) * K);
    const std::int32_t vectors = K / 8;
    float acc[T]               = {};
#pragma unroll 1
    for (std::int32_t first = lane; first < vectors; first += 32 * kGemvFlight) {
        uint4 wv[kGemvFlight];
#pragma unroll
        for (int i = 0; i < kGemvFlight; ++i) {
            wv[i] = first + 32 * i < vectors ? __ldg(w + first + 32 * i) : uint4{};
        }
        float wf[kGemvFlight][8];
#pragma unroll
        for (int i = 0; i < kGemvFlight; ++i) { unpack_bf16x8(wv[i], wf[i]); }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto* xt =
                reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K) + first;
            uint4 xv[kGemvFlight];
#pragma unroll
            for (int i = 0; i < kGemvFlight; ++i) {
                xv[i] = first + 32 * i < vectors ? xt[32 * i] : uint4{};
            }
#pragma unroll
            for (int i = 0; i < kGemvFlight; ++i) {
                if (first + 32 * i >= vectors) { break; }
                float xf[8];
                unpack_bf16x8(xv[i], xf);
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[t] = fmaf(wf[i][e], xf[e], acc[t]); }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], offset);
        }
    }
    if (lane == 0) { store(acc); }
}

template <int T, class Out>
__device__ __forceinline__ void store_gemv_row(Out* out, std::int32_t stride, std::int32_t row,
                                               const float (&acc)[T]) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        store_result(out + static_cast<std::int64_t>(t) * stride + row, acc[t]);
    }
}

template <int T, class Out>
__global__ void __launch_bounds__(kGemvWarps * 32)
    bf16_general_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ weight,
                             Out* __restrict__ out, std::int32_t N, std::int32_t K) {
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * kGemvWarps +
                              static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    if (row >= N) { return; }
    bf16_general_gemv_row<T>(x, weight, K, row, lane, [&](const float (&acc)[T]) {
        store_gemv_row(out, N, row, acc);
    });
}

// Product i starts at first_block[i]. Each block computes up to kGemvWarps rows with
// the same FP32 reduction as a standalone launch.
constexpr std::int32_t kGemvTogether = 4;

struct GemvProducts {
    const __nv_bfloat16* weight[kGemvTogether];
    void* out[kGemvTogether];
    bool fp32[kGemvTogether];
    std::int32_t n[kGemvTogether];
    std::int32_t out_stride[kGemvTogether];
    std::int32_t first_block[kGemvTogether];
    std::int32_t count;
};

template <int T>
__global__ void __launch_bounds__(kGemvWarps * 32)
    bf16_general_gemv_together_kernel(const __nv_bfloat16* __restrict__ x,
                                      const GemvProducts products, std::int32_t K) {
    // The block's product, its fields read at compile-time indices: an index known only at run
    // time made the kernel copy `products` to a 104-byte stack frame on every architecture.
    const auto block            = static_cast<std::int32_t>(blockIdx.x);
    const __nv_bfloat16* weight = products.weight[0];
    std::int32_t n              = products.n[0];
    std::int32_t first_block    = products.first_block[0];
#pragma unroll
    for (int i = 1; i < kGemvTogether; ++i) {
        if (i < products.count && block >= products.first_block[i]) {
            weight      = products.weight[i];
            n           = products.n[i];
            first_block = products.first_block[i];
        }
    }
    const std::int32_t row = (block - first_block) * kGemvWarps +
                             static_cast<std::int32_t>(threadIdx.x >> 5);
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x & 31);
    if (row >= n) { return; }
    bf16_general_gemv_row<T>(x, weight, K, row, lane, [&](const float (&acc)[T]) {
        // Select the destination after the reduction to shorten its register lifetime.
        void* out               = products.out[0];
        bool fp32               = products.fp32[0];
        std::int32_t out_stride = products.out_stride[0];
#pragma unroll
        for (int i = 1; i < kGemvTogether; ++i) {
            if (i < products.count && block >= products.first_block[i]) {
                out        = products.out[i];
                fp32       = products.fp32[i];
                out_stride = products.out_stride[i];
            }
        }
        if (fp32) {
            store_gemv_row(static_cast<float*>(out), out_stride, row, acc);
        } else {
            store_gemv_row(static_cast<__nv_bfloat16*>(out), out_stride, row, acc);
        }
    });
}

} // namespace ninfer::ops::detail
