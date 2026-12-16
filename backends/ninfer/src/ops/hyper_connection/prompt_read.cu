// The stack-side launches of a prompt-wide hyper-connection read (contract in prompt_read.h).
//
// The normalization: block (stream, group of tokens), a thread per four (eight past 4,096) hidden
// values. It decodes the four inject rows' weights of its values once into registers and takes the
// group's tokens one after another: write the block output into the stack, reduce the mean square,
// store the normalized values in BF16, and sum the inject rows' products from the registers.
//
// The mix: block (16 hidden indices, span of tokens) of four warps. The 64 up rows of those
// indices, 16 per stream, stay in shared memory for the whole span, while the low-rank activations
// pass through it in tiles of 64 tokens, a slice of the rank at a time. Warp w takes 16 tokens of a
// tile and accumulates all four streams' gates of its 16 x 16 outputs in registers, so the gates
// meet the stack's values there. The normalized values are recomputed from the stack and its
// scales.
//
// The down product of a narrow call: block (32 rows, 256 of their inputs, 64 tokens), described at
// its kernel.
#include "ops/hyper_connection/prompt_read.h"

#include "core/device_launch.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/hyper_connection/coded_bf16.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kStreams = 4;

using Format = HyperConnectionMatrix::Format;

template <int Hidden>
struct Shape {
    static constexpr int kRank    = Hidden / 8;
    static constexpr int kCoded   = coded_bf16_block(kRank);
    static constexpr int kValues  = Hidden <= 4096 ? 4 : 8; // a thread's hidden values
    static constexpr int kThreads = Hidden / kValues;
    static constexpr int kWarps   = kThreads / 32;
    static_assert(kThreads % 32 == 0 && kThreads <= 1024);
};

__device__ __forceinline__ float sigmoid_of(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float over_warp(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

// The sums of v[0 .. 3] over the warp, v[r] on lane r.
__device__ __forceinline__ float four_over_warp(const float (&v)[4], int lane) {
    // Lanes 2 apart trade halves, then lanes 1 apart: lane l keeps the sum of v[l & 3].
    const bool high = lane & 2;
    float a         = high ? v[2] : v[0];
    float b         = high ? v[3] : v[1];
    a += __shfl_xor_sync(0xffffffffu, high ? v[0] : v[2], 2);
    b += __shfl_xor_sync(0xffffffffu, high ? v[1] : v[3], 2);
    float s = lane & 1 ? b : a;
    s += __shfl_xor_sync(0xffffffffu, lane & 1 ? a : b, 1);
#pragma unroll
    for (int offset = 4; offset < 32; offset <<= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, offset);
    }
    return s;
}

constexpr int kQ8Bytes = 34;

// A ggml Q8_0 block, a binary16 scale and 32 codes in 34 bytes, read whole into registers: run
// `run` of 32 values of a matrix.
struct Q8Run {
    unsigned codes[8];
    float d;

    __device__ __forceinline__ static Q8Run load(const unsigned char* matrix, std::int64_t run) {
        const auto* words = reinterpret_cast<const unsigned short*>(matrix + run * kQ8Bytes);
        Q8Run out;
        out.d = __half2float(__ushort_as_half(words[0]));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out.codes[i] = words[1 + 2 * i] | unsigned(words[2 + 2 * i]) << 16;
        }
        return out;
    }

    // The values rounded to BF16.
    __device__ __forceinline__ void store(void* at) const {
        auto* out = reinterpret_cast<__nv_bfloat162*>(at);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned pair = codes[i / 2] >> (i % 2 * 16);
            out[i] =
                __floats2bfloat162_rn(d * static_cast<float>(static_cast<signed char>(pair)),
                                      d * static_cast<float>(static_cast<signed char>(pair >> 8)));
        }
    }
};

// 32 consecutive values of a matrix whose blocks a kernel decodes into shared memory.
template <int Hidden, Format F>
using Run = std::conditional_t<F == Format::Q8_0, Q8Run, CodedRun<Shape<Hidden>::kCoded>>;

// ------------------------------------------------------------------ the normalization

constexpr int kNormTokens = 8;

enum class Inject { None, Bf16, Q8, Coded };

template <int Hidden, bool Write, class Y, Inject Rows>
__global__ void __launch_bounds__(Shape<Hidden>::kThreads)
    hc_prompt_norm_kernel(float* __restrict__ stack, const Y* __restrict__ y, const float* previous,
                          DirectWeight norm, float eps, float offset,
                          const unsigned char* __restrict__ inject, int tokens,
                          __nv_bfloat16* __restrict__ normalized, float* __restrict__ scales,
                          float* __restrict__ parts) {
    using S                = Shape<Hidden>;
    constexpr int kVectors = S::kValues / 4;
    __shared__ float squares[2][S::kWarps];
    __shared__ float products[Rows == Inject::None ? 1 : kNormTokens][S::kWarps][kStreams];
    const int c = blockIdx.x, t0 = blockIdx.y * kNormTokens;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    float gain[S::kValues];
    float w[kStreams][S::kValues];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int at = c * Hidden + 4 * (threadIdx.x + v * S::kThreads);
#pragma unroll
        for (int i = 0; i < 4; ++i) { gain[4 * v + i] = offset + norm[at + i]; }
        if constexpr (Rows != Inject::None) {
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                if constexpr (Rows == Inject::Q8) {
                    // ggml's Q8_0: a binary16 scale and 32 codes in 34 bytes.
                    constexpr std::int64_t kRowBytes = std::int64_t(kStreams) * Hidden / 32 * 34;
                    const auto* block                = reinterpret_cast<const unsigned short*>(
                        inject + r * kRowBytes + std::int64_t(at / 32) * 34);
                    const float d      = __half2float(__ushort_as_half(block[0]));
                    const unsigned q01 = block[1 + at % 32 / 2], q23 = block[2 + at % 32 / 2];
                    w[r][4 * v]     = d * static_cast<float>(static_cast<signed char>(q01));
                    w[r][4 * v + 1] = d * static_cast<float>(static_cast<signed char>(q01 >> 8));
                    w[r][4 * v + 2] = d * static_cast<float>(static_cast<signed char>(q23));
                    w[r][4 * v + 3] = d * static_cast<float>(static_cast<signed char>(q23 >> 8));
                } else if constexpr (Rows == Inject::Coded) {
                    constexpr std::int64_t kRowBytes =
                        std::int64_t(kStreams) * Hidden / S::kCoded * kCodedBytes<S::kCoded>;
                    float four[4];
                    coded_four<S::kCoded>(inject + r * kRowBytes, at, four);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { w[r][4 * v + i] = four[i]; }
                } else {
                    const auto* p = reinterpret_cast<const __nv_bfloat162*>(
                        reinterpret_cast<const __nv_bfloat16*>(inject) +
                        std::int64_t(r) * kStreams * Hidden + at);
                    const float2 lo = __bfloat1622float2(p[0]), hi = __bfloat1622float2(p[1]);
                    w[r][4 * v] = lo.x, w[r][4 * v + 1] = lo.y;
                    w[r][4 * v + 2] = hi.x, w[r][4 * v + 3] = hi.y;
                }
            }
        }
    }

    const int count = min(kNormTokens, tokens - t0);
    for (int j = 0; j < count; ++j) {
        const std::int64_t t    = t0 + j;
        const std::int64_t base = (t * kStreams + c) * Hidden;
        float x[S::kValues];
        float local = 0.0f;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int at  = threadIdx.x + v * S::kThreads;
            auto* const p = reinterpret_cast<float4*>(stack + base) + at;
            float4 s      = *p;
            if constexpr (Write) {
                const float weight = previous[t * kStreams + c];
                if constexpr (sizeof(Y) == 4) {
                    const float4 add = reinterpret_cast<const float4*>(y + t * Hidden)[at];
                    s.x = fmaf(add.x, weight, s.x), s.y = fmaf(add.y, weight, s.y);
                    s.z = fmaf(add.z, weight, s.z), s.w = fmaf(add.w, weight, s.w);
                } else {
                    const auto* add =
                        reinterpret_cast<const __nv_bfloat162*>(y + t * Hidden) + 2 * at;
                    const float2 lo = __bfloat1622float2(add[0]), hi = __bfloat1622float2(add[1]);
                    s.x = fmaf(lo.x, weight, s.x), s.y = fmaf(lo.y, weight, s.y);
                    s.z = fmaf(hi.x, weight, s.z), s.w = fmaf(hi.y, weight, s.w);
                }
                *p = s;
            }
            x[4 * v] = s.x, x[4 * v + 1] = s.y, x[4 * v + 2] = s.z, x[4 * v + 3] = s.w;
            // hc_norm_kernel's order, with its first product rounded on its own.
            float sum = __fmul_rn(s.y, s.y);
            sum       = fmaf(s.x, s.x, sum);
            sum       = fmaf(s.z, s.z, sum);
            local += fmaf(s.w, s.w, sum);
        }
        const float square = over_warp(local);
        if (lane == 0) { squares[j & 1][warp] = square; }
        __syncthreads();
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < S::kWarps; ++k) { sum += squares[j & 1][k]; }
        const float scale = rsqrtf(sum / Hidden + eps);
        if (threadIdx.x == 0) { scales[t * kStreams + c] = scale; }
        float v4[kStreams] = {};
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
#pragma unroll
            for (int i = 4 * v; i < 4 * v + 4; ++i) {
                x[i] = x[i] * scale * gain[i];
                if constexpr (Rows != Inject::None) {
#pragma unroll
                    for (int r = 0; r < kStreams; ++r) { v4[r] = fmaf(w[r][i], x[i], v4[r]); }
                }
            }
            auto* const out = reinterpret_cast<__nv_bfloat162*>(normalized + base) +
                              2 * (threadIdx.x + v * S::kThreads);
            out[0] = __floats2bfloat162_rn(x[4 * v], x[4 * v + 1]);
            out[1] = __floats2bfloat162_rn(x[4 * v + 2], x[4 * v + 3]);
        }
        if constexpr (Rows != Inject::None) {
            const float product = four_over_warp(v4, lane);
            if (lane < kStreams) { products[j][warp][lane] = product; }
        }
    }
    if constexpr (Rows != Inject::None) {
        __syncthreads();
        if (threadIdx.x >= count * kStreams) { return; }
        const int j = threadIdx.x / kStreams, r = threadIdx.x % kStreams;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < S::kWarps; ++k) { sum += products[j][k][r]; }
        parts[(std::int64_t(t0 + j) * kStreams + r) * kStreams + c] = sum;
    }
}

// out[r] = 2 sigmoid(sum over the streams' parts of row r / 4).
__global__ void __launch_bounds__(256)
    hc_prompt_inject_kernel(const float4* __restrict__ parts, float* __restrict__ out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const float4 p = parts[i];
    out[i]         = 2.0f * sigmoid_of((((p.x + p.y) + p.z) + p.w) / kStreams);
}

// ------------------------------------------------------------------ the down product

// Block (32 rows, 256 of their inputs, 64 tokens): every weight and activation is in flight at
// once. Its partial sums go to `partial` [rank, tokens, inputs / 256]; the activation adds them in
// order.
constexpr int kDownRows = 32;
constexpr int kDownK    = 256;
constexpr int kDownTile = 64;

constexpr int kDownStride = kDownK * 2 + 16;

constexpr int down_bytes(int tokens) { return (kDownRows + tokens) * kDownStride; }

// The activations: warp pair w >> 1 takes 16 tokens, its two warps 16 rows each.
template <int Hidden, Format F>
__global__ void __launch_bounds__(256)
    hc_prompt_down_kernel(const void* __restrict__ down, const __nv_bfloat16* __restrict__ xn,
                          float* __restrict__ partial, int tokens) {
    constexpr int kRank  = Shape<Hidden>::kRank;
    constexpr int kWidth = kStreams * Hidden;
    extern __shared__ __align__(16) unsigned char down_shared[];
    auto* const rows = down_shared;
    auto* const cols = down_shared + kDownRows * kDownStride;
    const int r0 = blockIdx.x * kDownRows, k0 = blockIdx.y * kDownK, t0 = blockIdx.z * kDownTile;
    const int count = min(kDownTile, tokens - t0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int threads = blockDim.x;

    for (int p = threadIdx.x; p < count * (kDownK / 8); p += threads) {
        const int t = p / (kDownK / 8), piece = p % (kDownK / 8);
        cp_async<16, Cache::cg>(cols + t * kDownStride + piece * 16,
                                xn + std::int64_t(t0 + t) * kWidth + k0 + piece * 8);
    }
    if constexpr (F != Format::BF16) {
        constexpr int kRuns    = kDownK / 32;
        const auto* const from = static_cast<const unsigned char*>(down);
        // 256 runs of 32 values: one to four a thread.
        Run<Hidden, F> runs[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int p = threadIdx.x + n * threads;
            if (p < kDownRows * kRuns) {
                runs[n] = Run<Hidden, F>::load(from, std::int64_t(r0 + p / kRuns) * (kWidth / 32) +
                                                         k0 / 32 + p % kRuns);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int p = threadIdx.x + n * threads;
            if (p < kDownRows * kRuns) {
                runs[n].store(rows + p / kRuns * kDownStride + p % kRuns * 64);
            }
        }
    } else {
        for (int p = threadIdx.x; p < kDownRows * (kDownK / 8); p += threads) {
            const int r = p / (kDownK / 8), piece = p % (kDownK / 8);
            cp_async<16, Cache::cg>(rows + r * kDownStride + piece * 16,
                                    static_cast<const __nv_bfloat16*>(down) +
                                        std::int64_t(r0 + r) * kWidth + k0 + piece * 8);
        }
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    const unsigned a =
        smem_addr(rows + ((warp & 1) * 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * kDownStride +
                  (lane >> 4) * 16);
    const unsigned b =
        smem_addr(cols + ((warp >> 1) * 16 + (lane >> 4) * 8 + (lane & 7)) * kDownStride +
                  (lane >> 3 & 1) * 16);
    float acc[2][4] = {};
#pragma unroll 4
    for (int k = 0; k < kDownK; k += 16) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, a + 2 * k);
        ldmatrix_x4(b0, b1, b2, b3, b + 2 * k);
        mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
        mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
    }
    float* const out = partial + std::int64_t(blockIdx.y) * kRank * tokens;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int t = (warp >> 1) * 16 + 8 * n + 2 * (lane & 3) + j;
            if (t >= count) { continue; }
            float* const row =
                out + std::int64_t(t0 + t) * kRank + r0 + (warp & 1) * 16 + (lane >> 2);
            row[0] = acc[n][j];
            row[8] = acc[n][2 + j];
        }
    }
}

// low = v sigmoid(v) of the mean v over the streams of the row's partial sums, in BF16.
__global__ void __launch_bounds__(256)
    hc_prompt_low_kernel(const float* __restrict__ partial, __nv_bfloat16* __restrict__ low,
                         int values, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) { return; }
    float sum = 0.0f;
    for (int p = 0; p < parts; p += 4) {
        float v[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) { v[n] = partial[std::int64_t(p + n) * values + i]; }
        sum += ((v[0] + v[1]) + v[2]) + v[3];
    }
    const float v = sum / kStreams;
    low[i]        = __float2bfloat16_rn(v * sigmoid_of(v));
}

// ------------------------------------------------------------------ the up product and the mix

constexpr int kMixWarps   = 4;
constexpr int kMixThreads = kMixWarps * 32;
constexpr int kMixHidden  = 16;             // hidden indices of a block
constexpr int kMixTile    = kMixWarps * 16; // tokens
constexpr int kMixSpan    = 4 * kMixTile;

template <int Hidden, int Slice>
struct MixShared {
    static constexpr int kUpStride  = Shape<Hidden>::kRank * 2 + 16; // ldmatrix's rows on distinct
    static constexpr int kLowStride = Slice * 2 + 16;                // banks
    static constexpr int kUp        = 0;
    static constexpr int kLow       = kStreams * kMixHidden * kUpStride;
    static constexpr int kStage     = kMixTile * kLowStride;
    static constexpr int kBytes     = kLow + 2 * kStage;
};

template <int Hidden, int Slice, Format F>
__global__ void __launch_bounds__(kMixThreads)
    hc_prompt_mix_kernel(const float* __restrict__ stack, const float* __restrict__ scales,
                         DirectWeight norm, float offset, const void* __restrict__ up,
                         const __nv_bfloat16* __restrict__ low, __nv_bfloat16* __restrict__ mixed,
                         int tokens) {
    using M               = MixShared<Hidden, Slice>;
    constexpr int kRank   = Shape<Hidden>::kRank;
    constexpr int kSlices = kRank / Slice;
    static_assert(kRank % Slice == 0 && Slice % 16 == 0);
    extern __shared__ __align__(16) unsigned char mix_shared[];
    auto* const up_rows  = mix_shared + M::kUp;
    auto* const low_rows = mix_shared + M::kLow;
    const int d0 = blockIdx.x * kMixHidden, t0 = blockIdx.y * kMixSpan;
    const int t1   = min(t0 + kMixSpan, tokens);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int steps = (t1 - t0 + kMixTile - 1) / kMixTile * kSlices;

    if constexpr (F != Format::BF16) {
        constexpr int kRuns    = kRank / 32; // of a row, 32 values each
        constexpr int kTurn    = kRank <= 320 ? kStreams * kMixHidden * kRuns / kMixThreads : 5;
        const auto* const rows = static_cast<const unsigned char*>(up);
        for (int p = threadIdx.x; p < kStreams * kMixHidden * kRuns; p += kTurn * kMixThreads) {
            Run<Hidden, F> runs[kTurn];
#pragma unroll
            for (int n = 0; n < kTurn; ++n) {
                const int row = (p + n * kMixThreads) / kRuns;
                runs[n]       = Run<Hidden, F>::load(
                    rows, std::int64_t(row / kMixHidden * Hidden + d0 + row % kMixHidden) * kRuns +
                              (p + n * kMixThreads) % kRuns);
            }
#pragma unroll
            for (int n = 0; n < kTurn; ++n) {
                const int at = p + n * kMixThreads;
                runs[n].store(up_rows + at / kRuns * M::kUpStride + at % kRuns * 64);
            }
        }
    } else {
        constexpr int kPieces = kRank / 8;
#pragma unroll 4
        for (int p = threadIdx.x; p < kStreams * kMixHidden * kPieces; p += kMixThreads) {
            const int row = p / kPieces, piece = p % kPieces;
            const std::int64_t source =
                std::int64_t(row / kMixHidden * Hidden + d0 + row % kMixHidden) * kRank + piece * 8;
            cp_async<16, Cache::cg>(up_rows + row * M::kUpStride + piece * 16,
                                    static_cast<const __nv_bfloat16*>(up) + source);
        }
    }
    // Step s takes slice s % kSlices of tile s / kSlices, from buffer s & 1.
    const auto stage = [&](int s) {
        constexpr int kPieces = Slice / 8;
        const int tile = s / kSlices, slice = s % kSlices;
        unsigned char* const rows = low_rows + (s & 1) * M::kStage;
#pragma unroll
        for (int p = threadIdx.x; p < kMixTile * kPieces; p += kMixThreads) {
            const int row = p / kPieces, piece = p % kPieces;
            const int t = t0 + tile * kMixTile + row;
            if (t >= t1) { break; }
            cp_async<16, Cache::cg>(rows + row * M::kLowStride + piece * 16,
                                    low + std::int64_t(t) * kRank + slice * Slice + piece * 8);
        }
        cp_commit();
    };
    stage(0);
    float gain[kStreams][2]; // of indices g and g + 8
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        gain[c][0] = offset + norm[c * Hidden + d0 + g];
        gain[c][1] = offset + norm[c * Hidden + d0 + g + 8];
    }
    const unsigned up_address =
        smem_addr(up_rows + ((lane >> 3 & 1) * 8 + (lane & 7)) * M::kUpStride + (lane >> 4) * 16);
    const unsigned low_address =
        smem_addr(low_rows + (16 * warp + (lane >> 4) * 8 + (lane & 7)) * M::kLowStride +
                  (lane >> 3 & 1) * 16);

    float acc[kStreams][2][4];
    float x[kStreams][2][4]; // the stack's values of acc's outputs
    float4 scale[2][2];      // of tokens 2 tq and 2 tq + 1 of eight
    for (int s = 0; s < steps; ++s) {
        const int tile = s / kSlices, slice = s % kSlices;
        cp_wait<0>();
        __syncthreads(); // step s has landed, and every warp has read step s - 1
        if (s + 1 < steps) { stage(s + 1); }
        if (t0 + tile * kMixTile + 16 * warp >= t1) { continue; }
        if (slice == 0) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const std::int64_t t = t0 + tile * kMixTile + 16 * warp + 8 * n + 2 * tq + j;
                    const bool real      = t < t1;
                    if (real) { scale[n][j] = reinterpret_cast<const float4*>(scales)[t]; }
#pragma unroll
                    for (int c = 0; c < kStreams; ++c) {
                        const float* const row = stack + (t * kStreams + c) * Hidden + d0 + g;
                        acc[c][n][j] = acc[c][n][2 + j] = 0.0f;
                        if (real) {
                            x[c][n][j]     = row[0];
                            x[c][n][2 + j] = row[8];
                        }
                    }
                }
            }
        }
        const unsigned low_stage = low_address + (s & 1) * M::kStage;
        const unsigned up_slice  = up_address + slice * Slice * 2;
#pragma unroll
        for (int k = 0; k < Slice; k += 16) {
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, low_stage + 2 * k);
#pragma unroll
            for (int c = 0; c < kStreams; ++c) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, up_slice + c * kMixHidden * M::kUpStride + 2 * k);
                mma_bf16(acc[c][0][0], acc[c][0][1], acc[c][0][2], acc[c][0][3], a0, a1, a2, a3, b0,
                         b1);
                mma_bf16(acc[c][1][0], acc[c][1][1], acc[c][1][2], acc[c][1][3], a0, a1, a2, a3, b2,
                         b3);
            }
        }
        if (slice + 1 < kSlices) { continue; }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::int64_t t     = t0 + tile * kMixTile + 16 * warp + 8 * n + 2 * tq + j;
                const float of[kStreams] = {scale[n][j].x, scale[n][j].y, scale[n][j].z,
                                            scale[n][j].w};
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float sum = 0.0f;
#pragma unroll
                    for (int c = 0; c < kStreams; ++c) {
                        sum = fmaf(sigmoid_of(acc[c][n][2 * i + j]),
                                   x[c][n][2 * i + j] * of[c] * gain[c][i], sum);
                    }
                    if (t < t1) {
                        mixed[t * Hidden + d0 + g + 8 * i] = __float2bfloat16_rn(sum / kStreams);
                    }
                }
            }
        }
    }
}

template <int Hidden>
void launch_norm(const PromptRead& read, const PromptWrite& write,
                 const HyperConnectionMatrix& inject, __nv_bfloat16* normalized, float* parts,
                 float* out, cudaStream_t stream) {
    const dim3 grid(kStreams, (read.tokens + kNormTokens - 1) / kNormTokens);
    const auto launch = [&]<bool Write, class Y, Inject Rows>() {
        hc_prompt_norm_kernel<Hidden, Write, Y, Rows><<<grid, Shape<Hidden>::kThreads, 0, stream>>>(
            read.stack, static_cast<const Y*>(write.y), write.previous, read.norm, read.eps,
            read.unit_offset ? 1.0f : 0.0f, static_cast<const unsigned char*>(inject.data),
            read.tokens, normalized, read.scales, parts);
    };
    const auto with_rows = [&]<bool Write, class Y>() {
        if (inject.data == nullptr) {
            launch.template operator()<Write, Y, Inject::None>();
        } else if (inject.format == Format::Q8_0) {
            launch.template operator()<Write, Y, Inject::Q8>();
        } else if (inject.format == Format::BF16_C12) {
            launch.template operator()<Write, Y, Inject::Coded>();
        } else {
            launch.template operator()<Write, Y, Inject::Bf16>();
        }
    };
    if (write.y == nullptr) {
        with_rows.template operator()<false, float>();
    } else if (write.fp32) {
        with_rows.template operator()<true, float>();
    } else {
        with_rows.template operator()<true, __nv_bfloat16>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (inject.data == nullptr) { return; }
    const int count = kStreams * read.tokens;
    hc_prompt_inject_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(parts), out, count);
    CUDA_CHECK(cudaGetLastError());
}

// Lets `kernel` take `bytes` of dynamic shared memory on the current device, once per device.
template <auto Kernel>
void allow_shared(int bytes) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    static std::once_flag once[64];
    std::call_once(once[device], [&] {
        CUDA_CHECK(
            cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    });
}

template <int Hidden, Format F>
void launch_down(const PromptRead& read, const void* down, const __nv_bfloat16* normalized,
                 float* partial, __nv_bfloat16* low, cudaStream_t stream) {
    constexpr auto kKernel = hc_prompt_down_kernel<Hidden, F>;
    allow_shared<kKernel>(down_bytes(kDownTile));
    constexpr int kRank = Shape<Hidden>::kRank, kParts = prompt_down_parts(Hidden);
    static_assert(kParts == kStreams * Hidden / kDownK && kParts % 4 == 0);
    // Warps read whole tiles of 16 tokens.
    const int widest = (std::min(read.tokens, kDownTile) + 15) / 16 * 16;
    const dim3 grid(kRank / kDownRows, kParts, (read.tokens + kDownTile - 1) / kDownTile);
    kKernel<<<grid, widest * 4, down_bytes(widest), stream>>>(down, normalized, partial,
                                                              read.tokens);
    CUDA_CHECK(cudaGetLastError());
    const int values = kRank * read.tokens;
    hc_prompt_low_kernel<<<(values + 255) / 256, 256, 0, stream>>>(partial, low, values, kParts);
    CUDA_CHECK(cudaGetLastError());
}

template <int Hidden, int Slice, Format F>
void launch_mix(const PromptRead& read, const void* up, const __nv_bfloat16* low,
                __nv_bfloat16* mixed, cudaStream_t stream) {
    constexpr int kBytes  = MixShared<Hidden, Slice>::kBytes;
    constexpr auto kernel = hc_prompt_mix_kernel<Hidden, Slice, F>;
    allow_shared<kernel>(kBytes);
    kernel<<<dim3(Hidden / kMixHidden, (read.tokens + kMixSpan - 1) / kMixSpan), kMixThreads,
             kBytes, stream>>>(read.stack, read.scales, read.norm, read.unit_offset ? 1.0f : 0.0f,
                               up, low, mixed, read.tokens);
    CUDA_CHECK(cudaGetLastError());
}

// Calls `launch` with the matrix's format.
template <class Launch>
void with_format(const HyperConnectionMatrix& matrix, Launch&& launch) {
    switch (matrix.format) {
    case Format::BF16:
        return launch.template operator()<Format::BF16>();
    case Format::Q8_0:
        return launch.template operator()<Format::Q8_0>();
    case Format::BF16_C12:
        return launch.template operator()<Format::BF16_C12>();
    }
}

} // namespace

void launch_prompt_norm(const PromptRead& read, const PromptWrite& write,
                        const HyperConnectionMatrix& inject, __nv_bfloat16* normalized,
                        float* parts, float* out, cudaStream_t stream) {
    switch (read.hidden) {
    case 2048:
        return launch_norm<2048>(read, write, inject, normalized, parts, out, stream);
    case 2560:
        return launch_norm<2560>(read, write, inject, normalized, parts, out, stream);
    case 5120:
        return launch_norm<5120>(read, write, inject, normalized, parts, out, stream);
    default:
        throw std::invalid_argument("hyper_connection: no prompt read of this hidden width");
    }
}

void launch_prompt_down(const PromptRead& read, const HyperConnectionMatrix& down,
                        const __nv_bfloat16* normalized, float* partial, __nv_bfloat16* low,
                        cudaStream_t stream) {
    const auto launch = [&]<int Hidden>() {
        with_format(down, [&]<Format F>() {
            launch_down<Hidden, F>(read, down.data, normalized, partial, low, stream);
        });
    };
    switch (read.hidden) {
    case 2048:
        return launch.operator()<2048>();
    case 2560:
        return launch.operator()<2560>();
    case 5120:
        return launch.operator()<5120>();
    default:
        throw std::invalid_argument("hyper_connection: no prompt read of this hidden width");
    }
}

void launch_prompt_mix(const PromptRead& read, const HyperConnectionMatrix& up,
                       const __nv_bfloat16* low, __nv_bfloat16* mixed, cudaStream_t stream) {
    const auto launch = [&]<int Hidden, int Slice>() {
        with_format(up, [&]<Format F>() {
            launch_mix<Hidden, Slice, F>(read, up.data, low, mixed, stream);
        });
    };
    switch (read.hidden) {
    case 2048:
        return launch.operator()<2048, 64>();
    case 2560:
        return launch.operator()<2560, 64>();
    case 5120:
        return launch.operator()<5120, 32>();
    default:
        throw std::invalid_argument("hyper_connection: no prompt mix of this hidden width");
    }
}

} // namespace ninfer::ops::detail
