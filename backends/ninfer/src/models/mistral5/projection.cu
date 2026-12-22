// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

// A warp's rows, a load's columns. Two rows a warp instead of four spread a call's rows over twice
// the warps: 256 greedy tokens with drafts and host experts spent 1,564 instead of 1,772 ms in the
// projections on a Quadro RTX 6000 and 762 instead of 801 ms on an RTX 3090, the same answers; one
// row a warp took 1,571 and 758 ms.
constexpr int kWarpRows = 2, kChunk = 256;
// The most input bytes a block stages in shared memory (the limit without an opt-in).
constexpr std::size_t kStagedBytes = 48 << 10;

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), or MXFP8.
enum class Form { Words, Coded, Mxfp8 };

// Eight columns of a warp's rows: words() as BF16 words, values() (MXFP8) as four FP32 pairs.
template <Form F>
struct Columns;

template <>
struct Columns<Form::Words> {
    uint4 w[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <>
struct Columns<Form::Coded> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Columns<Form::Mxfp8> {
    uint2 codes[kWarpRows];
    unsigned scale[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned char* scales,
                                         int row, int r, int cols, int c, int lane) {
        codes[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + kChunk * c +
                                                   8 * lane);
        scale[r] = scales[std::int64_t(row) * (cols / 32) + kChunk / 32 * c + lane / 4];
    }

    __device__ __forceinline__ void values(int r, float2 (&v)[4]) const {
        const float s = __uint_as_float((scale[r] + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? codes[r].x : codes[r].y;
            const float2 x = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j]           = {x.x * s, x.y * s};
        }
    }
};

// Warp w of a block holds kWarpRows rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way. With S the block first copies the
// call's input rows to shared memory, where its eight warps read them: they no longer bring every
// token's columns of the next two chunks through L1 into registers, as many bytes as the weights
// they stream or more, and the registers this frees let three blocks of four warps share an SM.
template <int N, Form F, bool S>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    extern __shared__ uint4 staged[]; // S: the call's n input rows
    struct Chunk {
        Columns<F> w;
        uint4 x[S ? 1 : N]; // !S: each token's eight columns
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                z.w.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else {
                z.w.load(w, r, cols, c, lane);
            }
        }
        if constexpr (!S) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
        if constexpr (S) { // the weights first, then each token's input read once from shared memory
            float2 wv[kWarpRows][4];
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                if constexpr (F == Form::Mxfp8) {
                    z.w.values(r, wv[r]);
                } else {
                    const uint4 words = z.w.words(r, lane);
                    wv[r][0] = pair_of(words.x), wv[r][1] = pair_of(words.y);
                    wv[r][2] = pair_of(words.z), wv[r][3] = pair_of(words.w);
                }
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= n) { continue; }
                const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                             u = pair_of(in.w);
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) {
                    const float2 a = wv[r][0], b = wv[r][1], d = wv[r][2], e = wv[r][3];
                    float f = sum[r][t];
                    f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                    f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                    f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                    f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                    sum[r][t] = f;
                }
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            float2 a, b, d, e;
            if constexpr (F == Form::Mxfp8) {
                float2 w[4];
                z.w.values(r, w);
                a = w[0], b = w[1], d = w[2], e = w[3];
            } else {
                const uint4 words = z.w.words(r, lane);
                a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z), e = pair_of(words.w);
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    if constexpr (S) {
        const auto* in = reinterpret_cast<const uint4*>(x);
        for (int i = int(threadIdx.x); i < n * cols / 8; i += int(blockDim.x)) { staged[i] = in[i]; }
        __syncthreads();
    }
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// A block's warps: four with the inputs staged, eight without.
template <bool S>
constexpr int kWarps = S ? 4 : 8;

int blocks_of(const Parts& parts, int rows) {
    int blocks = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + rows - 1) / rows; }
    return blocks;
}

// Block b: kWarpRows kWarps<S> rows of one matrix. Only a call with an MXFP8 part takes the kernel
// with the MXFP8 reader, so that BF16 and 12-bit calls run the code they run without it. A block of
// rows of one part reads one form, so all its threads reach the staging's barrier (project_rows).
template <int N, bool Mxfp8, bool S>
__global__ void __launch_bounds__(32 * kWarps<S>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = kWarps<S> * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.coded) {
        project_rows<N, Form::Coded, S>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8, S>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words, S>(part, first, x, cols, n);
    }
}

// One to four tokens' inputs that fit in 48 KiB wait in shared memory, read by blocks of four warps
// (S): three such blocks share an SM where one block of eight warps with the inputs in registers
// fits, and the last wave of a grid is half as coarse.
template <bool Mxfp8, bool S>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       std::size_t staged, cudaStream_t stream) {
    const int blocks = blocks_of(parts, kWarps<S> * kWarpRows), threads = 32 * kWarps<S>;
    if (n == 1) {
        project_kernel<1, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if constexpr (!S) {
        project_kernel<8, Mxfp8, false><<<blocks, threads, 0, stream>>>(parts, x, cols, n);
    }
}

template <bool Mxfp8>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       cudaStream_t stream) {
    const std::size_t staged = std::size_t(n) * cols * sizeof(B);
    if (n <= 4 && staged <= kStagedBytes) {
        launch_projection<Mxfp8, true>(parts, coded, x, cols, n, staged, stream);
    } else {
        launch_projection<Mxfp8, false>(parts, coded, x, cols, n, 0, stream);
    }
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x =
            __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    bool coded  = false, mxfp8 = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        coded |= list[i].weights.coded;
        mxfp8 |= list[i].weights.scales != nullptr;
    }
    if (mxfp8) {
        launch_projection<true>(parts, coded, x, cols, n, stream);
    } else {
        launch_projection<false>(parts, coded, x, cols, n, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d   = most / 127.F;
    const float inv = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
