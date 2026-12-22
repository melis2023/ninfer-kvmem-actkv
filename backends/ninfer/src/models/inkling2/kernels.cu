#include "ninfer/expert_limits.h"
#include "models/inkling2/kernels.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "models/inkling2/config.h"
#include "models/inkling2/kv_codec.cuh"
#include "models/inkling2/situ.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/f32_tile_gemm.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/route_rank.cuh"
#include "ops/linear/gguf/matrix_activation.cuh"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::models::inkling2::kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("inkling2 ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

unsigned blocks_for(std::int64_t n, int threads) {
    return static_cast<unsigned>((n + threads - 1) / threads);
}

constexpr int kD   = 128; // head width
constexpr int kRel = 16;  // relative feature width
constexpr int kMaxGroup = 4;
constexpr int kTaps     = 4;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o)); }
    return v;
}

// Sums of N values over the block (blockDim.x a multiple of 32, at most 1024), in place: every
// thread gets the totals.
template <int N>
__device__ void block_sums(float (&v)[N]) {
    __shared__ float partial[N][32];
    __shared__ float total[N];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warps = int(blockDim.x >> 5);
#pragma unroll
    for (int i = 0; i < N; ++i) { v[i] = warp_sum(v[i]); }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) { partial[i][warp] = v[i]; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float s = 0.0f;
        for (int w = 0; w < warps; ++w) { s += partial[i][w]; }
        total[i] = s;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) { v[i] = total[i]; }
    __syncthreads();
}

__device__ __forceinline__ float block_sum(float v) {
    float a[1] = {v};
    block_sums(a);
    return a[0];
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x = *reinterpret_cast<const unsigned*>(&lo);
    w.y = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = w;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 fma4(float4 a, float s, float4 c) {
    return make_float4(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z), fmaf(a.w, s, c.w));
}
__device__ __forceinline__ float4 ld4(const float* p, int i) {
    return reinterpret_cast<const float4*>(p)[i];
}
__device__ __forceinline__ float get(float4 v, int j) {
    return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
__device__ __forceinline__ float4 fixed4(const unsigned long long* p, int i) {
    const auto* v  = p + 4 * std::int64_t(i);
    const double s = 1.0 / 4294967296.0;
    return make_float4(float(double(static_cast<long long>(v[0])) * s),
                       float(double(static_cast<long long>(v[1])) * s),
                       float(double(static_cast<long long>(v[2])) * s),
                       float(double(static_cast<long long>(v[3])) * s));
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// The q8_1 form of this thread's four values, elements 4i..4i+3 of row `row` of width k: eight
// consecutive threads hold one 32-value block (k % 32 == 0 keeps every group of eight either in or
// out of the row). Every lane of the warp calls it; `valid` lanes store.
__device__ __forceinline__ void store_q8x4(const Q8Rows& q, int k, std::int64_t row, int i,
                                           float4 v, bool valid) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum  = v.x + v.y + v.z + v.w;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    }
    if (!valid) { return; }
    const float d = amax / 127.0f;
    char4 c       = make_char4(0, 0, 0, 0);
    if (amax != 0.0f) {
        c = make_char4(static_cast<signed char>(roundf(v.x / d)),
                       static_cast<signed char>(roundf(v.y / d)),
                       static_cast<signed char>(roundf(v.z / d)),
                       static_cast<signed char>(roundf(v.w / d)));
    }
    *reinterpret_cast<char4*>(q.qs + row * k + 4 * i) = c;
    if ((i & 7) == 0) { q.ds[row * (k / 32) + i / 8] = make_half2(__float2half(d), __float2half(sum)); }
}

// A row kernel's block: one thread per 4 values of a row of Inkling-2-Mini's width (2304). The bound
// lets the depth mix (eight states, four queries in registers) launch at that width.
constexpr int kRowBlock = 576;

int row_threads(int hidden) {
    if (hidden % 32 != 0 || hidden / 4 > kRowBlock) {
        throw std::invalid_argument("inkling2 row kernels: rows of whole q8_1 blocks, at most 2304");
    }
    return (hidden / 4 + 31) / 32 * 32;
}

// ---- Rows and their history ---------------------------------------------------------------------

// Where the input `lag` positions before row t lies: a row of the call (>= 0), the history ring
// (-1, `position` its position) or before position 0 (-2).
__device__ __forceinline__ int history_source(const Rows& r, int t, int lag, int& position) {
    const int p = r.positions[t] - lag;
    position    = p;
    if (lag == 0) { return t; }
    if (p < 0) { return -2; }
    if (!r.chunk) {
        const int s = t - lag;
        if (s >= 0 && r.positions[s] == p && row_sequence(r, s) == row_sequence(r, t)) { return s; }
        return -1;
    }
    if (r.starts != nullptr && t >= r.shared) {
        const int b0 = r.starts[t];
        const int p0 = r.positions[b0];
        if (p >= p0) { return b0 + (p - p0); }
    }
    if (p >= r.first) { return p - r.first; }
    return -1;
}

__device__ __forceinline__ float* history_slot(const History& h, int sequence, int position) {
    return h.ring + std::int64_t(sequence) * h.seq_stride +
           std::int64_t(position % h.slots) * h.slot_stride;
}

// ---- Norms and depth mixes ----------------------------------------------------------------------

__global__ void __launch_bounds__(kRowBlock)
    rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, int hidden, float eps,
                    __nv_bfloat16* __restrict__ out, Q8Rows q8, float* f32) {
    ninfer::pdl::arch_enter_glue();
    const int q = hidden >> 2, i = threadIdx.x;
    const std::int64_t row = std::int64_t(blockIdx.x) * hidden;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 v    = i < q ? ld4(x + row, i) : zero;
    const float4 wv   = i < q && w != nullptr ? ld4(w, i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float inv   = rsqrtf(block_sum(dot4(v, v)) / float(hidden) + eps);
    float4 y          = zero;
    if (i < q) {
        y = mul4(scale4(v, inv), wv);
        if (out != nullptr) { store_bf16x4(out + row + 4 * i, y); }
        if (f32 != nullptr) { reinterpret_cast<float4*>(f32 + row)[i] = y; }
    }
    if (q8.qs != nullptr) { store_q8x4(q8, hidden, blockIdx.x, i, y, i < q); }
}

// The outputs of one query's normalized row.
__device__ __forceinline__ void store_outputs(__nv_bfloat16* out, Q8Rows out_q, float* f32,
                                              std::int64_t offset, std::int64_t q8_offset,
                                              int hidden, int t, int i, float4 y, bool valid) {
    const std::int64_t row = std::int64_t(t) * hidden;
    if (valid && out != nullptr) { store_bf16x4(out + offset + row + 4 * i, y); }
    if (valid && f32 != nullptr) { reinterpret_cast<float4*>(f32 + offset + row)[i] = y; }
    if (out_q.qs != nullptr) {
        const Q8Rows q{out_q.qs + q8_offset,
                       reinterpret_cast<half2*>(reinterpret_cast<char*>(out_q.ds) + q8_offset)};
        store_q8x4(q, hidden, t, i, y, valid);
    }
}

// The mix's sums per row: |s_j|^2 for each state j, then query q . s_j at kMaxStates +
// q * kMaxStates + j.
constexpr int kMixValues = kMaxStates * (1 + kMaxQueries);

// The states of row t's mix at quad i, the current state (the last) from registers when
// `has_current`.
__device__ __forceinline__ void mix_states(const MixArgs& a, int t, int i, bool valid,
                                           bool has_current, float4 current,
                                           float4 (&s)[kMaxStates]) {
    const std::int64_t row = std::int64_t(t) * a.hidden;
    const float4 zero      = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < kMaxStates; ++j) {
        const bool last = j == a.count - 1;
        s[j] = j < a.count && valid ? (last && has_current ? current : ld4(a.states[j] + row, i))
                                    : zero;
    }
}

// The queries at quad i (zeros past query_count and outside the row).
__device__ __forceinline__ void mix_queries(const MixArgs& a, int i, bool valid,
                                            float4 (&qv)[kMaxQueries]) {
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        qv[q] = q < a.query_count && valid ? ld4(a.queries + std::int64_t(q) * a.hidden, i)
                                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Quad i's terms of the mix's sums.
__device__ __forceinline__ void mix_terms(const float4 (&s)[kMaxStates],
                                          const float4 (&qv)[kMaxQueries], float (&v)[kMixValues]) {
#pragma unroll
    for (int j = 0; j < kMaxStates; ++j) { v[j] = dot4(s[j], s[j]); }
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
#pragma unroll
        for (int j = 0; j < kMaxStates; ++j) { v[kMaxStates + q * kMaxStates + j] = dot4(qv[q], s[j]); }
    }
}

// Each query's mixed quad from the row's sums v, and its square's term.
__device__ __forceinline__ void mix_combine(const MixArgs& a, const float (&v)[kMixValues],
                                            const float4 (&s)[kMaxStates],
                                            float4 (&mixed)[kMaxQueries],
                                            float (&squares)[kMaxQueries]) {
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv[kMaxStates];
#pragma unroll
    for (int j = 0; j < kMaxStates; ++j) { inv[j] = rsqrtf(v[j] / float(a.hidden) + kMixEps); }
    const float root = rsqrtf(float(a.hidden));
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        mixed[q]   = zero;
        squares[q] = 0.0f;
        if (q >= a.query_count) { continue; }
        float score[kMaxStates], top = -INFINITY;
#pragma unroll
        for (int j = 0; j < kMaxStates; ++j) {
            score[j] = j < a.count ? v[kMaxStates + q * kMaxStates + j] * inv[j] * root : -INFINITY;
            top      = fmaxf(top, score[j]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < kMaxStates; ++j) {
            score[j] = j < a.count ? expf(score[j] - top) : 0.0f;
            sum += score[j];
        }
        float4 y = zero;
#pragma unroll
        for (int j = 0; j < kMaxStates; ++j) {
            if (j < a.count) { y = fma4(s[j], score[j] / sum * inv[j], y); }
        }
        mixed[q]   = y;
        squares[q] = dot4(y, y);
    }
}

__device__ __forceinline__ void mix_raw(const MixArgs& a, int t, int i, bool valid,
                                        const float4 (&mixed)[kMaxQueries]) {
    if (a.raw == nullptr || !valid) { return; }
    const std::int64_t row = std::int64_t(t) * a.hidden;
    // Unrolled to kMaxQueries: a loop to query_count indexed `mixed` at run time, which put the
    // array in local memory.
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        if (q >= a.query_count) { break; }
        reinterpret_cast<float4*>(a.raw + q * a.query_stride + row)[i] = mixed[q];
    }
}

__device__ __forceinline__ bool mix_normed(const MixArgs& a) {
    return a.out != nullptr || a.out_q.qs != nullptr || a.f32 != nullptr;
}

// The normed outputs of each query's mixed quad, `squares` the row sums. Every lane of the warp
// calls it.
__device__ __forceinline__ void mix_outputs(const MixArgs& a, int t, int i, bool valid,
                                            const float4 (&mixed)[kMaxQueries],
                                            const float (&squares)[kMaxQueries]) {
#pragma unroll
    for (int q = 0; q < kMaxQueries; ++q) {
        if (q >= a.query_count) { continue; }
        const float n   = rsqrtf(squares[q] / float(a.hidden) + a.eps);
        const float4 wv = valid && a.norm[q] != nullptr ? ld4(a.norm[q], i)
                                                        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        store_outputs(a.out, a.out_q, a.f32, q * a.query_stride, q * a.q8_stride, a.hidden, t, i,
                      mul4(scale4(mixed[q], n), wv), valid);
    }
}

// The depth mix of row t, its current state `current` (the last state) given in registers when
// `has_current`. Every thread of the block calls it.
__device__ void mix_row(const MixArgs& a, int t, bool has_current, float4 current) {
    const int quads = a.hidden >> 2, i = threadIdx.x;
    const bool valid = i < quads;
    float4 s[kMaxStates], qv[kMaxQueries];
    float v[kMixValues];
    mix_states(a, t, i, valid, has_current, current, s);
    mix_queries(a, i, valid, qv);
    mix_terms(s, qv, v);
    block_sums(v);
    float4 mixed[kMaxQueries];
    float squares[kMaxQueries];
    mix_combine(a, v, s, mixed, squares);
    mix_raw(a, t, i, valid, mixed);
    if (!mix_normed(a)) { return; }
    block_sums(squares);
    mix_outputs(a, t, i, valid, mixed, squares);
}

__global__ void __launch_bounds__(kRowBlock) mix_kernel(MixArgs a) {
    ninfer::pdl::arch_enter_glue();
    mix_row(a, blockIdx.x, false, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
}

// ---- Split rows ---------------------------------------------------------------------------------
// A call of at most kSplitRows rows spreads each row over one-warp blocks: block (w, t) holds the
// quads [32w, 32w + 32) of row t, those the row kernel's warp w holds. Its warp sums go to the
// scratch (MixArgs::split) and every reader adds them in warp order as block_sums does, so the
// values are the row kernel's.

__host__ __device__ __forceinline__ int row_warps(int hidden) { return (hidden / 4 + 31) / 32; }
constexpr int kMaxRowWarps = kRowBlock / 32;

// The warp's sums of v, kept at `out` by lane 0.
template <int N>
__device__ __forceinline__ void keep_warp_sums(float* out, float (&v)[N]) {
#pragma unroll
    for (int j = 0; j < N; ++j) { v[j] = warp_sum(v[j]); }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) { out[j] = v[j]; }
    }
}

// The row sums of the `warps` warps' sums at `in` (N per warp), to every thread of the block: each
// total's terms loaded at once, then added in warp order.
template <int N>
__device__ __forceinline__ void add_warp_sums(const float* in, int warps, float (&v)[N]) {
    __shared__ float total[N];
    for (int j = threadIdx.x; j < N; j += 32) {
        float part[kMaxRowWarps];
#pragma unroll
        for (int w = 0; w < kMaxRowWarps; ++w) { part[w] = w < warps ? in[w * N + j] : 0.0f; }
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kMaxRowWarps; ++w) {
            if (w < warps) { s += part[w]; }
        }
        total[j] = s;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N; ++j) { v[j] = total[j]; }
}

// The scratch: the warps' sums of the mix's terms [T][warps][kMixValues], of the mixed rows'
// squares [T][warps][kMaxQueries], then the mixed rows [kMaxQueries][T][hidden].
__device__ __forceinline__ float* split_terms(const MixArgs& a, int t, int w) {
    return a.split + (std::int64_t(t) * row_warps(a.hidden) + w) * kMixValues;
}
__device__ __forceinline__ float* split_squares(const MixArgs& a, int t, int w) {
    return a.split + std::int64_t(a.tokens) * row_warps(a.hidden) * kMixValues +
           (std::int64_t(t) * row_warps(a.hidden) + w) * kMaxQueries;
}
__device__ __forceinline__ float* split_mixed(const MixArgs& a, int q, int t) {
    return a.split + std::int64_t(a.tokens) * row_warps(a.hidden) * (kMixValues + kMaxQueries) +
           (std::int64_t(q) * a.tokens + t) * a.hidden;
}

__global__ void __launch_bounds__(32) mix_split_terms_kernel(MixArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int w = int(blockIdx.x), t = int(blockIdx.y), i = 32 * w + int(threadIdx.x);
    const bool valid = i < (a.hidden >> 2);
    float4 s[kMaxStates], qv[kMaxQueries];
    float v[kMixValues];
    mix_states(a, t, i, valid, false, make_float4(0.0f, 0.0f, 0.0f, 0.0f), s);
    mix_queries(a, i, valid, qv);
    mix_terms(s, qv, v);
    keep_warp_sums(split_terms(a, t, w), v);
}

// Block (w, t): the mixed quads of row t from its sums. The first pass (`normed` false) writes the
// raw mixes and, for normed outputs, the mixed rows and the warps' sums of their squares; the
// second the normed outputs.
__global__ void __launch_bounds__(32) mix_split_rows_kernel(MixArgs a, bool normed) {
    ninfer::pdl::arch_enter_glue();
    const int w = int(blockIdx.x), t = int(blockIdx.y), i = 32 * w + int(threadIdx.x);
    const bool valid = i < (a.hidden >> 2);
    const int warps  = row_warps(a.hidden);
    float4 mixed[kMaxQueries];
    float squares[kMaxQueries];
    if (normed) {
#pragma unroll
        for (int q = 0; q < kMaxQueries; ++q) {
            mixed[q] = q < a.query_count && valid ? ld4(split_mixed(a, q, t), i)
                                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        add_warp_sums(split_squares(a, t, 0), warps, squares);
        mix_outputs(a, t, i, valid, mixed, squares);
        return;
    }
    float4 s[kMaxStates];
    mix_states(a, t, i, valid, false, make_float4(0.0f, 0.0f, 0.0f, 0.0f), s);
    float v[kMixValues];
    add_warp_sums(split_terms(a, t, 0), warps, v);
    mix_combine(a, v, s, mixed, squares);
    mix_raw(a, t, i, valid, mixed);
    if (!mix_normed(a)) { return; }
    if (valid) {
#pragma unroll
        for (int q = 0; q < kMaxQueries; ++q) {
            if (q >= a.query_count) { break; }
            reinterpret_cast<float4*>(split_mixed(a, q, t))[i] = mixed[q];
        }
    }
    keep_warp_sums(split_squares(a, t, w), squares);
}

// ---- FP32 products ------------------------------------------------------------------------------

constexpr int kGemvThreads = 256;
constexpr int kGemvAhead   = 4; // float4 steps whose loads a thread issues before their products

// Output row `row` of N tokens (at most kGemvRows), its k values split over the block.
template <int N>
__device__ __forceinline__ void gemv_row(const float* __restrict__ w, const float* __restrict__ x,
                                         int row, int k, std::int64_t x_stride,
                                         float* __restrict__ out, std::int64_t out_stride) {
    __shared__ float part[kGemvThreads / 32][N];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* wr = w + std::int64_t(row) * k;
    float dot[N] = {};
    if (k % 4 == 0 && x_stride % 4 == 0) {
        const int quads = k / 4;
        const auto* w4  = reinterpret_cast<const float4*>(wr);
        // The thread's quads i, i + 256, ... in order, the loads of up to kGemvAhead of them
        // issued before their products.
        for (int i = threadIdx.x; i < quads; i += kGemvAhead * kGemvThreads) {
            float4 wv[kGemvAhead], xv[kGemvAhead][N];
#pragma unroll
            for (int a = 0; a < kGemvAhead; ++a) {
                const int at = i + a * kGemvThreads;
                if (at >= quads) { continue; }
                wv[a] = w4[at];
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    xv[a][t] = reinterpret_cast<const float4*>(x + std::int64_t(t) * x_stride)[at];
                }
            }
#pragma unroll
            for (int a = 0; a < kGemvAhead; ++a) {
                if (i + a * kGemvThreads >= quads) { continue; }
#pragma unroll
                for (int t = 0; t < N; ++t) { dot[t] += dot4(wv[a], xv[a][t]); }
            }
        }
    } else {
        for (int i = threadIdx.x; i < k; i += kGemvThreads) {
#pragma unroll
            for (int t = 0; t < N; ++t) { dot[t] += wr[i] * x[std::int64_t(t) * x_stride + i]; }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) { dot[t] = warp_sum(dot[t]); }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < N; ++t) { part[warp][t] = dot[t]; }
    }
    __syncthreads();
    if (threadIdx.x < N) {
        float s = 0.0f;
        for (int w2 = 0; w2 < kGemvThreads / 32; ++w2) { s += part[w2][threadIdx.x]; }
        out[std::int64_t(threadIdx.x) * out_stride + row] = s;
    }
}

// Block m: output row m.
template <int N>
__global__ void gemv_kernel(const float* __restrict__ w, const float* __restrict__ x, int m, int k,
                            std::int64_t x_stride, float* __restrict__ out, std::int64_t out_stride,
                            bool prefetch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // A programmatic dependent reads its weight row into L2 before it waits.
    if (prefetch) {
        const char* row = reinterpret_cast<const char*>(w + std::int64_t(blockIdx.x) * k);
        for (std::int64_t o = std::int64_t(threadIdx.x) * 128; o < std::int64_t(k) * 4;
             o += std::int64_t(blockDim.x) * 128) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(row + o));
        }
    }
#endif
    ninfer::pdl::arch_enter();
    gemv_row<N>(w, x, int(blockIdx.x), k, x_stride, out, out_stride);
}

// Block (m, b): output row m of product b.
template <int N>
__global__ void gemv_batch_kernel(GemvBatch b, int k, std::int64_t x_stride,
                                  std::int64_t out_stride) {
    ninfer::pdl::arch_enter();
    const int e = int(blockIdx.y);
    gemv_row<N>(b.w[e], b.x[e], int(blockIdx.x), k, x_stride, b.out[e], out_stride);
}

constexpr int kShortRows = kGemvThreads / 32; // output rows per block of the short product

// A short product (k <= 128, k % 4 == 0, x_stride % 4 == 0), block (rows, b): warp r output row
// 8 blockIdx.x + r of product b, lane l its values 4l..4l+3. The sums are gemv_row's: its threads
// past k / 4 and its other warps add zeros.
template <int N>
__global__ void __launch_bounds__(kGemvThreads)
    gemv_short_kernel(GemvBatch b, int m, int k, std::int64_t x_stride, std::int64_t out_stride) {
    ninfer::pdl::arch_enter();
    const int e = int(blockIdx.y), lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * kShortRows + int(threadIdx.x >> 5);
    if (row >= m) { return; }
    const float* x = b.x[e];
    float dot[N]   = {};
    if (lane < k / 4) {
        const float4 wv = reinterpret_cast<const float4*>(b.w[e] + std::int64_t(row) * k)[lane];
#pragma unroll
        for (int t = 0; t < N; ++t) {
            dot[t] += dot4(wv, reinterpret_cast<const float4*>(x + std::int64_t(t) * x_stride)[lane]);
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) { dot[t] = warp_sum(dot[t]); }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < N; ++t) { b.out[e][std::int64_t(t) * out_stride + row] = 0.0f + dot[t]; }
    }
}

// ---- Loop controllers ---------------------------------------------------------------------------

// Rows a controller-input block normalizes, a warp each, in calls past kControlWarpRows rows.
constexpr int kControlRowWarps = 4;
constexpr int kControlWarpRows = 64;
// Loads of x and of the message a lane issues before their squares.
constexpr int kControlAhead = 6;

// Block (t, input): [rms(x); rms(message)] into concat, their scales into scales; the rows of a
// decode or verification call (up to kControlWarpRows), each over the whole block.
__global__ void __launch_bounds__(kRowBlock) control_inputs_row_kernel(ControlInputs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, c = blockIdx.y, i = threadIdx.x, quads = a.hidden >> 2;
    const std::int64_t row = std::int64_t(t) * a.hidden;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 x    = i < quads ? ld4(a.x[c] + row, i) : zero;
    const float4 m    = i < quads ? ld4(a.message[c] + row, i) : zero;
    float v[2]        = {dot4(x, x), dot4(m, m)};
    block_sums(v);
    if (i >= quads) { return; }
    const float sx = rsqrtf(v[0] / float(a.hidden) + kMixEps);
    const float sm = rsqrtf(v[1] / float(a.hidden) + kMixEps);
    const std::int64_t at = std::int64_t(c) * a.tokens + t;
    if (a.scales != nullptr && i == 0) {
        a.scales[2 * at]     = sx;
        a.scales[2 * at + 1] = sm;
    }
    if (a.concat == nullptr) { return; }
    float* out = a.concat + at * 2 * a.hidden;
    reinterpret_cast<float4*>(out)[i]            = scale4(x, sx);
    reinterpret_cast<float4*>(out + a.hidden)[i] = scale4(m, sm);
}

// Warp w of block (b, input): row kControlRowWarps b + w, lane l its quads l, l + 32, ...; the
// rows of a call past kControlWarpRows. A warp a row keeps many rows' loads in flight where a
// block a row waited on its barriers (prompts 1-2% faster on an RTX 5090 and an RTX 3090), and a
// decode call's single row is slower that way (2.5-3.1% on the RTX 5090).
__global__ void __launch_bounds__(32 * kControlRowWarps) control_inputs_kernel(ControlInputs a) {
    ninfer::pdl::arch_enter_glue();
    const int lane = int(threadIdx.x) & 31, c = int(blockIdx.y);
    const int t    = int(blockIdx.x) * kControlRowWarps + (int(threadIdx.x) >> 5);
    if (t >= a.tokens) { return; }
    const int quads        = a.hidden >> 2;
    const std::int64_t row = std::int64_t(t) * a.hidden;
    const float* x         = a.x[c] + row;
    const float* m         = a.message[c] + row;
    float sx = 0.0f, sm = 0.0f;
    for (int q0 = lane; q0 < quads; q0 += 32 * kControlAhead) {
        float4 xv[kControlAhead], mv[kControlAhead];
#pragma unroll
        for (int u = 0; u < kControlAhead; ++u) {
            if (q0 + 32 * u < quads) {
                xv[u] = ld4(x, q0 + 32 * u);
                mv[u] = ld4(m, q0 + 32 * u);
            }
        }
#pragma unroll
        for (int u = 0; u < kControlAhead; ++u) {
            if (q0 + 32 * u < quads) {
                sx += dot4(xv[u], xv[u]);
                sm += dot4(mv[u], mv[u]);
            }
        }
    }
    sx = rsqrtf(warp_sum(sx) / float(a.hidden) + kMixEps);
    sm = rsqrtf(warp_sum(sm) / float(a.hidden) + kMixEps);
    const std::int64_t at = std::int64_t(c) * a.tokens + t;
    if (a.scales != nullptr && lane == 0) {
        a.scales[2 * at]     = sx;
        a.scales[2 * at + 1] = sm;
    }
    if (a.concat == nullptr) { return; }
    float* out = a.concat + at * 2 * a.hidden;
    for (int q = lane; q < quads; q += 32) {
        reinterpret_cast<float4*>(out)[q]            = scale4(ld4(x, q), sx);
        reinterpret_cast<float4*>(out + a.hidden)[q] = scale4(ld4(m, q), sm);
    }
}

// Block (t, input).
__global__ void __launch_bounds__(kRowBlock) control_apply_kernel(ControlApply a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, c = blockIdx.y, i = threadIdx.x, quads = a.hidden >> 2;
    const bool valid = i < quads;
    const std::int64_t row = std::int64_t(t) * a.hidden;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y          = zero;
    if (valid) {
        const float4 x = ld4(a.x[c] + row, i), m = ld4(a.message[c] + row, i);
        const float4 f = ld4(a.forget[c] + row, i), g = ld4(a.gain[c] + row, i);
        y = make_float4(x.x - tanhf(f.x) * x.x + tanhf(g.x) * m.x,
                        x.y - tanhf(f.y) * x.y + tanhf(g.y) * m.y,
                        x.z - tanhf(f.z) * x.z + tanhf(g.z) * m.z,
                        x.w - tanhf(f.w) * x.w + tanhf(g.w) * m.w);
    }
    const float n   = rsqrtf(block_sum(dot4(y, y)) / float(a.hidden) + a.eps);
    const float4 wv = valid && a.norm[c] != nullptr ? ld4(a.norm[c], i)
                                                    : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    store_outputs(a.out, a.out_q, a.f32, c * a.query_stride, c * a.q8_stride, a.hidden, t, i,
                  mul4(scale4(y, n), wv), valid);
}

// Block (t, j): j = 0 the current state's row t, j > 0 core block j - 1's.
__global__ void __launch_bounds__(kRowBlock) loop_contrast_kernel(LoopContrast a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, j = blockIdx.y, i = threadIdx.x, quads = a.hidden >> 2;
    const bool valid = i < quads;
    const std::int64_t row = std::int64_t(t) * a.hidden;
    float* x       = j == 0 ? a.cur : a.blocks[j - 1];
    const float* r = j == 0 ? a.ref_cur : a.ref_blocks[j - 1];
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 xv   = valid ? ld4(x + row, i) : zero;
    const float4 rv   = valid ? ld4(r + row, i) : zero;
    float sx = 1.0f, sr = 1.0f;
    if (j > 0) {
        float v[2] = {dot4(xv, xv), dot4(rv, rv)};
        block_sums(v);
        sx = rsqrtf(v[0] / float(a.hidden) + kMixEps);
        sr = rsqrtf(v[1] / float(a.hidden) + kMixEps);
    }
    if (!valid) { return; }
    const float4 s = scale4(xv, sx), q = scale4(rv, sr);
    reinterpret_cast<float4*>(x + row)[i] =
        make_float4(s.x + a.omega * (s.x - q.x), s.y + a.omega * (s.y - q.y),
                    s.z + a.omega * (s.z - q.z), s.w + a.omega * (s.w - q.w));
}

// ---- Attention inputs ---------------------------------------------------------------------------

// Q head h of row t, 128 threads: Q's value d, and the relative feature's in the first 16.
__device__ __forceinline__ void query_post_block(const QueryArgs& a, int t, int h) {
    const int d = threadIdx.x;
    const float* row = a.qgr + std::int64_t(t) * a.stride;
    float tau = 1.0f;
    if (a.log_scale) {
        const float p = float(a.positions[t]);
        tau           = 1.0f + a.alpha * logf(fmaxf(1.0f, (p + 1.0f) / a.floor));
    }
    const float x    = row[h * kD + d] * a.query_clip[h * kD + d];
    const float norm = sqrtf(block_sum(x * x)) + 1e-6f;
    const float f    = fminf(1.0f, fmaxf(0.0f, a.qk_clip / norm));
    a.q_out[(std::int64_t(t) * a.heads + h) * kD + d] = x * f * tau;
    if (d >= 32) { return; }
    const float* rel = a.relative + std::int64_t(t) * a.relative_stride;
    const float r    = d < kRel ? rel[h * kRel + d] * a.relative_clip[h * kRel + d] : 0.0f;
    const float rn = sqrtf(warp_sum(r * r)) + 1e-6f;
    const float rf = fminf(1.0f, fmaxf(0.0f, a.rel_clip / rn));
    if (d < kRel) { a.r_out[(std::int64_t(t) * a.heads + h) * kRel + d] = r * rf * tau; }
}

// The short convolution of channel c of row t over its site's raw inputs x (rows `stride` apart,
// the channel at `column`; in a history slot at c): x itself plus the static taps (tap 3 the row's
// own input) and, with `taps` ([kTaps] of the row's head), the dynamic ones (tap `lag` the input lag
// positions back).
__device__ __forceinline__ float convolve(const Rows& rows, int t, const float* x,
                                          std::int64_t stride, int column, int c, const float* w,
                                          const float* taps, const History& history) {
    const int sequence = row_sequence(rows, t);
    float in[kTaps];
#pragma unroll
    for (int lag = 0; lag < kTaps; ++lag) {
        int position     = 0;
        const int source = history_source(rows, t, lag, position);
        in[lag] = source >= 0   ? x[std::int64_t(source) * stride + column]
                  : source == -1 ? history_slot(history, sequence, position)[c]
                                 : 0.0f;
    }
    float out = 0.0f;
#pragma unroll
    for (int i = 0; i < kTaps; ++i) { out += w[i] * in[kTaps - 1 - i]; }
    if (taps != nullptr) {
#pragma unroll
        for (int lag = 0; lag < kTaps; ++lag) { out += in[lag] * taps[lag]; }
    }
    return in[0] + out;
}

// K and V head kh of row t, 128 threads: channel d of the head.
__device__ __forceinline__ void kv_post_block(const KvArgs& a, int t, int kh) {
    const int d = threadIdx.x;
    const int c = kh * kD + d, v_column = a.kv_heads * kD + c;
    const bool dynamic = a.k_taps != nullptr;
    const float* k_taps = dynamic ? a.k_taps + std::int64_t(t) * a.taps_stride + kh * kTaps : nullptr;
    const float* v_taps = dynamic ? a.v_taps + std::int64_t(t) * a.taps_stride + kh * kTaps : nullptr;
    const float divisor = rsqrtf(float((dynamic ? 2 : 1) * kTaps + 1));
    const float k = convolve(a.rows, t, a.kv, a.kv_stride, c, c, a.k_conv + c * kTaps, k_taps,
                             a.k_history) * divisor;
    const float v = convolve(a.rows, t, a.kv, a.kv_stride, v_column, c, a.v_conv + c * kTaps,
                             v_taps, a.v_history) * divisor;
    float sums[2] = {k * k, v * v};
    block_sums(sums);
    const float kf = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(sums[0]) + 1e-6f)));
    const float vn = rsqrtf(sums[1] / float(kD) + a.eps);
    const int sequence = row_sequence(a.rows, t);
    const int position = physical(a.rows, t);
    const int slot     = a.row_slots ? t : (a.ring != 0 ? position % a.ring : position);
    if (a.k_plane.coding == KvCoding::Mxfp8) {
        // A warp holds one group of 32 dimensions of the row: its exponent byte, then its codes.
        const float kx = k * kf, vx = v * vn;
        const unsigned ke = kv::mxfp8_exponent(ops::warp_max(fabsf(kx), 0xffffffffu));
        const unsigned ve = kv::mxfp8_exponent(ops::warp_max(fabsf(vx), 0xffffffffu));
        const KvPlaneView& kp = a.k_plane;
        const KvPlaneView& vp = a.v_plane;
        const std::int64_t row = std::int64_t(slot);
        const std::int64_t koff  = kv_plane_offset(kp, sequence, kh, row, kp.code_seq, kp.code_head,
                                                   kp.code_row, kp.code_page);
        const std::int64_t voff  = kv_plane_offset(vp, sequence, kh, row, vp.code_seq, vp.code_head,
                                                   vp.code_row, vp.code_page);
        const std::int64_t ksoff = kv_plane_offset(kp, sequence, kh, row, kp.scale_seq,
                                                   kp.scale_head, kp.scale_row, kp.scale_page);
        const std::int64_t vsoff = kv_plane_offset(vp, sequence, kh, row, vp.scale_seq,
                                                   vp.scale_head, vp.scale_row, vp.scale_page);
        kp.codes[koff + d]       = kv::mxfp8_code(kx, ke);
        vp.codes[voff + d]       = kv::mxfp8_code(vx, ve);
        if ((d & 31) == 0) {
            kp.scales[ksoff + d / 32] = std::uint8_t(ke);
            vp.scales[vsoff + d / 32] = std::uint8_t(ve);
        }
    } else {
        const std::int64_t at = std::int64_t(sequence) * a.seq_stride +
                                std::int64_t(kh) * a.head_stride +
                                std::int64_t(slot) * a.slot_stride + d;
        a.k_cache[at] = __float2half(k * kf);
        a.v_cache[at] = __float2half(v * vn);
    }
    if (a.keep) {
        const int p = a.rows.positions[t];
        history_slot(a.k_history, sequence, p)[c] = a.kv[std::int64_t(t) * a.kv_stride + c];
        history_slot(a.v_history, sequence, p)[c] = a.kv[std::int64_t(t) * a.kv_stride + v_column];
    }
}

// Block (t, y) of 128 threads: Q head y of row t, or K and V head y - heads after the Q heads.
__global__ void attention_inputs_kernel(QueryArgs q, KvArgs kv, int heads) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, y = blockIdx.y;
    if (y < heads) {
        query_post_block(q, t, y);
    } else {
        kv_post_block(kv, t, y - heads);
    }
}

// ---- Attention ----------------------------------------------------------------------------------
// Whether the image being compiled is Volta's. Volta runs decode and verification rows on the SIMT
// kernel (attention_kernel<1>): with its m16n8 MMAs emulated (sm70_emulation.cuh) the tensor-core
// kernel was 1.3 to 1.9 times slower on a Tesla V100. Each image carries code for its own route.
#if defined(NINFER_SM70_DEVICE)
constexpr bool kVoltaImage = true;
#else
constexpr bool kVoltaImage = false;
#endif

// Heads of 128 values with up to four query heads per key and value head. A tile's 16 keys and
// values pass through shared memory once for the block; lane l holds dimensions [4 l, 4 l + 4) of
// the query, and a warp keeps the online softmax of its (row, head) pairs.
//   Prompt chunks and uniform (DSpark) blocks (kRows 8): block (eight rows, kv head[, split]) of
//   eight warps, warp r row r, every head.
//   Decode and verification rows on Volta (kRows 1): block (row group, kv head, split) of four
//   warps a row, warp 4 i + h row i's head h. A group is one row or, with a.row_group, up to that
//   many consecutive rows of one sequence (row_group_bounds), for which the tiles pass through
//   shared memory once; each row reads the tiles of its own split as a group of one row does. The
//   other tiers run these rows on tensor cores (decode_attention_kernel, below), and their images
//   carry no code for kRows 1.
constexpr int kTile = 16;
constexpr int kSplitTiles = 4; // the fewest tiles a split reads

__device__ __forceinline__ int active_splits(int keys, int splits) {
    return min(splits, max(1, (keys + kSplitTiles * kTile - 1) / (kSplitTiles * kTile)));
}

// Group g's rows [t0, t1): consecutive rows of one sequence, at most `group_rows` of them, the
// groups in row order (group_rows 1: row g alone). False: the call has fewer groups.
__device__ __forceinline__ bool row_group_bounds(const Rows& r, int group_rows, int g, int& t0,
                                                 int& t1) {
    if (group_rows <= 1) {
        t0 = g;
        t1 = g + 1;
        return g < r.tokens;
    }
    for (int t = 1, begin = 0, count = 0; t <= r.tokens; ++t) {
        if (t == r.tokens || t - begin == group_rows ||
            row_sequence(r, t) != row_sequence(r, begin)) {
            if (count == g) {
                t0 = begin;
                t1 = t;
                return true;
            }
            ++count;
            begin = t;
        }
    }
    return false;
}

// The sums of 16 per-lane values v[k] over the warp, by halving exchanges: afterwards lanes 2j and
// 2j + 1 both hold the total of key (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) +
// (lane & 2 ? 1 : 0).
// One exchange of key_reduce16: lanes with bit 2 Width send v[i] and keep v[i + Width], the others
// the reverse, for i < Width.
template <int Width>
__device__ __forceinline__ void key_exchange(float (&v)[16], int lane) {
    const bool upper = (lane & (2 * Width)) != 0;
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        const float send = upper ? v[i] : v[i + Width];
        const float keep = upper ? v[i + Width] : v[i];
        v[i]             = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 2 * Width);
    }
}

// Each width a template argument: as a loop variable, the inner loop's trip count was unknown when
// the compiler unrolled it, so it stayed a loop over v in local memory.
__device__ __forceinline__ float key_reduce16(float (&v)[16], int lane) {
    key_exchange<8>(v, lane);
    key_exchange<4>(v, lane);
    key_exchange<2>(v, lane);
    key_exchange<1>(v, lane);
    return v[0] + __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
}

// Whether row t sees the key at physical position `key`, and its distance.
__device__ __forceinline__ bool sees(const AttentionArgs& a, int t, int key, int& distance) {
    const Rows& r = a.rows;
    const int position = r.positions[t];
    int logical        = key;
    if (r.chunk && key >= r.first) {
        const int row = key - r.first;
        if (row > t) { return false; }
        if (r.starts != nullptr && row >= r.shared && r.starts[row] != r.starts[t]) { return false; }
        logical = r.positions[row];
    } else if (key > position) {
        return false;
    }
    distance = position - logical;
    return distance >= 0 && (a.window == 0 || distance < a.window);
}

// The physical key positions [lo, hi] rows [t0, t1) read.
__device__ __forceinline__ void key_range(const AttentionArgs& a, int t0, int t1, int& lo, int& hi) {
    if (a.uniform) {
        hi = a.rows.positions[a.rows.tokens - 1];
        lo = a.window != 0 ? max(0, hi - a.window + 1) : 0;
        return;
    }
    lo = INT_MAX;
    hi = 0;
    for (int t = t0; t < t1; ++t) {
        const int position = a.rows.positions[t];
        lo = min(lo, a.window != 0 ? max(0, position - a.window + 1) : 0);
        hi = max(hi, physical(a.rows, t));
    }
}

// The far field of a full visit's prompt chunk: for the rows [g, g + kFarRows), the keys [0, end)
// before the chunk that lie at least `extent` positions before every row's logical position, so
// every row of the group sees each of them, and none with a relative bias; `end` is a whole number
// of kFarKeys tiles. Each warp computes it (all lanes taking part) from the group's positions.
constexpr int kFarRows = 32;
constexpr int kFarKeys = 32;

__device__ __forceinline__ int far_end(const AttentionArgs& a, int g) {
    const int t = g + (threadIdx.x & 31);
    int p       = t < a.rows.tokens ? a.rows.positions[t] : INT_MAX;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { p = min(p, __shfl_xor_sync(0xFFFFFFFFu, p, o)); }
    const int end = min(a.rows.first, p - a.extent + 1);
    return end <= 0 ? 0 : end / kFarKeys * kFarKeys;
}

// The keys [begin, end) that split `split` of the rows [t0, t1) reads, none before `from`; false
// when the rows use fewer splits (split_rows: as many as their keys need, else one).
__device__ __forceinline__ bool split_keys(const AttentionArgs& a, int t0, int t1, int from,
                                           bool split_rows, int split, int& begin, int& end) {
    int lo = 0, hi = 0;
    key_range(a, t0, t1, lo, hi);
    lo               = max(lo, from);
    const int keys   = hi + 1 - lo;
    const int active = split_rows ? active_splits(keys, a.splits) : 1;
    const int chunk  = ((keys + active - 1) / active + kTile - 1) / kTile * kTile;
    begin            = lo + split * chunk;
    end              = min(hi + 1, begin + chunk);
    return split < active;
}

// kFar: a prompt chunk whose far field far_attention_kernel computed (a.far): its rows start from
// those states and read the keys after the far field. A separate instantiation keeps the other
// calls' kernels free of that code.
// Wide: the planes of fp8, nvfp4, k8v4, rk4v4-e8 or rk2v4-e8 (kv_codec.cuh's plane_word).
template <int kRows, bool kFar = false, bool Wide = false>
__global__ void __launch_bounds__(kRows == 1 ? 128 * kMaxRowGroup : 256)
    attention_kernel(AttentionArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int kWarps = kRows == 1 ? 4 * kMaxRowGroup : 8;
#if defined(__CUDA_ARCH__)
    if constexpr (kRows == 1 && !kVoltaImage) { return; } // Volta's route only
#endif
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group   = a.query_heads / a.kv_heads;
    const int kv_head = blockIdx.y;
    int t0 = 0, t1 = 0;
    if constexpr (kRows == 1) {
        if (!row_group_bounds(a.rows, a.row_group, int(blockIdx.x), t0, t1)) { return; }
    } else {
        t0 = blockIdx.x * kRows;
        t1 = min(a.rows.tokens, t0 + kRows);
    }
    const int t       = kRows == 1 ? t0 + warp / 4 : t0 + warp;
    const int head_w  = kRows == 1 ? warp % 4 : 0;
    const bool in_row = t < t1;
    const bool row_ok = in_row && (kRows != 1 || head_w < group);
    const int heads   = kRows == 1 ? 1 : group;
    const int head0   = kv_head * group + head_w;
    // A prompt chunk of a full visit with its far field done: the keys after it.
    int far = 0;
    if constexpr (kFar) { far = far_end(a, t0 / kFarRows * kFarRows); }
    const int split = int(blockIdx.z);
    // The row's keys [begin, end) of its split (every row's, kRows 8), and the tiles [first, last)
    // the block loads for its rows.
    int begin = 0, end = 0, first = INT_MAX, last = 0;
    bool active = false;
    if constexpr (kRows == 1) {
        active = in_row && split_keys(a, t, t + 1, far, true, split, begin, end);
        bool any = false;
        for (int r = t0; r < t1; ++r) {
            int b = 0, e = 0;
            if (split_keys(a, r, r + 1, far, true, split, b, e)) {
                any = true;
                if (b < e) {
                    first = min(first, b);
                    last  = max(last, e);
                }
            }
        }
        if (!any) { return; }
    } else {
        active = split_keys(a, t0, t1, far, a.uniform, split, begin, end);
        if (!active) { return; }
        first = begin;
        last  = end;
    }

    __shared__ __align__(16) __half k_s[kTile][kD];
    __shared__ __align__(16) __half v_s[kTile][kD];
    // A decode warp holds one head's relative features; a prompt warp every head's.
    constexpr int kRelHeads = kRows == 1 ? 1 : kMaxGroup;
    __shared__ float r_s[kWarps][kRelHeads][kRel];

    float q_r[kMaxGroup][4], acc[kMaxGroup][4], m[kMaxGroup], l[kMaxGroup];
#pragma unroll
    for (int h = 0; h < kMaxGroup; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[h][j] = 0.0f;
            q_r[h][j] = 0.0f;
        }
        if (row_ok && h < heads) {
            const std::int64_t at = std::int64_t(t) * a.query_heads + head0 + h;
            const float4 q = reinterpret_cast<const float4*>(a.q + at * kD)[lane];
            q_r[h][0] = q.x * a.scale;
            q_r[h][1] = q.y * a.scale;
            q_r[h][2] = q.z * a.scale;
            q_r[h][3] = q.w * a.scale;
            if (lane < kRel && a.r != nullptr) { r_s[warp][h % kRelHeads][lane] = a.r[at * kRel + lane]; }
            if (kFar && far > 0) {
                const std::int64_t n = std::int64_t(a.rows.tokens) * a.query_heads;
                const float4 o = reinterpret_cast<const float4*>(a.far + at * kD)[lane];
                acc[h][0] = o.x;
                acc[h][1] = o.y;
                acc[h][2] = o.z;
                acc[h][3] = o.w;
                m[h] = a.far[n * kD + 2 * at];
                l[h] = a.far[n * kD + 2 * at + 1];
            }
        }
    }
    const int sequence = row_sequence(a.rows, t0);
    const std::int64_t base = std::int64_t(sequence) * a.seq_stride +
                              std::int64_t(kv_head) * a.head_stride;
    // After the score butterfly lanes 2j and 2j + 1 hold key `lane_key`; each computes half of its
    // relative bias.
    const int lane_key = ((lane & 16) ? 8 : 0) + ((lane & 8) ? 4 : 0) + ((lane & 4) ? 2 : 0) +
                         ((lane & 2) ? 1 : 0);
    const int half = lane & 1;
    for (int tile = first; tile < last; tile += kTile) {
        const int count = min(kTile, last - tile);
        __syncthreads();
        for (int w = threadIdx.x; w < 2 * kTile * (kD / 8); w += blockDim.x) {
            const int matrix = w / (kTile * (kD / 8));
            const int rest   = w % (kTile * (kD / 8));
            const int r = rest / (kD / 8), c = rest % (kD / 8);
            uint4 word = make_uint4(0, 0, 0, 0);
            const KvPlaneView& plane = matrix == 0 ? a.k_plane : a.v_plane;
            if (r < count) {
                const int p    = tile + r;
                const int slot = a.ring != 0 ? p % a.ring : p;
                if (plane.coding != KvCoding::F16) {
                    const std::int64_t codes_row =
                        kv_plane_offset(plane, sequence, kv_head, slot, plane.code_seq,
                                        plane.code_head, plane.code_row, plane.code_page);
                    const std::int64_t scales_row =
                        kv_plane_offset(plane, sequence, kv_head, slot, plane.scale_seq,
                                        plane.scale_head, plane.scale_row, plane.scale_page);
                    word = plane_word<Wide>(plane, plane.codes + codes_row,
                                            plane.scales + scales_row, c);
                } else {
                    const __half* cache = matrix == 0 ? a.k_cache : a.v_cache;
                    word = *reinterpret_cast<const uint4*>(cache + base + std::int64_t(slot) * kD + c * 8);
                }
            }
            *reinterpret_cast<uint4*>(matrix == 0 ? &k_s[r][c * 8] : &v_s[r][c * 8]) = word;
        }
        __syncthreads();
        if (!row_ok || !active || tile < begin || tile >= end) { continue; }
        int distance = 0;
        const bool visible =
            lane_key < min(kTile, end - tile) && (a.uniform || sees(a, t, tile + lane_key, distance));
        const bool biased  = visible && !a.uniform && distance < a.extent;
#pragma unroll
        for (int h = 0; h < kMaxGroup; ++h) {
            if (h >= heads) { continue; }
            float part[kTile];
#pragma unroll
            for (int kk = 0; kk < kTile; ++kk) {
                const uint2 w = *reinterpret_cast<const uint2*>(&k_s[kk][4 * lane]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                part[kk] = q_r[h][0] * f0.x + q_r[h][1] * f0.y + q_r[h][2] * f1.x + q_r[h][3] * f1.y;
            }
            const float dot = key_reduce16(part, lane);
            float bias = 0.0f;
            if (biased) {
                const float* row = a.table + std::int64_t(distance) * kRel + 8 * half;
#pragma unroll
                for (int c = 0; c < 8; ++c) { bias += r_s[warp][h % kRelHeads][8 * half + c] * row[c]; }
            }
            bias += __shfl_xor_sync(0xFFFFFFFFu, bias, 1);
            const float sc     = visible ? dot + bias : -INFINITY;
            const float m_tile = warp_max(sc);
            const float m_new  = fmaxf(m[h], m_tile);
            if (m_new == -INFINITY) { continue; }
            const float scale = expf(m[h] - m_new);
            const float p     = visible ? expf(sc - m_new) : 0.0f;
            // Every key's probability sits on two lanes.
            l[h] = l[h] * scale + 0.5f * warp_sum(p);
            m[h] = m_new;
#pragma unroll
            for (int j = 0; j < 4; ++j) { acc[h][j] *= scale; }
#pragma unroll
            for (int kk = 0; kk < kTile; ++kk) {
                const int src = ((kk & 8) ? 16 : 0) | ((kk & 4) ? 8 : 0) | ((kk & 2) ? 4 : 0) |
                                ((kk & 1) ? 2 : 0);
                const float pk = __shfl_sync(0xFFFFFFFFu, p, src);
                const uint2 w = *reinterpret_cast<const uint2*>(&v_s[kk][4 * lane]);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                acc[h][0] += pk * f0.x;
                acc[h][1] += pk * f0.y;
                acc[h][2] += pk * f1.x;
                acc[h][3] += pk * f1.y;
            }
        }
    }
    if (!row_ok || !active) { return; }
    const int width = a.query_heads * kD;
#pragma unroll
    for (int h = 0; h < kMaxGroup; ++h) {
        if (h >= heads) { continue; }
        const int head = head0 + h;
        if (a.splits > 1) {
            // Partials: [B][Hq][splits] rows of D, then [B][Hq][splits] (m, l) pairs.
            const std::int64_t rows = std::int64_t(a.rows.tokens) * a.query_heads * a.splits;
            const std::int64_t row  = (std::int64_t(t) * a.query_heads + head) * a.splits + split;
            *reinterpret_cast<float4*>(a.partial + row * kD + 4 * lane) =
                make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            if (lane == 0) {
                a.partial[rows * kD + 2 * row]     = m[h];
                a.partial[rows * kD + 2 * row + 1] = l[h];
            }
            continue;
        }
        const float sink = a.sinks != nullptr ? a.sinks[std::int64_t(t) * a.sink_stride + head]
                                              : -INFINITY;
        const float top  = fmaxf(m[h], sink);
        const float w    = expf(m[h] - top);
        const float inv  = 1.0f / (l[h] * w + expf(sink - top));
        float4 g         = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (a.gate != nullptr) {
            const float4 x = reinterpret_cast<const float4*>(
                a.gate + std::int64_t(t) * a.gate_stride + head * kD)[lane];
            g = make_float4(sigmoidf(x.x), sigmoidf(x.y), sigmoidf(x.z), sigmoidf(x.w));
        }
        const float4 y = make_float4(acc[h][0] * w * inv * g.x, acc[h][1] * w * inv * g.y,
                                     acc[h][2] * w * inv * g.z, acc[h][3] * w * inv * g.w);
        if (a.out_q.qs != nullptr) {
            store_q8x4(a.out_q, width, t, head * (kD / 4) + lane, y, true);
        } else {
            store_bf16x4(a.out + std::int64_t(t) * width + head * kD + 4 * lane, y);
        }
    }
}

// Block (head, row): merges the splits of one query head and its sink, thread d the output's
// dimension d. Every split counts with weight exp(m_s - M), the sink as a key without a value:
// M = max(max_s m_s, sink), l = sum_s l_s exp(m_s - M) + exp(sink - M). Thread d also holds the
// splits d + 128 j, whose weights it sums before the block's sum.
constexpr int kCombineThreads = kD;
constexpr int kMaxSplits      = 4 * kCombineThreads;

__global__ void attention_combine_kernel(AttentionArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int head = blockIdx.x, t = blockIdx.y;
    const int d    = threadIdx.x;
    const std::int64_t rows  = std::int64_t(a.rows.tokens) * a.query_heads * a.splits;
    const std::int64_t first = (std::int64_t(t) * a.query_heads + head) * a.splits;
    int lo = 0, hi = 0;
    key_range(a, t, t + 1, lo, hi);
    const int active = active_splits(hi + 1 - lo, a.splits);
    __shared__ float weight[kMaxSplits];
    __shared__ float max_s, inv_l;
    float ms[kMaxSplits / kCombineThreads];
    float m_local = -INFINITY;
#pragma unroll
    for (int j = 0; j < kMaxSplits / kCombineThreads; ++j) {
        const int sp = d + j * kCombineThreads;
        ms[j]   = sp < active ? a.partial[rows * kD + 2 * (first + sp)] : -INFINITY;
        m_local = fmaxf(m_local, ms[j]);
    }
    const float m = warp_max(m_local);
    if ((threadIdx.x & 31) == 0) { weight[threadIdx.x >> 5] = m; }
    __syncthreads();
    const float sink =
        a.sinks != nullptr ? a.sinks[std::int64_t(t) * a.sink_stride + head] : -INFINITY;
    if (threadIdx.x == 0) {
        float all = sink;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) { all = fmaxf(all, weight[w]); }
        max_s = all;
    }
    __syncthreads();
    float l_s = 0.0f;
    float w_s[kMaxSplits / kCombineThreads];
#pragma unroll
    for (int j = 0; j < kMaxSplits / kCombineThreads; ++j) {
        const int sp = d + j * kCombineThreads;
        w_s[j]       = ms[j] != -INFINITY ? expf(ms[j] - max_s) : 0.0f;
        l_s += w_s[j] != 0.0f ? a.partial[rows * kD + 2 * (first + sp) + 1] * w_s[j] : 0.0f;
    }
    const float l = block_sum(l_s);
#pragma unroll
    for (int j = 0; j < kMaxSplits / kCombineThreads; ++j) { weight[d + j * kCombineThreads] = w_s[j]; }
    if (threadIdx.x == 0) { inv_l = 1.0f / (l + expf(sink - max_s)); }
    __syncthreads();
    float o = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = weight[s];
        if (w != 0.0f) { o += a.partial[(first + s) * kD + d] * w; }
    }
    const float g = a.gate != nullptr
                        ? sigmoidf(a.gate[std::int64_t(t) * a.gate_stride + head * kD + d])
                        : 1.0f;
    const float y = o * inv_l * g;
    const int width = a.query_heads * kD, at = head * kD + d;
    if (a.out_q.qs == nullptr) {
        a.out[std::int64_t(t) * width + at] = __float2bfloat16(y);
        return;
    }
    // One warp holds 32 consecutive values: one q8_1 block of the output projection's input.
    float amax = fabsf(y), sum = y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float dq = amax / 127.0f;
    a.out_q.qs[std::int64_t(t) * width + at] =
        amax == 0.0f ? 0 : static_cast<std::int8_t>(roundf(y / dq));
    if ((threadIdx.x & 31) == 0) {
        a.out_q.ds[std::int64_t(t) * (width / 32) + at / 32] =
            make_half2(__float2half(dq), __float2half(sum));
    }
}

// The far field's softmax states (far_end): block (Groups groups of kFarRows rows, KV head) of
// 2 Groups warps per query head of the KV head, warp w head w / (2 Groups) over rows
// 16 (w % (2 Groups)) .. + 16 of the block's 32 Groups. Each group keeps its own far_end: the block
// streams the tiles of the largest end, and a warp computes only the tiles of its group's, so every
// row reads the keys and rounds the products it would in a block of its group alone; the groups
// share each tile's loads and decoding. Q (scaled) and the probabilities enter the MMAs as F16, K
// and V as the attention reads them (F16, or a plane's chunks decoded to F16); scores, softmax and
// sums stay FP32. A plane's next tile stays in registers as its stored bits while the block
// computes the current one, and is decoded as it enters shared memory. Writes (acc, m, l) of each
// row and head to a.far in attention_workspace_floats(T, query_heads, 1)'s layout.
constexpr int kFarPad = kD + 8; // halves per shared row: 272 bytes keep the ldmatrix rows apart

__device__ __forceinline__ unsigned half2_bits(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const unsigned*>(&h);
}

// Two groups: one block a multiprocessor, three warps to each scheduler; its 34 KiB of shared
// memory fits Turing's 64 KiB too. One group (Volta's small calls, far_attention): two blocks a
// multiprocessor.
template <int Group, int Groups, bool Wide = false>
__global__ void __launch_bounds__(64 * Group * Groups, 2 / Groups)
    far_attention_kernel(AttentionArgs a) {
    static_assert(Groups == 1 || Groups == 2);
    ninfer::pdl::arch_enter();
    constexpr int kThreads = 64 * Group * Groups;
    constexpr int kWords   = 2 * kFarKeys * (kD / 8); // uint4 words of a K and V tile
    constexpr int kPer     = (kWords + kThreads - 1) / kThreads;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int kv_head = blockIdx.y;
    const int g       = blockIdx.x * (Groups * kFarRows);
    const int end0    = far_end(a, g);
    const int end1    = Groups == 2 && g + kFarRows < a.rows.tokens ? far_end(a, g + kFarRows) : 0;
    const int end     = max(end0, end1);
    if (end == 0) { return; }
    const int quarter   = warp % (2 * Groups);
    const int own_tiles = (quarter < 2 ? end0 : end1) / kFarKeys; // this warp's group's tiles
    const int head      = kv_head * Group + warp / (2 * Groups);
    const int r0        = g + 16 * quarter;
    const int sequence  = row_sequence(a.rows, g);
    const std::int64_t base =
        std::int64_t(sequence) * a.seq_stride + std::int64_t(kv_head) * a.head_stride;

    __shared__ __align__(16) __half k_s[2][kFarKeys][kFarPad];
    __shared__ __align__(16) __half v_s[2][kFarKeys][kFarPad];

    uint4 words[kPer];
    const auto fetch = [&](int tile) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int w = int(threadIdx.x) + i * kThreads;
            words[i]    = make_uint4(0, 0, 0, 0);
            if (kWords % kThreads != 0 && w >= kWords) { continue; }
            const int matrix = w / (kFarKeys * (kD / 8));
            const int rest   = w % (kFarKeys * (kD / 8));
            const int r = rest / (kD / 8), c = rest % (kD / 8);
            const int p    = tile * kFarKeys + r;
            const int slot = a.ring != 0 ? p % a.ring : p;
            const KvPlaneView& plane = matrix == 0 ? a.k_plane : a.v_plane;
            if (plane.coding != KvCoding::F16) {
                const std::int64_t codes_row =
                    kv_plane_offset(plane, sequence, kv_head, slot, plane.code_seq, plane.code_head,
                                    plane.code_row, plane.code_page);
                const std::int64_t scales_row =
                    kv_plane_offset(plane, sequence, kv_head, slot, plane.scale_seq,
                                    plane.scale_head, plane.scale_row, plane.scale_page);
                words[i] = plane_bits<Wide>(plane, plane.codes + codes_row, plane.scales + scales_row, c);
            } else {
                const __half* cache = matrix == 0 ? a.k_cache : a.v_cache;
                words[i] = *reinterpret_cast<const uint4*>(cache + base +
                                                            std::int64_t(slot) * kD + c * 8);
            }
        }
    };
    const auto put = [&](int buffer) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int w = int(threadIdx.x) + i * kThreads;
            if (kWords % kThreads != 0 && w >= kWords) { continue; }
            const int matrix = w / (kFarKeys * (kD / 8));
            const int rest   = w % (kFarKeys * (kD / 8));
            const int r = rest / (kD / 8), c = rest % (kD / 8);
            const KvPlaneView& plane = matrix == 0 ? a.k_plane : a.v_plane;
            __half* to = matrix == 0 ? &k_s[buffer][r][c * 8] : &v_s[buffer][r][c * 8];
            *reinterpret_cast<uint4*>(to) =
                plane.coding != KvCoding::F16 ? plane_decode<Wide>(plane, words[i]) : words[i];
        }
    };

    // Q's A fragments: rows r0 + gid (+ 8), dimensions 16 ks + 2 tid4 (+ 8).
    unsigned qf[kD / 16][4];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + gid + (i & 1) * 8;
            const int dim = 16 * ks + 2 * tid4 + (i >> 1) * 8;
            float2 q      = make_float2(0.0f, 0.0f);
            if (row < a.rows.tokens) {
                q = *reinterpret_cast<const float2*>(
                    a.q + (std::int64_t(row) * a.query_heads + head) * kD + dim);
            }
            qf[ks][i] = half2_bits(q.x * a.scale, q.y * a.scale);
        }
    }
    float o[kD / 8][4];
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f; }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

    const int tiles = end / kFarKeys;
    fetch(0);
    put(0);
    __syncthreads();
    for (int tile = 0; tile < tiles; ++tile) {
        const int buffer = tile & 1;
        if (tile + 1 < tiles) { fetch(tile + 1); }
        if (tile < own_tiles) { // this warp's group reads this tile
            // S = Q K^T over the tile's 32 keys: n-tile j holds keys 8 j .. 8 j + 7.
            float sc[kFarKeys / 8][4];
#pragma unroll
            for (int j = 0; j < kFarKeys / 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            }
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
                for (int jp = 0; jp < kFarKeys / 16; ++jp) {
                    const int key = 8 * (2 * jp + (lane >> 4)) + (lane & 7);
                    const int dim = 16 * ks + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1, b2, b3;
                    ops::ldmatrix_x4(b0, b1, b2, b3, ops::smem_addr(&k_s[buffer][key][dim]));
                    ops::mma_f16(sc[2 * jp][0], sc[2 * jp][1], sc[2 * jp][2], sc[2 * jp][3],
                                 qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                    ops::mma_f16(sc[2 * jp + 1][0], sc[2 * jp + 1][1], sc[2 * jp + 1][2],
                                 sc[2 * jp + 1][3], qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b2,
                                 b3);
                }
            }
            // Online softmax of rows gid (elements 0, 1) and gid + 8 (2, 3), over the quad.
            float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < kFarKeys / 8; ++j) {
                top[0] = fmaxf(top[0], fmaxf(sc[j][0], sc[j][1]));
                top[1] = fmaxf(top[1], fmaxf(sc[j][2], sc[j][3]));
            }
            float corr[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                top[i]            = fmaxf(top[i], __shfl_xor_sync(0xFFFFFFFFu, top[i], 1));
                top[i]            = fmaxf(top[i], __shfl_xor_sync(0xFFFFFFFFu, top[i], 2));
                const float m_new = fmaxf(m[i], top[i]);
                corr[i]           = expf(m[i] - m_new);
                m[i]              = m_new;
            }
#pragma unroll
            for (int j = 0; j < kFarKeys / 8; ++j) {
                sc[j][0] = expf(sc[j][0] - m[0]);
                sc[j][1] = expf(sc[j][1] - m[0]);
                sc[j][2] = expf(sc[j][2] - m[1]);
                sc[j][3] = expf(sc[j][3] - m[1]);
                sum[0] += sc[j][0] + sc[j][1];
                sum[1] += sc[j][2] + sc[j][3];
            }
            l[0] = l[0] * corr[0] + sum[0];
            l[1] = l[1] * corr[1] + sum[1];
#pragma unroll
            for (int n = 0; n < kD / 8; ++n) {
                o[n][0] *= corr[0];
                o[n][1] *= corr[0];
                o[n][2] *= corr[1];
                o[n][3] *= corr[1];
            }
            // O += P V: k16 step s over keys 16 s .. 16 s + 15 (n-tiles 2 s and 2 s + 1 of S).
#pragma unroll
            for (int s16 = 0; s16 < kFarKeys / 16; ++s16) {
                const unsigned p0 = half2_bits(sc[2 * s16][0], sc[2 * s16][1]);
                const unsigned p1 = half2_bits(sc[2 * s16][2], sc[2 * s16][3]);
                const unsigned p2 = half2_bits(sc[2 * s16 + 1][0], sc[2 * s16 + 1][1]);
                const unsigned p3 = half2_bits(sc[2 * s16 + 1][2], sc[2 * s16 + 1][3]);
#pragma unroll
                for (int n2 = 0; n2 < kD / 16; ++n2) {
                    const int key = 16 * s16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int dim = 8 * (2 * n2 + (lane >> 4));
                    unsigned v0, v1, v2, v3;
                    ops::ldmatrix_x4_t(v0, v1, v2, v3, ops::smem_addr(&v_s[buffer][key][dim]));
                    ops::mma_f16(o[2 * n2][0], o[2 * n2][1], o[2 * n2][2], o[2 * n2][3], p0, p1, p2,
                                 p3, v0, v1);
                    ops::mma_f16(o[2 * n2 + 1][0], o[2 * n2 + 1][1], o[2 * n2 + 1][2],
                                 o[2 * n2 + 1][3], p0, p1, p2, p3, v2, v3);
                }
            }
        }
        if (tile + 1 < tiles) { put(buffer ^ 1); }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xFFFFFFFFu, l[i], 1);
        l[i] += __shfl_xor_sync(0xFFFFFFFFu, l[i], 2);
    }
    if (own_tiles == 0) { return; } // this warp's group has no far field
    const std::int64_t n = std::int64_t(a.rows.tokens) * a.query_heads;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = r0 + gid + 8 * i;
        if (row >= a.rows.tokens) { continue; }
        const std::int64_t at = std::int64_t(row) * a.query_heads + head;
#pragma unroll
        for (int nt = 0; nt < kD / 8; ++nt) {
            *reinterpret_cast<float2*>(a.far + at * kD + 8 * nt + 2 * tid4) =
                make_float2(o[nt][2 * i], o[nt][2 * i + 1]);
        }
        if (tid4 == 0) {
            a.far[n * kD + 2 * at]     = m[i];
            a.far[n * kD + 2 * at + 1] = l[i];
        }
    }
}

// ---- A prompt chunk's near field on tensor cores -----------------------------------------------
// Block (group of kFarRows rows, KV head) of two warps per query head of the KV head, warp w
// head w / 2 over rows 16 (w % 2) .. + 16 of the group. The keys some row of the group sees (from
// its window's start, or from the far field's end with kFar, through the group's last row) pass
// through shared memory in tiles of 32, decoded as the other kernels decode them.
// A score sums Q (scaled) against K on tensor cores in two parts, Q rounded to F16 and its
// remainder times 2^12 rounded again (about 22 bits of Q), plus the relative bias r . table[d]:
// where the group's rows and the tile's keys lie at consecutive positions, the 63 distances the
// tile spans come from MMAs over R and the table slice, each split the same way, through a band in
// shared memory (a warp's 16 rows against 47 distances); otherwise each biased score sums its 16
// products in FP32. Masks, the online softmax and the sums stay FP32; the probabilities enter P V
// as F16. With kFar the rows start from the far field's states. Volta keeps attention_kernel<8>.
constexpr float kRemainder = 4096.0f, kRemainderInverse = 1.0f / 4096.0f;
// A warp's distances in a tile: i - j + 31 for its rows i < 16 and the keys j < 32.
constexpr int kNearBand = 47;
// The group's distances in a tile (63 used).
constexpr int kNearSlice = kFarRows + kFarKeys;
// Halves per slice row: 48 bytes keep a fragment's rows apart.
constexpr int kNearRel = kRel + 8;
// Floats per band column: the band's MMA stores and the score reads fall in 32 distinct banks.
constexpr int kNearBandRows = 20;

template <int Group>
struct NearShared {
    __half k[kFarKeys][kFarPad];
    __half v[kFarKeys][kFarPad];
    __half slice_hi[kNearSlice][kNearRel];
    __half slice_lo[kNearSlice][kNearRel];
    float band[2 * Group][kNearBand][kNearBandRows];
    int key_logical[kFarKeys]; // INT_MAX: no key
    int key_row[kFarKeys];     // the key's chunk row, -1 for a cached key
    int key_start[kFarKeys];   // the branch start of a chunk key past `shared`, else -1
    int band_ok;               // the tile's keys consecutive (and the group's rows)
};

// The first and the last key the rows [g, g + kFarRows) read, from `from` on, and whether their
// logical positions are consecutive; by every lane of the warp.
__device__ __forceinline__ void near_range(const AttentionArgs& a, int g, int from, int& lo,
                                           int& hi,
                                           bool& consecutive) {
    const int lane = threadIdx.x & 31;
    const int t    = g + lane;
    const bool in  = t < a.rows.tokens;
    const int p0   = a.rows.positions[g];
    const int p    = in ? a.rows.positions[t] : p0 + lane;
    int l = in ? (a.window != 0 ? max(0, p - a.window + 1) : 0) : INT_MAX;
    int h = in ? physical(a.rows, t) : 0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        l = min(l, __shfl_xor_sync(0xFFFFFFFFu, l, o));
        h = max(h, __shfl_xor_sync(0xFFFFFFFFu, h, o));
    }
    lo          = max(l, from);
    hi          = h;
    consecutive = __all_sync(0xFFFFFFFFu, p == p0 + lane);
}

template <int Group, bool kFar, bool Wide = false>
__global__ void __launch_bounds__(64 * Group) near_attention_kernel(AttentionArgs a) {
    ninfer::pdl::arch_enter();
    if constexpr (kVoltaImage) { return; } // Volta runs attention_kernel<8>
    constexpr int kThreads = 64 * Group;
    constexpr int kWords   = 2 * kFarKeys * (kD / 8);
    constexpr int kPer     = (kWords + kThreads - 1) / kThreads;
    __shared__ __align__(16) NearShared<Group> sm;
    static_assert(sizeof(NearShared<Group>) <= 48 * 1024, "static shared memory");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int kv_head = blockIdx.y;
    const int g       = blockIdx.x * kFarRows;
    const int head    = kv_head * Group + warp / 2;
    const int r0      = g + 16 * (warp & 1);
    const int sequence = row_sequence(a.rows, g);
    const std::int64_t base = std::int64_t(sequence) * a.seq_stride +
                              std::int64_t(kv_head) * a.head_stride;
    int far = 0;
    if constexpr (kFar) { far = far_end(a, g); }
    int lo = 0, hi = 0;
    bool rows_consecutive = false;
    near_range(a, g, far, lo, hi, rows_consecutive);
    const int p_g = a.rows.positions[g];

    // The tile's K and V words (a plane's stored bits), staged in registers while the block
    // computes the tile before.
    uint4 words[kPer];
    const auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int w = int(threadIdx.x) + i * kThreads;
            words[i]    = make_uint4(0, 0, 0, 0);
            if (kWords % kThreads != 0 && w >= kWords) { continue; }
            const int matrix = w / (kFarKeys * (kD / 8));
            const int rest   = w % (kFarKeys * (kD / 8));
            const int r = rest / (kD / 8), c = rest % (kD / 8);
            const int p = k0 + r;
            if (p > hi) { continue; } // past the group's keys: zeros, never unwritten slots
            const int slot = a.ring != 0 ? p % a.ring : p;
            const KvPlaneView& plane = matrix == 0 ? a.k_plane : a.v_plane;
            if (plane.coding != KvCoding::F16) {
                const std::int64_t codes_row =
                    kv_plane_offset(plane, sequence, kv_head, slot, plane.code_seq, plane.code_head,
                                    plane.code_row, plane.code_page);
                const std::int64_t scales_row =
                    kv_plane_offset(plane, sequence, kv_head, slot, plane.scale_seq,
                                    plane.scale_head, plane.scale_row, plane.scale_page);
                words[i] = plane_bits<Wide>(plane, plane.codes + codes_row, plane.scales + scales_row, c);
            } else {
                const __half* cache = matrix == 0 ? a.k_cache : a.v_cache;
                words[i] = *reinterpret_cast<const uint4*>(cache + base +
                                                            std::int64_t(slot) * kD + c * 8);
            }
        }
    };
    // The staged words into shared memory (a plane's decoded), with the tile's keys and, where they
    // are consecutive, its slice of the table: distances p_g - logical(k0) - 31 + c for c < 63.
    const auto put = [&](int k0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int w = int(threadIdx.x) + i * kThreads;
            if (kWords % kThreads != 0 && w >= kWords) { continue; }
            const int matrix = w / (kFarKeys * (kD / 8));
            const int rest   = w % (kFarKeys * (kD / 8));
            const int r = rest / (kD / 8), c = rest % (kD / 8);
            const KvPlaneView& plane = matrix == 0 ? a.k_plane : a.v_plane;
            __half* to = matrix == 0 ? &sm.k[r][c * 8] : &sm.v[r][c * 8];
            *reinterpret_cast<uint4*>(to) =
                plane.coding != KvCoding::F16 ? plane_decode<Wide>(plane, words[i]) : words[i];
        }
        const Rows& rows = a.rows;
        const int l0 = k0 >= rows.first ? rows.positions[k0 - rows.first] : k0;
        if (warp == 0) {
            const int k = k0 + lane;
            int logical = INT_MAX, row = -1, start = -1;
            if (k <= hi) {
                if (k >= rows.first) {
                    row     = k - rows.first;
                    logical = rows.positions[row];
                    if (rows.starts != nullptr && row >= rows.shared) { start = rows.starts[row]; }
                } else {
                    logical = k;
                }
            }
            sm.key_logical[lane] = logical;
            sm.key_row[lane]     = row;
            sm.key_start[lane]   = start;
            const bool ok = rows_consecutive && (k > hi || logical == l0 + lane);
            const bool all = __all_sync(0xFFFFFFFFu, ok);
            if (lane == 0) { sm.band_ok = all ? 1 : 0; }
        }
        if (a.extent > 0) {
            const int d0 = p_g - l0 - (kFarKeys - 1);
            for (int e = int(threadIdx.x); e < (kNearSlice - 1) * kRel; e += kThreads) {
                const int c = e / kRel, i = e % kRel;
                const int d = d0 + c;
                const float x = d >= 0 && d < a.extent ? a.table[std::int64_t(d) * kRel + i] : 0.0f;
                const __half h = __float2half_rn(x);
                sm.slice_hi[c][i] = h;
                sm.slice_lo[c][i] = __float2half_rn((x - __half2float(h)) * kRemainder);
            }
        }
    };

    // Q's A fragments, rounded and remainder: rows r0 + gid (+ 8), dimensions 16 ks + 2 tid4 (+ 8).
    unsigned qh[kD / 16][4], ql[kD / 16][4];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + gid + (i & 1) * 8;
            const int dim = 16 * ks + 2 * tid4 + (i >> 1) * 8;
            float2 q      = make_float2(0.0f, 0.0f);
            if (row < a.rows.tokens) {
                q = *reinterpret_cast<const float2*>(
                    a.q + (std::int64_t(row) * a.query_heads + head) * kD + dim);
            }
            const float x = q.x * a.scale, y = q.y * a.scale;
            const __half hx = __float2half_rn(x), hy = __float2half_rn(y);
            qh[ks][i] = half2_bits(__half2float(hx), __half2float(hy));
            ql[ks][i] = half2_bits((x - __half2float(hx)) * kRemainder,
                                   (y - __half2float(hy)) * kRemainder);
        }
    }
    // R's A fragments (rows as Q's, the 16 relative features), rounded and remainder.
    unsigned rh[4] = {0, 0, 0, 0}, rl[4] = {0, 0, 0, 0};
    if (a.extent > 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r0 + gid + (i & 1) * 8;
            const int dim = 2 * tid4 + (i >> 1) * 8;
            float2 r      = make_float2(0.0f, 0.0f);
            if (row < a.rows.tokens) {
                r = *reinterpret_cast<const float2*>(
                    a.r + (std::int64_t(row) * a.query_heads + head) * kRel + dim);
            }
            const __half hx = __float2half_rn(r.x), hy = __float2half_rn(r.y);
            rh[i] = half2_bits(__half2float(hx), __half2float(hy));
            rl[i] = half2_bits((r.x - __half2float(hx)) * kRemainder,
                               (r.y - __half2float(hy)) * kRemainder);
        }
    }
    // This thread's rows: t (the chunk row), its logical position and branch start.
    int row_t[2], pos_t[2], start_t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        row_t[i]   = r0 + gid + 8 * i;
        const bool in = row_t[i] < a.rows.tokens;
        pos_t[i]   = in ? a.rows.positions[row_t[i]] : INT_MIN;
        start_t[i] = in && a.rows.starts != nullptr ? a.rows.starts[row_t[i]] : -1;
    }

    float o[kD / 8][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f; }
    if (kFar && far > 0) {
        const std::int64_t n_all = std::int64_t(a.rows.tokens) * a.query_heads;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (row_t[i] >= a.rows.tokens) { continue; }
            const std::int64_t at = std::int64_t(row_t[i]) * a.query_heads + head;
#pragma unroll
            for (int n = 0; n < kD / 8; ++n) {
                const float2 f =
                    *reinterpret_cast<const float2*>(a.far + at * kD + 8 * n + 2 * tid4);
                o[n][2 * i]     = f.x;
                o[n][2 * i + 1] = f.y;
            }
            m[i] = a.far[n_all * kD + 2 * at];
            l[i] = tid4 == 0 ? a.far[n_all * kD + 2 * at + 1] : 0.0f; // the quad sums l at the end
        }
    }

    const int first_key = lo / kFarKeys * kFarKeys; // far is a whole number of tiles
    fetch(first_key);
    put(first_key);
    __syncthreads();
    for (int k0 = first_key; k0 <= hi; k0 += kFarKeys) {
        const bool more = k0 + kFarKeys <= hi;
        if (more) { fetch(k0 + kFarKeys); }
        // S = Q K^T, the rounded and the remainder parts: n-tile j holds keys 8 j .. 8 j + 7.
        float sc[kFarKeys / 8][4], sl[kFarKeys / 8][4];
#pragma unroll
        for (int j = 0; j < kFarKeys / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
            sl[j][0] = sl[j][1] = sl[j][2] = sl[j][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
            for (int jp = 0; jp < kFarKeys / 16; ++jp) {
                const int key = 8 * (2 * jp + (lane >> 4)) + (lane & 7);
                const int dim = 16 * ks + ((lane >> 3) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ops::ldmatrix_x4(b0, b1, b2, b3, ops::smem_addr(&sm.k[key][dim]));
                ops::mma_f16(sl[2 * jp][0], sl[2 * jp][1], sl[2 * jp][2], sl[2 * jp][3], ql[ks][0],
                             ql[ks][1], ql[ks][2], ql[ks][3], b0, b1);
                ops::mma_f16(sl[2 * jp + 1][0], sl[2 * jp + 1][1], sl[2 * jp + 1][2],
                             sl[2 * jp + 1][3], ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], b2, b3);
                ops::mma_f16(sc[2 * jp][0], sc[2 * jp][1], sc[2 * jp][2], sc[2 * jp][3], qh[ks][0],
                             qh[ks][1], qh[ks][2], qh[ks][3], b0, b1);
                ops::mma_f16(sc[2 * jp + 1][0], sc[2 * jp + 1][1], sc[2 * jp + 1][2],
                             sc[2 * jp + 1][3], qh[ks][0], qh[ks][1], qh[ks][2], qh[ks][3], b2, b3);
            }
        }
#pragma unroll
        for (int j = 0; j < kFarKeys / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { sc[j][e] = fmaf(sl[j][e], kRemainderInverse, sc[j][e]); }
        }
        // The relative bias band: B[i][c] = R[i] . table[d_w - 31 + c], d_w = p(r0) - logical(k0).
        const bool band = sm.band_ok != 0;
        if (band && a.extent > 0) {
#pragma unroll
            for (int nt = 0; nt < (kNearBand + 7) / 8; ++nt) {
                const int c = 16 * (warp & 1) + 8 * nt + gid;
                const __half* hi_row = &sm.slice_hi[c][2 * tid4];
                const __half* lo_row = &sm.slice_lo[c][2 * tid4];
                const unsigned th0   = *reinterpret_cast<const unsigned*>(hi_row);
                const unsigned th1   = *reinterpret_cast<const unsigned*>(hi_row + 8);
                const unsigned tl0   = *reinterpret_cast<const unsigned*>(lo_row);
                const unsigned tl1   = *reinterpret_cast<const unsigned*>(lo_row + 8);
                float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ops::mma_f16(b[0], b[1], b[2], b[3], rh[0], rh[1], rh[2], rh[3], tl0, tl1);
                ops::mma_f16(b[0], b[1], b[2], b[3], rl[0], rl[1], rl[2], rl[3], th0, th1);
#pragma unroll
                for (int e = 0; e < 4; ++e) { b[e] *= kRemainderInverse; }
                ops::mma_f16(b[0], b[1], b[2], b[3], rh[0], rh[1], rh[2], rh[3], th0, th1);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col = 8 * nt + 2 * tid4 + (e & 1);
                    if (col < kNearBand) { sm.band[warp][col][gid + 8 * (e >> 1)] = b[e]; }
                }
            }
            __syncwarp();
        }
        // Masks and biases, then the online softmax of rows gid (elements 0, 1) and gid + 8 (2, 3).
        float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < kFarKeys / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i   = e >> 1;
                const int key = 8 * j + 2 * tid4 + (e & 1);
                const int kr  = sm.key_row[key];
                const int lg  = sm.key_logical[key];
                bool visible  = pos_t[i] != INT_MIN && lg != INT_MAX;
                if (visible && kr >= 0) {
                    visible = kr <= row_t[i] &&
                              (a.rows.starts == nullptr || kr < a.rows.shared ||
                               sm.key_start[key] == start_t[i]);
                }
                const int distance = pos_t[i] - lg;
                visible = visible && distance >= 0 && (a.window == 0 || distance < a.window);
                float s = -INFINITY;
                if (visible) {
                    s = sc[j][e];
                    if (distance < a.extent) {
                        if (band) {
                            s += sm.band[warp][gid + 8 * i - key + kFarKeys - 1][gid + 8 * i];
                        } else {
                            const float* rr =
                                a.r + (std::int64_t(row_t[i]) * a.query_heads + head) * kRel;
                            const float* tr = a.table + std::int64_t(distance) * kRel;
                            float bias = 0.0f;
#pragma unroll
                            for (int c = 0; c < kRel; ++c) { bias = fmaf(rr[c], tr[c], bias); }
                            s += bias;
                        }
                    }
                }
                sc[j][e] = s;
                top[i]   = fmaxf(top[i], s);
            }
        }
        float corr[2], sum[2] = {0.0f, 0.0f}, mt[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xFFFFFFFFu, top[i], 1));
            top[i] = fmaxf(top[i], __shfl_xor_sync(0xFFFFFFFFu, top[i], 2));
            const float m_new = fmaxf(m[i], top[i]);
            corr[i] = m_new == -INFINITY ? 1.0f : expf(m[i] - m_new);
            m[i]    = m_new;
            mt[i]   = m_new == -INFINITY ? 0.0f : m_new;
        }
#pragma unroll
        for (int j = 0; j < kFarKeys / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sc[j][e] = expf(sc[j][e] - mt[e >> 1]); // exp(-inf) = 0 for a masked key
                sum[e >> 1] += sc[j][e];
            }
        }
        l[0] = l[0] * corr[0] + sum[0];
        l[1] = l[1] * corr[1] + sum[1];
#pragma unroll
        for (int n = 0; n < kD / 8; ++n) {
            o[n][0] *= corr[0];
            o[n][1] *= corr[0];
            o[n][2] *= corr[1];
            o[n][3] *= corr[1];
        }
        // O += P V: k16 step s over keys 16 s .. 16 s + 15 (n-tiles 2 s and 2 s + 1 of S).
#pragma unroll
        for (int s16 = 0; s16 < kFarKeys / 16; ++s16) {
            const unsigned p0 = half2_bits(sc[2 * s16][0], sc[2 * s16][1]);
            const unsigned p1 = half2_bits(sc[2 * s16][2], sc[2 * s16][3]);
            const unsigned p2 = half2_bits(sc[2 * s16 + 1][0], sc[2 * s16 + 1][1]);
            const unsigned p3 = half2_bits(sc[2 * s16 + 1][2], sc[2 * s16 + 1][3]);
#pragma unroll
            for (int n2 = 0; n2 < kD / 16; ++n2) {
                const int key = 16 * s16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                const int dim = 8 * (2 * n2 + (lane >> 4));
                unsigned v0, v1, v2, v3;
                ops::ldmatrix_x4_t(v0, v1, v2, v3, ops::smem_addr(&sm.v[key][dim]));
                ops::mma_f16(o[2 * n2][0], o[2 * n2][1], o[2 * n2][2], o[2 * n2][3], p0, p1, p2, p3,
                             v0, v1);
                ops::mma_f16(o[2 * n2 + 1][0], o[2 * n2 + 1][1], o[2 * n2 + 1][2],
                             o[2 * n2 + 1][3], p0, p1, p2, p3, v2, v3);
            }
        }
        __syncthreads();
        if (more) {
            put(k0 + kFarKeys);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xFFFFFFFFu, l[i], 1);
        l[i] += __shfl_xor_sync(0xFFFFFFFFu, l[i], 2);
    }
    // The rows' outputs, as attention_kernel writes them: the sink, the gate, BF16 or q8_1.
    const int width = a.query_heads * kD;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t     = row_t[i];
        const bool live = t < a.rows.tokens;
        const float sink = live && a.sinks != nullptr
                               ? a.sinks[std::int64_t(t) * a.sink_stride + head]
                               : -INFINITY;
        const float top = fmaxf(m[i], sink);
        const float w   = expf(m[i] - top);
        const float inv = 1.0f / (l[i] * w + expf(sink - top));
        float y[kD / 8][2];
#pragma unroll
        for (int n = 0; n < kD / 8; ++n) {
            float2 gx = make_float2(1.0f, 1.0f);
            if (live && a.gate != nullptr) {
                const float2 x = *reinterpret_cast<const float2*>(
                    a.gate + std::int64_t(t) * a.gate_stride + head * kD + 8 * n + 2 * tid4);
                gx = make_float2(sigmoidf(x.x), sigmoidf(x.y));
            }
            y[n][0] = o[n][2 * i] * w * inv * gx.x;
            y[n][1] = o[n][2 * i + 1] * w * inv * gx.y;
        }
        if (a.out_q.qs != nullptr) {
            // q8_1 block b (32 values) is n-tiles 4 b .. 4 b + 3, eight values a lane of the quad.
#pragma unroll
            for (int b = 0; b < kD / 32; ++b) {
                float amax = 0.0f, sum = 0.0f;
#pragma unroll
                for (int n = 4 * b; n < 4 * b + 4; ++n) {
                    amax = fmaxf(amax, fmaxf(fabsf(y[n][0]), fabsf(y[n][1])));
                    sum += y[n][0] + y[n][1];
                }
#pragma unroll
                for (int off = 1; off < 4; off <<= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
                }
                if (!live) { continue; }
                const float d = amax / 127.0f;
#pragma unroll
                for (int n = 4 * b; n < 4 * b + 4; ++n) {
                    char2 c = make_char2(0, 0);
                    if (amax != 0.0f) {
                        c = make_char2(static_cast<signed char>(roundf(y[n][0] / d)),
                                       static_cast<signed char>(roundf(y[n][1] / d)));
                    }
                    *reinterpret_cast<char2*>(a.out_q.qs + std::int64_t(t) * width + head * kD +
                                              8 * n + 2 * tid4) = c;
                }
                if (tid4 == 0) {
                    a.out_q.ds[std::int64_t(t) * (width / 32) + (head * kD) / 32 + b] =
                        make_half2(__float2half(d), __float2half(sum));
                }
            }
        } else if (live) {
#pragma unroll
            for (int n = 0; n < kD / 8; ++n) {
                *reinterpret_cast<__nv_bfloat162*>(a.out + std::int64_t(t) * width + head * kD +
                                                   8 * n + 2 * tid4) =
                    __floats2bfloat162_rn(y[n][0], y[n][1]);
            }
        }
    }
}

// ---- Decode and verification attention on tensor cores ------------------------------------------
// Block (row group, KV head, split) of four warps a row octet: octet o holds kRows (1 or 2) of the
// group's rows, t0 + kRows o + r. For each row the MMAs compute S^T = K Q^T and O^T = V^T P^T with
// the row's query heads as the eight columns, head h in columns 2h and 2h + 1: column 2h its
// scaled query rounded to F16, column 2h + 1 the remainder times 2^12 rounded again, so a score
// sums about 22 bits of Q against K; the probabilities enter the same way (column 2h F16, 2h + 1
// the remainder times 2^12), and scores, softmax and sums stay FP32. K and V go from the cache,
// or a plane's chunks decoded to F16 as the prompt's tile loader decodes them, straight into A
// fragments: in a subtile of 16 consecutive positions lane (g, t) reads keys g and g + 8 at
// dimensions [32 t, 32 t + 32) (MMA step s's k columns 2t, 2t + 1, 2t + 8, 2t + 9 are dimensions
// 32 t + 4 s + 0..3) and keys 2t, 2t + 1, 2t + 8 and 2t + 9 at dimensions [16 g, 16 g + 16) (row
// g of O^T's m-tile m is dimension 16 g + 2m, row g + 8 dimension 16 g + 2m + 1). The lane's
// scores are head t's at keys g and g + 8; two shuffles turn its probabilities into P^T's
// fragment. Subtile s, positions [16 s, 16 s + 16), goes to warp s % 4 of each octet, and the
// block folds its warps' softmax states in warp order. A row's keys, subtiles, MMAs and fold do
// not depend on the other rows of its group, so its output has the bits of a row alone.
constexpr int kOctetWarps = 4;

// Chunks [c0, c0 + N) (eight values each) of a key's row of coding C: their raw words in the
// widest loads the span allows, the scale they share, and each chunk's eight halves: a plane's
// chunk decoded to the values chunk_word gives, or the F16 cache's halves.
template <KvCoding C>
struct RowChunk {
    using K     = ops::kv_row::Chunk<C>;
    using Raw   = typename K::Raw;
    using Scale = typename K::Scale;
    static constexpr int kPerGroup = K::kPerGroup;
    template <int N>
    __device__ static void load(const std::uint8_t* codes, int c0, Raw (&r)[N]) {
        constexpr int bytes = N * K::kBytes;
        const std::uint8_t* p = codes + c0 * K::kBytes;
        if constexpr (bytes % 16 == 0) {
            uint4 w[bytes / 16];
#pragma unroll
            for (int i = 0; i < bytes / 16; ++i) { w[i] = reinterpret_cast<const uint4*>(p)[i]; }
            memcpy(r, w, bytes);
        } else if constexpr (bytes % 8 == 0) {
            uint2 w[bytes / 8];
#pragma unroll
            for (int i = 0; i < bytes / 8; ++i) { w[i] = reinterpret_cast<const uint2*>(p)[i]; }
            memcpy(r, w, bytes);
        } else {
#pragma unroll
            for (int i = 0; i < N; ++i) { r[i] = K::load(codes, c0 + i); }
        }
    }
    __device__ static Scale scale(const std::uint8_t* scales, int c) { return K::scale(scales, c); }
    __device__ static uint4 halves(Raw r, Scale s) {
        float f[8];
        K::decode(r, s, f);
        return ops::kv_row::pack8(f);
    }
};
template <>
struct RowChunk<KvCoding::F16> {
    using Raw   = uint4;
    using Scale = int;
    static constexpr int kPerGroup = 16;
    template <int N>
    __device__ static void load(const std::uint8_t* row, int c0, Raw (&r)[N]) {
#pragma unroll
        for (int i = 0; i < N; ++i) { r[i] = reinterpret_cast<const uint4*>(row)[c0 + i]; }
    }
    __device__ static Scale scale(const std::uint8_t*, int) { return 0; }
    __device__ static uint4 halves(Raw r, Scale) { return r; }
};

// The codes and scales of the key at slot `slot` (F16: its row of halves).
template <KvCoding C>
__device__ __forceinline__ void key_row(const KvPlaneView& plane, const __half* cache,
                                        std::int64_t base, std::int64_t codes0,
                                        std::int64_t scales0, int slot, const std::uint8_t*& codes,
                                        const std::uint8_t*& scales) {
    if constexpr (C == KvCoding::F16) {
        codes  = reinterpret_cast<const std::uint8_t*>(cache + base + std::int64_t(slot) * kD);
        scales = nullptr;
    } else {
        // codes0/scales0 arrive as the kv_plane_offset for this slot (the caller resolves the
        // block table for paged planes and the dense strides otherwise).
        codes  = plane.codes + codes0;
        scales = plane.scales + scales0;
    }
}

__device__ __forceinline__ unsigned word_of(uint4 w, int i) {
    return i == 0 ? w.x : i == 1 ? w.y : i == 2 ? w.z : w.w;
}

// x as an F16 and its remainder times 2^12, as one pair.
__device__ __forceinline__ unsigned split_bits(float x) {
    const __half h = __float2half_rn(x);
    return half2_bits(__half2float(h), (x - __half2float(h)) * kRemainder);
}

// Lane (g, t)'s pair of M^T for an 8x8 F16 matrix M whose row r columns 2c, 2c + 1 lane (r, c)
// holds as `x`: M[2t][g] and M[2t + 1][g].
__device__ __forceinline__ unsigned transpose8(unsigned x, int gid, int tid4) {
    const unsigned v0 = __shfl_sync(0xFFFFFFFFu, x, 8 * tid4 + gid / 2);
    const unsigned v1 = __shfl_sync(0xFFFFFFFFu, x, 8 * tid4 + 4 + gid / 2);
    return __byte_perm(v0, v1, (gid & 1) != 0 ? 0x7632u : 0x5410u);
}

// The K and V codings of a decode attention launch.
template <KvCoding K, KvCoding V>
struct Codings {
    static constexpr KvCoding first = K, second = V;
};

template <KvCoding KC, KvCoding VC, int kRows>
__global__ void __launch_bounds__(32 * kOctetWarps * (kRows == 1 ? 1 : kMaxRowGroup / kRows))
    decode_attention_kernel(AttentionArgs a) {
    ninfer::pdl::arch_enter();
    if constexpr (kVoltaImage) { return; } // Volta runs attention_kernel<1>
    using KR = RowChunk<KC>;
    using VR = RowChunk<VC>;
    // A lane's K chunks 4t..4t+3 share a scale, or (NVFP4 keys) each pair of them does; its V
    // chunks 2g, 2g + 1 share one.
    constexpr int kKeyGroup  = KR::kPerGroup < 4 ? KR::kPerGroup : 4; // K chunks a scale
    constexpr int kKeyScales = 4 / kKeyGroup;
    static_assert(4 % kKeyGroup == 0 && VR::kPerGroup % 2 == 0, "scale groups of the chunks");
    extern __shared__ float fold[]; // [octet][warp 1..3][row][head][kD + 2]: O, then m and l
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int octet = warp / kOctetWarps, phase = warp % kOctetWarps;
    const int group   = a.query_heads / a.kv_heads;
    const int kv_head = blockIdx.y, split = int(blockIdx.z);
    int t0 = 0, t1 = 0;
    if (!row_group_bounds(a.rows, a.row_group, int(blockIdx.x), t0, t1)) { return; }
    // Row r of the octet: row t[r], its keys [begin, end) of this split; the lane's head tid4.
    int t[kRows], begin[kRows], end[kRows];
    bool active[kRows];
    bool any = false;
    int lo = INT_MAX, hi = 0;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        t[r]      = t0 + kRows * octet + r;
        begin[r]  = 0;
        end[r]    = 0;
        active[r] = t[r] < t1 && split_keys(a, t[r], t[r] + 1, 0, true, split, begin[r], end[r]);
        any       = any || active[r];
        if (active[r] && begin[r] < end[r]) {
            lo = min(lo, begin[r]);
            hi = max(hi, end[r]);
        }
    }
    if (__syncthreads_or(any && tid4 < group) == 0) { return; }
    const bool head_ok = tid4 < group;
    const int head     = kv_head * group + tid4;
    // Q^T's B fragments of row r: column gid is head gid / 2, its F16 values (gid even) or
    // remainders; k step ks's dimensions 32 tid4 + 4 ks + 0..3.
    unsigned qb[kRows][kD / 16][2];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const int qh  = gid / 2;
        const bool ok = t[r] < t1 && qh < group;
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ok) {
                q = *reinterpret_cast<const float4*>(
                    a.q + (std::int64_t(t[r]) * a.query_heads + kv_head * group + qh) * kD +
                    32 * tid4 + 4 * ks);
            }
            const float x[4] = {q.x * a.scale, q.y * a.scale, q.z * a.scale, q.w * a.scale};
            unsigned short part[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned both = split_bits(x[i]);
                part[i] = (gid & 1) != 0 ? (unsigned short)(both >> 16) : (unsigned short)both;
            }
            qb[r][ks][0] = unsigned(part[0]) | unsigned(part[1]) << 16;
            qb[r][ks][1] = unsigned(part[2]) | unsigned(part[3]) << 16;
        }
    }
    const int sequence = row_sequence(a.rows, t0);
    const std::int64_t base = std::int64_t(sequence) * a.seq_stride +
                              std::int64_t(kv_head) * a.head_stride;

    // Every product and sum below that rounds is an explicit operation (__fmaf_rn, __fmul_rn,
    // __fadd_rn, __fdiv_rn). Left to the compiler, a block's second row could be contracted in
    // another order than a decode row (an sm_120a build fused it so), and a verification row would
    // no longer give the bits a decode step gives.
    // O^T of row r, m-tile mt: dimension 16 gid + 2 mt (elements 0, 1: head tid4's F16 and
    // remainder columns) and 16 gid + 2 mt + 1 (elements 2, 3).
    float o[kRows][kD / 16][4];
    float m[kRows], l[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
#pragma unroll
        for (int mt = 0; mt < kD / 16; ++mt) { o[r][mt][0] = o[r][mt][1] = o[r][mt][2] = o[r][mt][3] = 0.0f; }
    }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    // A subtile's codes for the lane: K keys gid and gid + 8 (chunks 4 tid4 .. 4 tid4 + 3), V keys
    // 2 tid4, 2 tid4 + 1, 2 tid4 + 8, 2 tid4 + 9 (chunks 2 gid, 2 gid + 1). Keys outside [lo, hi)
    // stay unread and count as zeros.
    struct Codes {
        typename KR::Raw k[2][4];
        typename KR::Scale ks[2][kKeyScales];
        typename VR::Raw v[4][2];
        typename VR::Scale vs[4];
    };
    const auto fetch = [&](int s, Codes& c) {
        const int p0 = s * kTile;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = p0 + gid + 8 * i;
            if (p >= lo && p < hi) {
                const std::uint8_t *codes = nullptr, *scales = nullptr;
                key_row<KC>(a.k_plane, a.k_cache, base,
                            kv_plane_offset(a.k_plane, sequence, kv_head, p, a.k_plane.code_seq,
                                            a.k_plane.code_head, a.k_plane.code_row,
                                            a.k_plane.code_page),
                            kv_plane_offset(a.k_plane, sequence, kv_head, p, a.k_plane.scale_seq,
                                            a.k_plane.scale_head, a.k_plane.scale_row,
                                            a.k_plane.scale_page),
                            a.ring != 0 ? p % a.ring : p, codes, scales);
                KR::load(codes, 4 * tid4, c.k[i]);
#pragma unroll
                for (int j = 0; j < kKeyScales; ++j) {
                    c.ks[i][j] = KR::scale(scales, 4 * tid4 + j * kKeyGroup);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = p0 + 2 * tid4 + (i & 1) + 8 * (i >> 1);
            if (p >= lo && p < hi) {
                const std::uint8_t *codes = nullptr, *scales = nullptr;
                key_row<VC>(a.v_plane, a.v_cache, base,
                            kv_plane_offset(a.v_plane, sequence, kv_head, p, a.v_plane.code_seq,
                                            a.v_plane.code_head, a.v_plane.code_row,
                                            a.v_plane.code_page),
                            kv_plane_offset(a.v_plane, sequence, kv_head, p, a.v_plane.scale_seq,
                                            a.v_plane.scale_head, a.v_plane.scale_row,
                                            a.v_plane.scale_page),
                            a.ring != 0 ? p % a.ring : p, codes, scales);
                VR::load(codes, 2 * gid, c.v[i]);
                c.vs[i] = VR::scale(scales, 2 * gid);
            }
        }
    };
    const int s_first = lo < hi ? lo / kTile : 0, s_last = lo < hi ? (hi + kTile - 1) / kTile : 0;
    int s = s_first + (phase - s_first % kOctetWarps + kOctetWarps) % kOctetWarps;
    Codes cur;
    if (s < s_last) { fetch(s, cur); }
    for (; s < s_last; s += kOctetWarps) {
        const int p0 = s * kTile;
        bool kok[2], vok[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) { kok[i] = p0 + gid + 8 * i >= lo && p0 + gid + 8 * i < hi; }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = p0 + 2 * tid4 + (i & 1) + 8 * (i >> 1);
            vok[i] = p >= lo && p < hi;
        }
        const auto& kraw = cur.k;
        const auto& kscale = cur.ks;
        const auto& vraw = cur.v;
        const auto& vscale = cur.vs;
        // S^T = K Q^T: rows keys gid, gid + 8; columns head tid4's F16 and remainder parts.
        float sc[kRows][4];
#pragma unroll
        for (int r = 0; r < kRows; ++r) { sc[r][0] = sc[r][1] = sc[r][2] = sc[r][3] = 0.0f; }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 k0 = kok[0] ? KR::halves(kraw[0][c], kscale[0][c / kKeyGroup]) : zero;
            const uint4 k1 = kok[1] ? KR::halves(kraw[1][c], kscale[1][c / kKeyGroup]) : zero;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ks = 2 * c + h;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    ops::mma_f16(sc[r][0], sc[r][1], sc[r][2], sc[r][3], word_of(k0, 2 * h),
                                 word_of(k1, 2 * h), word_of(k0, 2 * h + 1), word_of(k1, 2 * h + 1),
                                 qb[r][ks][0], qb[r][ks][1]);
                }
            }
        }
        // V^T's A fragments: m-tile mt rows gid (pair mt % 4 of chunk mt / 4, low halves) and
        // gid + 8 (high halves); k columns keys 2 tid4, 2 tid4 + 1 (a0, a1), + 8 (a2, a3).
        uint4 w[2][4];
#pragma unroll
        for (int hc = 0; hc < 2; ++hc) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { w[hc][i] = vok[i] ? VR::halves(vraw[i][hc], vscale[i]) : zero; }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            // Head tid4's scores at keys gid (j 0) and gid + 8 (j 1).
            float sv[2];
            bool vis[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int key = p0 + gid + 8 * j;
                int distance  = 0;
                vis[j] = active[r] && head_ok && key >= begin[r] && key < end[r] &&
                         sees(a, t[r], key, distance);
                float score = __fmaf_rn(sc[r][2 * j + 1], kRemainderInverse, sc[r][2 * j]);
                if (vis[j] && distance < a.extent) {
                    const float* rr  = a.r + (std::int64_t(t[r]) * a.query_heads + head) * kRel;
                    const float* row = a.table + std::int64_t(distance) * kRel;
                    float bias = 0.0f;
#pragma unroll
                    for (int c = 0; c < kRel; ++c) { bias = __fmaf_rn(rr[c], row[c], bias); }
                    score = __fadd_rn(score, bias);
                }
                sv[j] = vis[j] ? score : -INFINITY;
            }
            float top = fmaxf(sv[0], sv[1]);
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 8));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 16));
            const float m_new = fmaxf(m[r], top);
            const float corr  = m_new == -INFINITY ? 1.0f : expf(m[r] - m_new);
            const float p0v   = vis[0] ? expf(sv[0] - m_new) : 0.0f;
            const float p1v   = vis[1] ? expf(sv[1] - m_new) : 0.0f;
            l[r] = __fmaf_rn(l[r], corr, __fadd_rn(p0v, p1v));
            m[r] = m_new;
            if (__any_sync(0xFFFFFFFFu, corr != 1.0f)) {
#pragma unroll
                for (int mt = 0; mt < kD / 16; ++mt) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { o[r][mt][j] = __fmul_rn(o[r][mt][j], corr); }
                }
            }
            // P^T's B fragment: column gid (head gid / 2, part gid % 2), keys 2 tid4, 2 tid4 + 1
            // (b0) and 2 tid4 + 8, 2 tid4 + 9 (b1).
            const unsigned b0 = transpose8(split_bits(p0v), gid, tid4);
            const unsigned b1 = transpose8(split_bits(p1v), gid, tid4);
#pragma unroll
            for (int mt = 0; mt < kD / 16; ++mt) {
                const int hc = mt / 4, pr = mt % 4;
                const unsigned a0 = __byte_perm(word_of(w[hc][0], pr), word_of(w[hc][1], pr), 0x5410u);
                const unsigned a1 = __byte_perm(word_of(w[hc][0], pr), word_of(w[hc][1], pr), 0x7632u);
                const unsigned a2 = __byte_perm(word_of(w[hc][2], pr), word_of(w[hc][3], pr), 0x5410u);
                const unsigned a3 = __byte_perm(word_of(w[hc][2], pr), word_of(w[hc][3], pr), 0x7632u);
                ops::mma_f16(o[r][mt][0], o[r][mt][1], o[r][mt][2], o[r][mt][3], a0, a1, a2, a3, b0,
                             b1);
            }
        }
        // The next subtile's codes: issued here, after this one's products, they spend fewer
        // registers than a second set and measured faster (an RTX 3090 after 114,754 MXFP8 keys:
        // 347.5 us against 364.7 us with both sets, 437 us with the reads at the loop's top).
        if (s + kOctetWarps < s_last) { fetch(s + kOctetWarps, cur); }
    }
    // Per row: head tid4's dimensions 16 gid + j, its m and its l over the warp's keys.
    float out[kRows][16];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 4);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 8);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 16);
#pragma unroll
        for (int mt = 0; mt < kD / 16; ++mt) {
            out[r][2 * mt]     = __fmaf_rn(o[r][mt][1], kRemainderInverse, o[r][mt][0]);
            out[r][2 * mt + 1] = __fmaf_rn(o[r][mt][3], kRemainderInverse, o[r][mt][2]);
        }
    }
    // Warps 1..3 of the octet hand their states to warp 0, which folds them in order.
    constexpr int kStride = kD + 2;
    const auto slot = [&](int w, int r) {
        return fold + (((octet * (kOctetWarps - 1) + w - 1) * kRows + r) * kMaxGroup + tid4) * kStride;
    };
    if (phase > 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float* mine = slot(phase, r);
#pragma unroll
            for (int j = 0; j < 16; ++j) { mine[16 * gid + j] = out[r][j]; }
            if (gid == 0) {
                mine[kD]     = m[r];
                mine[kD + 1] = l[r];
            }
        }
    }
    __syncthreads();
    if (phase != 0) { return; }
    const int width = a.query_heads * kD;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int w = 1; w < kOctetWarps; ++w) {
            const float* theirs = slot(w, r);
            const float mw = theirs[kD], lw = theirs[kD + 1];
            const float mn = fmaxf(m[r], mw);
            if (mn == -INFINITY) { continue; }
            const float a0 = expf(m[r] - mn), a1 = expf(mw - mn);
            l[r] = __fmaf_rn(l[r], a0, __fmul_rn(lw, a1));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                out[r][j] = __fmaf_rn(out[r][j], a0, __fmul_rn(theirs[16 * gid + j], a1));
            }
            m[r] = mn;
        }
        if (!active[r]) { continue; }
        const int tr = t[r];
        if (a.splits > 1) {
            if (!head_ok) { continue; }
            // Partials: [B][Hq][splits] rows of D, then [B][Hq][splits] (m, l) pairs.
            const std::int64_t rows = std::int64_t(a.rows.tokens) * a.query_heads * a.splits;
            const std::int64_t row  = (std::int64_t(tr) * a.query_heads + head) * a.splits + split;
            float4* to = reinterpret_cast<float4*>(a.partial + row * kD + 16 * gid);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                to[j] = make_float4(out[r][4 * j], out[r][4 * j + 1], out[r][4 * j + 2], out[r][4 * j + 3]);
            }
            if (gid == 0) {
                a.partial[rows * kD + 2 * row]     = m[r];
                a.partial[rows * kD + 2 * row + 1] = l[r];
            }
            continue;
        }
        float y[16];
        if (head_ok) {
            const float sink = a.sinks != nullptr ? a.sinks[std::int64_t(tr) * a.sink_stride + head]
                                                  : -INFINITY;
            const float top = fmaxf(m[r], sink);
            const float wt  = expf(m[r] - top);
            const float inv = __fdiv_rn(1.0f, __fmaf_rn(l[r], wt, expf(sink - top)));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float g = a.gate != nullptr
                                    ? sigmoidf(a.gate[std::int64_t(tr) * a.gate_stride + head * kD +
                                                      16 * gid + j])
                                    : 1.0f;
                y[j] = __fmul_rn(__fmul_rn(__fmul_rn(out[r][j], wt), inv), g);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) { y[j] = 0.0f; }
        }
        if (a.out_q.qs != nullptr) {
            // Lanes gid and gid ^ 1 hold one q8_1 block of the output projection's input.
            float amax = 0.0f, sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                amax = fmaxf(amax, fabsf(y[j]));
                sum += y[j];
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            if (!head_ok) { continue; }
            const float d = amax / 127.0f;
            std::int8_t* qs = a.out_q.qs + std::int64_t(tr) * width + head * kD + 16 * gid;
#pragma unroll
            for (int j = 0; j < 16; j += 4) {
                char4 c = make_char4(0, 0, 0, 0);
                if (amax != 0.0f) {
                    c = make_char4(static_cast<signed char>(roundf(y[j] / d)),
                                   static_cast<signed char>(roundf(y[j + 1] / d)),
                                   static_cast<signed char>(roundf(y[j + 2] / d)),
                                   static_cast<signed char>(roundf(y[j + 3] / d)));
                }
                *reinterpret_cast<char4*>(qs + j) = c;
            }
            if ((gid & 1) == 0) {
                a.out_q.ds[std::int64_t(tr) * (width / 32) + head * (kD / 32) + gid / 2] =
                    make_half2(__float2half(d), __float2half(sum));
            }
            continue;
        }
        if (!head_ok) { continue; }
        __nv_bfloat16* to = a.out + std::int64_t(tr) * width + head * kD + 16 * gid;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            store_bf16x4(to + j, make_float4(y[j], y[j + 1], y[j + 2], y[j + 3]));
        }
    }
}

// ---- Residual updates ---------------------------------------------------------------------------

// The four values of the product at row s, channels 4i..4i+3.
__device__ __forceinline__ float4 product4(const ResidualArgs& a, int s, int i) {
    const std::int64_t row = std::int64_t(s) * a.hidden;
    if (a.fixed != nullptr) { return fixed4(a.fixed + row, i); }
    if (a.moe_rows != nullptr) {
        if (a.moe_combined) { return ld4(a.moe_rows + row * a.top_k, i); }
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < a.top_k; ++k) {
            const std::int64_t pair = std::int64_t(s) * a.top_k + k;
            y = fma4(ld4(a.moe_rows + pair * a.hidden, i), a.moe_weights[pair], y);
        }
        return y;
    }
    return ld4(a.y + row, i);
}

// The residual update of row t's quad i (zeros outside the row): the new current state.
__device__ __forceinline__ float4 residual_quad(const ResidualArgs& a, int t, int i) {
    float4 cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < (a.hidden >> 2)) {
        const int sequence = row_sequence(a.rows, t);
        float4 in[kTaps];
#pragma unroll
        for (int lag = 0; lag < kTaps; ++lag) {
            int position     = 0;
            const int source = history_source(a.rows, t, lag, position);
            in[lag] = source >= 0   ? product4(a, source, i)
                      : source == -1 ? ld4(history_slot(a.history, sequence, position), i)
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float4 c = in[0];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 w = ld4(a.conv + (4 * i + j) * kTaps, 0);
            float v = get(c, j);
            v += get(w, 0) * get(in[3], j) + get(w, 1) * get(in[2], j) + get(w, 2) * get(in[1], j) +
                 get(w, 3) * get(in[0], j);
            if (j == 0) { c.x = v; } else if (j == 1) { c.y = v; } else if (j == 2) { c.z = v; } else { c.w = v; }
        }
        c = scale4(c, rsqrtf(float(kTaps + 1)));
        const std::int64_t row = std::int64_t(t) * a.hidden;
        cur = a.start ? c : add4(ld4(a.cur + row, i), c);
        reinterpret_cast<float4*>(a.cur + row)[i] = cur;
        if (a.keep) {
            reinterpret_cast<float4*>(history_slot(a.history, sequence, a.rows.positions[t]))[i] =
                in[0];
        }
    }
    return cur;
}

__global__ void __launch_bounds__(kRowBlock) residual_kernel(ResidualArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x;
    const float4 cur = residual_quad(a, t, int(threadIdx.x));
    if (a.mix.query_count > 0) { mix_row(a.mix, t, true, cur); }
}

// Block per row, thread i its quad i: the row's weighted pair sum into its first pair's place. The
// thread reads every pair of its quad before it writes, so the sum may replace the first pair.
__global__ void __launch_bounds__(kRowBlock)
    combine_moe_rows_kernel(float* __restrict__ rows, const float* __restrict__ weights, int top_k,
                            int hidden) {
    ninfer::pdl::arch_enter_glue();
    const int s = blockIdx.x, i = threadIdx.x;
    if (i >= (hidden >> 2)) { return; }
    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const std::int64_t pair = std::int64_t(s) * top_k + k;
        y = fma4(ld4(rows + pair * hidden, i), weights[pair], y);
    }
    reinterpret_cast<float4*>(rows + std::int64_t(s) * top_k * hidden)[i] = y;
}

// Block (w, t) of a split call: the update of warp w's quads of row t and their sums of its mix,
// whose other states and queries load before the update.
__global__ void __launch_bounds__(32) residual_split_kernel(ResidualArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int w = int(blockIdx.x), t = int(blockIdx.y), i = 32 * w + int(threadIdx.x);
    const MixArgs& m = a.mix;
    const bool valid = i < (a.hidden >> 2);
    float4 s[kMaxStates], qv[kMaxQueries];
    if (m.query_count > 0) {
        mix_states(m, t, i, valid, true, make_float4(0.0f, 0.0f, 0.0f, 0.0f), s);
        mix_queries(m, i, valid, qv);
    }
    const float4 cur = residual_quad(a, t, i);
    if (m.query_count == 0) { return; }
#pragma unroll
    for (int j = 0; j < kMaxStates; ++j) {
        if (j == m.count - 1) { s[j] = cur; }
    }
    float v[kMixValues];
    mix_terms(s, qv, v);
    keep_warp_sums(split_terms(m, t, w), v);
}

// Block per row: its raw inputs into its history slot.
__global__ void keep_history_kernel(const float* __restrict__ x, std::int64_t stride, int channels,
                                    const std::int32_t* __restrict__ positions, int begin,
                                    History h, int sequence) {
    ninfer::pdl::arch_enter_glue();
    const int t = begin + blockIdx.x;
    float* slot = history_slot(h, sequence, positions[t]);
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        slot[c] = x[std::int64_t(t) * stride + c];
    }
}

// Block per row of [begin, end): its product into its history slot.
__global__ void __launch_bounds__(kRowBlock) keep_products_kernel(ResidualArgs a, int begin) {
    ninfer::pdl::arch_enter_glue();
    const int t = begin + blockIdx.x, i = threadIdx.x;
    if (i >= a.hidden / 4) { return; }
    reinterpret_cast<float4*>(
        history_slot(a.history, row_sequence(a.rows, t), a.rows.positions[t]))[i] = product4(a, t, i);
}

// ---- Routing ------------------------------------------------------------------------------------

constexpr int kRouteThreads = 256; // at least the experts

// Block per row: thread e the expert. The top_k by p + bias (+ held.bias when held), lower id
// first: expert e is chosen k-th when k experts precede it in that order.
// The call's fixed-point expert sums from zero, over every thread of the route launch.
__device__ __forceinline__ void zero_sums(const RouteArgs& a) {
    const std::int64_t step = std::int64_t(gridDim.x) * blockDim.x;
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < a.zero_count;
         i += step) {
        a.zero[i] = 0;
    }
}

__global__ void route_kernel(RouteArgs a) {
    ninfer::pdl::arch_enter_glue();
    zero_sums(a);
    const int t = blockIdx.x, e = threadIdx.x;
    __shared__ float cand[kRouteThreads / 32 * kMaxExpertsPerToken];
    __shared__ int cand_id[kRouteThreads / 32 * kMaxExpertsPerToken];
    __shared__ int chosen[kMaxExpertsPerToken];
    __shared__ float chosen_p[kMaxExpertsPerToken];
    const float logit = e < a.experts ? a.logits[std::int64_t(t) * a.experts + e] : 0.0f;
    const float p     = sigmoidf(logit);
    const float selection =
        e < a.experts ? p + a.bias[e] + expert_route_bonus(a.held, e) : -INFINITY;
    // Ranked among each warp's best top_k (ops/common/route_rank.cuh).
    const int in_warp = ops::warp_route_rank(selection);
    if (in_warp < a.top_k) {
        cand[(e >> 5) * a.top_k + in_warp]    = selection;
        cand_id[(e >> 5) * a.top_k + in_warp] = e;
    }
    __syncthreads();
    if (e < a.experts && in_warp < a.top_k) {
        const int rank = ops::candidate_route_rank(cand, cand_id, int(blockDim.x >> 5) * a.top_k,
                                                   selection, e);
        if (rank < a.top_k) {
            chosen[rank]   = e;
            chosen_p[rank] = p;
        }
    }
    __syncthreads();
    // Thread k the k-th choice, each adding the chosen p in order.
    const int k = e;
    if (k >= a.top_k) { return; }
    float sum = 0.0f;
    for (int j = 0; j < a.top_k; ++j) { sum += chosen_p[j]; }
    const int x           = chosen[k];
    const std::int64_t at = std::int64_t(t) * a.top_k + k;
    a.ids[at]             = x;
    float w               = chosen_p[k] / (sum + 1e-20f) * a.scale;
    if (a.down_scale != nullptr) { w *= a.down_scale[x]; }
    a.weights[at]    = w;
    a.pair_scale[at] = a.gate_up_scale != nullptr ? a.gate_up_scale[x] : 1.0f;
}

// One block, thread (t, e) expert e of row t (at most 8 rows of 128 experts): each row's top_k as
// route_kernel picks them, then the pairs grouped by expert, each expert's in row order. An expert
// holds at most 8 pairs, so it fills one column tile of every width.
constexpr int kRouteTileWidths = 4;
__global__ void __launch_bounds__(kSortedRouteRows * kSortedRouteExperts)
    route_sorted_kernel(RouteArgs a) {
    ninfer::pdl::arch_enter_glue();
    zero_sums(a);
    constexpr int E = kSortedRouteExperts;
    const int t = int(threadIdx.x) / E, e = int(threadIdx.x) % E;
    __shared__ float cand[kSortedRouteRows][E / 32 * kMaxExpertsPerToken];
    __shared__ int cand_id[kSortedRouteRows][E / 32 * kMaxExpertsPerToken];
    __shared__ int pick[kSortedRouteRows][E]; // the choice's k, -1 when not chosen
    __shared__ int chosen[kSortedRouteRows][kMaxExpertsPerToken];
    __shared__ float chosen_p[kSortedRouteRows][kMaxExpertsPerToken];
    __shared__ int warp_total[E / 32];
    const bool expert = e < a.experts;
    const float logit = expert ? a.logits[std::int64_t(t) * a.experts + e] : 0.0f;
    const float p     = sigmoidf(logit);
    const float selection = expert ? p + a.bias[e] + expert_route_bonus(a.held, e) : -INFINITY;
    // Row t's top_k ranked among each of its warps' best top_k (ops/common/route_rank.cuh).
    const int in_warp = ops::warp_route_rank(selection);
    if (in_warp < a.top_k) {
        cand[t][(e >> 5) * a.top_k + in_warp]    = selection;
        cand_id[t][(e >> 5) * a.top_k + in_warp] = e;
    }
    __syncthreads();
    int rank = -1;
    if (expert && in_warp < a.top_k) {
        const int r =
            ops::candidate_route_rank(cand[t], cand_id[t], E / 32 * a.top_k, selection, e);
        if (r < a.top_k) {
            rank           = r;
            chosen[t][r]   = e;
            chosen_p[t][r] = p;
        }
    }
    pick[t][e] = rank;
    __syncthreads();
    if (e < a.top_k) {
        float sum = 0.0f;
        for (int j = 0; j < a.top_k; ++j) { sum += chosen_p[t][j]; }
        const int x           = chosen[t][e];
        const std::int64_t at = std::int64_t(t) * a.top_k + e;
        a.ids[at]             = x;
        float w               = chosen_p[t][e] / (sum + 1e-20f) * a.scale;
        if (a.down_scale != nullptr) { w *= a.down_scale[x]; }
        a.weights[at]    = w;
        a.pair_scale[at] = a.gate_up_scale != nullptr ? a.gate_up_scale[x] : 1.0f;
    }
    // Row 0's threads, expert e each: its pairs, then exclusive scans of the pairs (low half) and
    // of the experts with any (high half) over the experts.
    int count = 0;
    if (t == 0) {
        for (int r = 0; r < a.tokens; ++r) { count += pick[r][e] >= 0 ? 1 : 0; }
    }
    const int packed = count | (count > 0 ? 1 << 16 : 0);
    int inclusive    = packed;
    const int lane = e & 31, warp = e >> 5;
    if (t == 0) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, inclusive, o);
            if (lane >= o) { inclusive += v; }
        }
        if (lane == 31) { warp_total[warp] = inclusive; }
    }
    __syncthreads();
    if (t != 0) { return; }
    int offset = 0, total = 0;
#pragma unroll
    for (int w = 0; w < E / 32; ++w) {
        offset += w < warp ? warp_total[w] : 0;
        total += warp_total[w];
    }
    const int before = inclusive - packed + offset;
    const int bound = before & 0xFFFF, listed = before >> 16;
    const RouteSort& s = a.sorted;
    if (expert) { s.bounds[e] = bound; }
    if (e == 0) {
        s.bounds[a.experts] = total & 0xFFFF;
        *s.active_count     = total >> 16;
#pragma unroll
        for (int w = 0; w < kRouteTileWidths; ++w) { s.tile_count[w] = total >> 16; }
    }
    if (count == 0) { return; }
    s.active[listed] = e;
#pragma unroll
    for (int w = 0; w < kRouteTileWidths; ++w) { s.tiles[std::int64_t(w) * s.tile_capacity + listed] = e; }
    int n = 0;
    for (int r = 0; r < a.tokens; ++r) {
        if (pick[r][e] >= 0) { s.sorted[bound + n++] = r * a.top_k + pick[r][e]; }
    }
}

// ---- SiTU ---------------------------------------------------------------------------------------

constexpr int kSituThreads = 128;

// Block (pair, part): the pair's middles [128 part, 128 part + 128).
__global__ void situ_rows_kernel(const float* __restrict__ gu, std::int64_t stride, int width,
                                 const float* __restrict__ pair_scale, float gate_cap, float up_cap,
                                 __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t p = blockIdx.x;
    const int r          = int(blockIdx.y) * kSituThreads + int(threadIdx.x);
    if (r >= width) { return; }
    const float s    = pair_scale[p];
    const float* row = gu + p * stride;
    const float g    = ops::silu_detail::mul(row[r], s);
    const float u    = ops::silu_detail::mul(row[width + r], s);
    out[p * width + r] = __float2bfloat16(situ(g, u, gate_cap, up_cap));
}

// situ_rows_kernel's middle, then its q8_1 numbers: a warp holds one block of 32 values.
__global__ void situ_q8_kernel(const float* __restrict__ gu, std::int64_t stride, int width,
                               const float* __restrict__ pair_scale, float gate_cap, float up_cap,
                               std::int8_t* __restrict__ qs, half2* __restrict__ ds) {
    ninfer::pdl::arch_enter_glue();
    const int p = blockIdx.x;
    const int r = int(blockIdx.y) * kSituThreads + int(threadIdx.x);
    if (r >= width) { return; } // whole warps: width % 32 == 0
    const float s    = pair_scale[p];
    const float* row = gu + std::int64_t(p) * stride;
    const float g    = ops::silu_detail::mul(row[r], s);
    const float u    = ops::silu_detail::mul(row[width + r], s);
    const float m    = __bfloat162float(__float2bfloat16(situ(g, u, gate_cap, up_cap)));
    ops::gguf::quantize_q8_1_value(m, r, p, qs, ds, width);
}

// situ_rows_kernel's middles of pair p, values i0 .. i0 + 3, for quantize_moe_glu_activation.
struct SituMiddle {
    const float* __restrict__ gu;
    std::int64_t stride;
    int width;
    const float* __restrict__ pair_scale;
    float gate_cap, up_cap;

    __device__ __forceinline__ float one(float g, float u, float s) const {
        return __bfloat162float(__float2bfloat16(situ(ops::silu_detail::mul(g, s),
                                                      ops::silu_detail::mul(u, s), gate_cap,
                                                      up_cap)));
    }
    __device__ __forceinline__ float4 operator()(int p, int i0) const {
        const float s    = pair_scale[p];
        const float* row = gu + std::int64_t(p) * stride;
        const float4 g   = *reinterpret_cast<const float4*>(row + i0);
        const float4 u   = *reinterpret_cast<const float4*>(row + width + i0);
        return make_float4(one(g.x, u.x, s), one(g.y, u.y, s), one(g.z, u.z, s),
                           one(g.w, u.w, s));
    }
};

// Block (row, part): FP32 values [256 part, 256 part + 256) of table row ids[row].
__global__ void bf16_rows_f32_kernel(const __nv_bfloat16* __restrict__ table, int k,
                                     const std::int32_t* __restrict__ ids, float* __restrict__ out,
                                     std::int64_t out_stride) {
    ninfer::pdl::arch_enter_glue();
    const int i = int(blockIdx.y) * blockDim.x + int(threadIdx.x);
    if (i >= k) { return; }
    const std::int64_t r = blockIdx.x;
    out[r * out_stride + i] = __bfloat162float(table[std::int64_t(ids[r]) * k + i]);
}

__global__ void softcap_kernel(const float* in, __nv_bfloat16* out, std::int64_t n, float cap) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(cap * tanhf(in[i] / cap)); }
}

// Block (part, row): every 256th logit of the row from the part's first.
__global__ void softcap_rows_kernel(const float* in, std::int64_t in_stride, __nv_bfloat16* out,
                                    std::int64_t out_stride, int width, float cap) {
    ninfer::pdl::arch_enter_glue();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) { return; }
    const std::int64_t r = blockIdx.y;
    out[r * out_stride + i] = __float2bfloat16(cap * tanhf(in[r * in_stride + i] / cap));
}

__global__ void f32_to_bf16_kernel(const float* in, __nv_bfloat16* out, std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void place_rows_kernel(const __nv_bfloat16* __restrict__ rows, std::int64_t n,
                                  float* __restrict__ h) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t k = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < n) { h[k] = __bfloat162float(rows[k]); }
}

// Block (position, head): the position's K and V rows, 16-byte words.
__global__ void ring_copy_kernel(RingCopyArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int p = a.begin + blockIdx.x, h = blockIdx.y;
    const std::int64_t src = h * a.src_head_stride + std::int64_t(p % a.src_ring) * kD;
    const std::int64_t dst = h * a.dst_head_stride + std::int64_t(p % a.dst_ring) * kD;
    for (int w = threadIdx.x; w < kD / 8; w += blockDim.x) {
        reinterpret_cast<uint4*>(a.dst_k + dst)[w] = reinterpret_cast<const uint4*>(a.src_k + src)[w];
        reinterpret_cast<uint4*>(a.dst_v + dst)[w] = reinterpret_cast<const uint4*>(a.src_v + src)[w];
    }
}

__global__ void add_fixed_kernel(unsigned long long* sums, const unsigned long long* products,
                                 const std::int32_t* flag, std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || *flag == 0) { return; }
    sums[i] += products[i];
}

// ---- The DSpark drafter -------------------------------------------------------------------------

// Block (row): every mix of the row, thread i its values 4i..4i+3.
__global__ void __launch_bounds__(kRowBlock) spark_mix_kernel(SparkMixArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = a.begin + int(blockIdx.x);
    const int q = a.hidden >> 2, i = threadIdx.x;
    const bool valid = i < q;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 tap[kMaxSparkTaps];
#pragma unroll
    for (int j = 0; j < kMaxSparkTaps; ++j) {
        tap[j] = valid && j < a.tap_count ? ld4(a.taps[j] + std::int64_t(t) * a.hidden, i) : zero;
    }
    for (int m = 0; m <= a.context_count; ++m) {
        const float* w = a.mix + std::int64_t(m) * a.tap_count;
        float4 x = zero;
#pragma unroll
        for (int j = 0; j < kMaxSparkTaps; ++j) {
            if (j < a.tap_count) { x = add4(x, scale4(tap[j], w[j])); }
        }
        const float inv = rsqrtf(block_sum(dot4(x, x)) / float(a.hidden) + a.eps);
        const float4 y  = valid ? mul4(scale4(x, inv), ld4(a.norm[m], i)) : zero;
        if (m < a.context_count) {
            store_outputs(a.out, a.out_q, nullptr, std::int64_t(m) * a.rows.tokens * a.hidden,
                          std::int64_t(m) * a.q8_stride, a.hidden, t, i, y, valid);
        } else if (valid && t >= a.ring_begin) {
            const int sequence = row_sequence(a.rows, t);
            const int slot     = a.rows.positions[t] % a.slots;
            reinterpret_cast<float4*>(a.ring + std::int64_t(sequence) * a.seq_stride +
                                      std::int64_t(slot) * a.hidden)[i] = y;
        }
    }
}

// Block (row, head) of 128 threads, thread d the head's value d.
__global__ void spark_rotate_kernel(SparkRotateArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = a.begin + int(blockIdx.x), h = blockIdx.y, d = threadIdx.x;
    float* row = a.x + std::int64_t(t) * a.stride + a.column;
    const float v   = row[h * kD + d];
    const float inv = rsqrtf(block_sum(v * v) / float(kD) + a.eps);
    __shared__ float y[kD];
    y[d] = v * inv * a.norm[d];
    __syncthreads();
    // The angle in FP64, reduced to [-pi, pi] before the FP32 sine and cosine: an FP32 product
    // would be off by up to position * 2^-23 radians (0.1 at a million positions).
    const int i = d & (kD / 2 - 1);
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    double angle = double(a.rows.positions[t]) * pow(double(a.theta), -double(2 * i) / double(kD));
    angle -= kTwoPi * rint(angle / kTwoPi);
    float sn = 0.0f, cs = 0.0f;
    sincosf(float(angle), &sn, &cs);
    const float out = d < kD / 2 ? y[d] * cs - y[d + kD / 2] * sn : y[d] * cs + y[d - kD / 2] * sn;
    if (a.k_cache == nullptr) {
        row[h * kD + d] = out;
        return;
    }
    const int sequence = row_sequence(a.rows, t);
    const int position = physical(a.rows, t);
    const int slot     = a.ring != 0 ? position % a.ring : position;
    const std::int64_t at = std::int64_t(sequence) * a.seq_stride + std::int64_t(h) * a.head_stride +
                            std::int64_t(slot) * kD + d;
    a.k_cache[at] = __float2half(out);
    a.v_cache[at] = __float2half(row[(a.heads + h) * kD + d]);
}

__global__ void add_rows_kernel(float* h, const float* y, std::int64_t y_stride, int hidden,
                                std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= n) { return; }
    const std::int64_t t = at / hidden, c = at % hidden;
    h[at] += y[t * y_stride + c];
}

__global__ void silu_mul_kernel(const float* gu, int width, std::int64_t n, __nv_bfloat16* out) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= n) { return; }
    const std::int64_t t = at / width, c = at % width;
    const float g = gu[t * 2 * width + c], u = gu[t * 2 * width + width + c];
    out[at]       = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

constexpr int kSparkRank        = 256;
constexpr int kSparkPickThreads = 256;

// Block of eight warps, warp w output 8 blockIdx.x + w of the joint projection; the block's input
// vector in shared memory.
__global__ void __launch_bounds__(256) spark_joint_kernel(SparkStepArgs a) {
    ninfer::pdl::arch_enter_glue();
    extern __shared__ float x[];
    const int k = 2 * kSparkRank + 2 * a.hidden_size;
    const int prev = *a.prev;
    const int sequence = a.sequences[0];
    const int slot = (a.positions[0] - 1 + a.slots) % a.slots;
    const float* context = a.ring + std::int64_t(sequence) * a.seq_stride +
                           std::int64_t(slot) * a.hidden_size;
    const float* hidden = a.hidden + std::int64_t(a.row) * a.hidden_size;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        float v = 0.0f;
        if (i < kSparkRank) {
            v = a.state[i];
        } else if (i < 2 * kSparkRank) {
            v = __bfloat162float(a.embed[std::int64_t(prev) * kSparkRank + i - kSparkRank]);
        } else if (i < 2 * kSparkRank + a.hidden_size) {
            v = hidden[i - 2 * kSparkRank];
        } else {
            v = context[i - 2 * kSparkRank - a.hidden_size];
        }
        x[i] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o    = blockIdx.x * 8 + warp;
    if (o >= 3 * kSparkRank) { return; }
    const float4* w  = reinterpret_cast<const float4*>(a.weight + std::int64_t(o) * k);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int i = lane; i < k / 4; i += 32) { sum += dot4(w[i], x4[i]); }
    sum = warp_sum(sum);
    if (lane == 0) { a.joint[o] = sum + a.bias[o]; }
}

// Block of eight warps, warp w candidate 8 blockIdx.x + w of the step's row: its soft-capped logit.
__global__ void __launch_bounds__(256) spark_logits_kernel(SparkStepArgs a) {
    ninfer::pdl::arch_enter_glue();
    __shared__ float latent[kSparkRank];
    for (int r = threadIdx.x; r < kSparkRank; r += blockDim.x) {
        latent[r] = tanhf(a.joint[2 * kSparkRank + r]);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o            = int(blockIdx.x) * 8 + warp;
    const std::int64_t at  = std::int64_t(a.row - 1) * kSparkCandidates + o;
    const std::int64_t v   = a.candidate_ids[at];
    const uint4 word = reinterpret_cast<const uint4*>(a.m + v * kSparkRank)[lane];
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&word);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(pairs[j]);
        dot += f.x * latent[8 * lane + 2 * j] + f.y * latent[8 * lane + 2 * j + 1];
    }
    dot = warp_sum(dot);
    if (lane == 0) {
        const float logit = a.candidate_values[at] + a.c[v] + dot;
        a.logits[o]       = a.cap * tanhf(logit * (1.0f / a.cap));
        if (a.scores != nullptr) { a.scores[v] = a.logits[o]; }
    }
}

// A sampled step's row: -inf everywhere, before spark_logits_kernel writes the candidates.
__global__ void __launch_bounds__(256) spark_clear_kernel(float* scores, int vocab) {
    ninfer::pdl::arch_enter_glue();
    const int v = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (v < vocab) { scores[v] = -INFINITY; }
}

// The running (maximum, its first index, sum of e^(x - maximum)) of a set of logits.
struct Pick {
    float top = -INFINITY;
    int index = INT_MAX;
    float sum = 0.0f;
};

__device__ __forceinline__ Pick merge_pick(Pick a, Pick b) {
    if (b.top > a.top || (b.top == a.top && b.index < a.index)) {
        const Pick t = a;
        a = b;
        b = t;
    }
    if (b.top != -INFINITY) { a.sum += b.sum * expf(b.top - a.top); }
    return a;
}

__device__ Pick block_pick(Pick p) {
    __shared__ float tops[32], sums[32];
    __shared__ int indices[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        Pick other;
        other.top   = __shfl_xor_sync(0xFFFFFFFFu, p.top, o);
        other.index = __shfl_xor_sync(0xFFFFFFFFu, p.index, o);
        other.sum   = __shfl_xor_sync(0xFFFFFFFFu, p.sum, o);
        p           = merge_pick(p, other);
    }
    if (lane == 0) {
        tops[warp]    = p.top;
        indices[warp] = p.index;
        sums[warp]    = p.sum;
    }
    __syncthreads();
    Pick all;
    for (int w = 0; w < int(blockDim.x >> 5); ++w) {
        Pick other;
        other.top   = tops[w];
        other.index = indices[w];
        other.sum   = sums[w];
        all         = merge_pick(all, other);
    }
    return all;
}

// One block: the first maximum of the step's candidate logits (the lowest id among equal ones),
// or the sampled id, its probability over the candidates, then the state update.
__global__ void __launch_bounds__(kSparkPickThreads) spark_pick_kernel(SparkStepArgs a) {
    ninfer::pdl::arch_enter_glue();
    __shared__ float drawn;
    const std::int32_t* ids = a.candidate_ids + std::int64_t(a.row - 1) * kSparkCandidates;
    const int token = a.sampled != nullptr ? *a.sampled : -1;
    if (threadIdx.x == 0) { drawn = -INFINITY; }
    __syncthreads();
    Pick p;
    for (int o = threadIdx.x; o < kSparkCandidates; o += blockDim.x) {
        Pick one;
        one.top   = a.logits[o];
        one.index = ids[o];
        one.sum   = 1.0f;
        p         = merge_pick(p, one);
        if (one.index == token) { drawn = one.top; } // candidate ids are distinct
    }
    p = block_pick(p); // its __syncthreads publishes `drawn`
    if (threadIdx.x == 0) {
        // A draw outside the candidates (none passed the sampler's filters) keeps the argmax.
        const bool take         = a.sampled != nullptr && drawn != -INFINITY;
        const int id            = take ? token : p.index;
        *a.prev                 = id;
        a.drafts[a.row - 1]     = id;
        a.confidence[a.row - 1] = take ? expf(drawn - p.top) / p.sum : 1.0f / p.sum;
    }
    for (int r = threadIdx.x; r < kSparkRank; r += blockDim.x) {
        const float gate      = sigmoidf(a.joint[r]);
        const float candidate = tanhf(a.joint[kSparkRank + r]);
        a.state[r]            = candidate + gate * (a.state[r] - candidate);
    }
}

// spark_candidates: a two-level 8-bit radix select over the top 16 bits of each value's order key
// (its BF16 truncation), each row split into kCandidateSlices slices of one block each.
constexpr int kCandidateSlices  = 32;
constexpr int kCandidateThreads = 256;

struct CandidateRow {
    unsigned high[256];          // elements by the key's high byte
    unsigned low[256];           // elements of the selected high byte by the key's low byte
    int above[kCandidateSlices]; // per slice: elements whose key exceeds the need-th largest key
    int ties[kCandidateSlices];  // per slice: elements whose key equals it
};

__device__ __forceinline__ unsigned candidate_key(float v) {
    const unsigned u = __float_as_uint(v);
    return (u ^ ((u & 0x80000000u) != 0 ? 0xFFFFFFFFu : 0x80000000u)) >> 16;
}

__device__ __forceinline__ void slice_bounds(int vocab, int& lo, int& hi) {
    const int per = (vocab + kCandidateSlices - 1) / kCandidateSlices;
    lo = min(vocab, int(blockIdx.x) * per);
    hi = min(vocab, lo + per);
}

// Of `bins` (256 counts), the bin holding the need-th largest element counting from the top bin, and
// the elements in the bins above it. Every thread of the block (kCandidateThreads) gets both.
__device__ void select_bin(const unsigned* bins, int need, int& bin, int& above) {
    __shared__ unsigned warp_total[kCandidateThreads / 32];
    __shared__ int chosen[2];
    const int t = int(threadIdx.x), lane = t & 31, warp = t >> 5;
    const unsigned count = bins[255 - t];
    unsigned x = count;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xFFFFFFFFu, x, o);
        if (lane >= o) { x += y; }
    }
    if (lane == 31) { warp_total[warp] = x; }
    __syncthreads();
    unsigned before = 0;
    for (int w = 0; w < warp; ++w) { before += warp_total[w]; }
    const unsigned inclusive = before + x, exclusive = inclusive - count;
    if (exclusive < unsigned(need) && unsigned(need) <= inclusive) {
        chosen[0] = 255 - t;
        chosen[1] = int(exclusive);
    }
    __syncthreads();
    bin   = chosen[0];
    above = chosen[1];
    __syncthreads();
}

// The 16-bit key of a row's need-th largest element and how many elements equal to it the
// candidates take, from both levels' counts.
__device__ void candidate_threshold(const CandidateRow& w, int need, unsigned& key, int& ties) {
    int high = 0, above_high = 0, low = 0, above_low = 0;
    select_bin(w.high, need, high, above_high);
    select_bin(w.low, need - above_high, low, above_low);
    key  = (unsigned(high) << 8) | unsigned(low);
    ties = need - above_high - above_low;
}

__global__ void __launch_bounds__(kCandidateThreads)
    candidates_high_kernel(const float* base, std::int64_t stride, int vocab, CandidateRow* rows) {
    ninfer::pdl::arch_enter_glue();
    __shared__ unsigned bins[256];
    bins[threadIdx.x] = 0;
    __syncthreads();
    const float* x = base + std::int64_t(blockIdx.y) * stride;
    int lo = 0, hi = 0;
    slice_bounds(vocab, lo, hi);
    for (int v = lo + int(threadIdx.x); v < hi; v += kCandidateThreads) {
        atomicAdd(&bins[candidate_key(x[v]) >> 8], 1u);
    }
    __syncthreads();
    if (bins[threadIdx.x] != 0) { atomicAdd(&rows[blockIdx.y].high[threadIdx.x], bins[threadIdx.x]); }
}

__global__ void __launch_bounds__(kCandidateThreads)
    candidates_low_kernel(const float* base, std::int64_t stride, int vocab, int need, CandidateRow* rows) {
    ninfer::pdl::arch_enter_glue();
    __shared__ unsigned bins[256];
    bins[threadIdx.x] = 0;
    CandidateRow& w = rows[blockIdx.y];
    int high = 0, above = 0;
    select_bin(w.high, need, high, above);
    const float* x = base + std::int64_t(blockIdx.y) * stride;
    int lo = 0, hi = 0;
    slice_bounds(vocab, lo, hi);
    for (int v = lo + int(threadIdx.x); v < hi; v += kCandidateThreads) {
        const unsigned key = candidate_key(x[v]);
        if (int(key >> 8) == high) { atomicAdd(&bins[key & 255u], 1u); }
    }
    __syncthreads();
    if (bins[threadIdx.x] != 0) { atomicAdd(&w.low[threadIdx.x], bins[threadIdx.x]); }
}

__global__ void __launch_bounds__(kCandidateThreads)
    candidates_count_kernel(const float* base, std::int64_t stride, int vocab, int need, CandidateRow* rows) {
    ninfer::pdl::arch_enter_glue();
    __shared__ int totals[2];
    CandidateRow& w = rows[blockIdx.y];
    unsigned threshold = 0;
    int ties = 0;
    candidate_threshold(w, need, threshold, ties);
    if (threadIdx.x < 2) { totals[threadIdx.x] = 0; }
    __syncthreads();
    const float* x = base + std::int64_t(blockIdx.y) * stride;
    int lo = 0, hi = 0;
    slice_bounds(vocab, lo, hi);
    int up = 0, equal = 0;
    for (int v = lo + int(threadIdx.x); v < hi; v += kCandidateThreads) {
        const unsigned key = candidate_key(x[v]);
        up += key > threshold ? 1 : 0;
        equal += key == threshold ? 1 : 0;
    }
    atomicAdd(&totals[0], up);
    atomicAdd(&totals[1], equal);
    __syncthreads();
    if (threadIdx.x == 0) {
        w.above[blockIdx.x] = totals[0];
        w.ties[blockIdx.x]  = totals[1];
    }
}

// Each slice writes its elements above the threshold, then its share of the ties (the lowest ids
// first), in id order, after the slices before it.
__global__ void __launch_bounds__(kCandidateThreads)
    candidates_write_kernel(const float* base, std::int64_t stride, int vocab, int need,
                            CandidateRow* rows, std::int32_t* ids, float* values) {
    ninfer::pdl::arch_enter_glue();
    __shared__ int warp_counts[2][kCandidateThreads / 32];
    CandidateRow& w = rows[blockIdx.y];
    unsigned threshold = 0;
    int allowed = 0;
    candidate_threshold(w, need, threshold, allowed);
    int above_before = 0, ties_before = 0, above_all = 0;
    for (int s = 0; s < kCandidateSlices; ++s) {
        above_all += w.above[s];
        if (s < int(blockIdx.x)) {
            above_before += w.above[s];
            ties_before += w.ties[s];
        }
    }
    const float* x      = base + std::int64_t(blockIdx.y) * stride;
    std::int32_t* out_i = ids + std::int64_t(blockIdx.y) * need;
    float* out_v        = values + std::int64_t(blockIdx.y) * need;
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    int lo = 0, hi = 0;
    slice_bounds(vocab, lo, hi);
    for (int start = lo; start < hi; start += kCandidateThreads) {
        const int v        = start + int(threadIdx.x);
        const float value  = v < hi ? x[v] : 0.0f;
        const unsigned key = v < hi ? candidate_key(value) : 0u;
        const bool up  = v < hi && key > threshold;
        const bool tie = v < hi && key == threshold;
        const unsigned up_mask  = __ballot_sync(0xFFFFFFFFu, up);
        const unsigned tie_mask = __ballot_sync(0xFFFFFFFFu, tie);
        if (lane == 0) {
            warp_counts[0][warp] = __popc(up_mask);
            warp_counts[1][warp] = __popc(tie_mask);
        }
        __syncthreads();
        int up_at = above_before, tie_at = ties_before, up_tile = 0, tie_tile = 0;
        for (int i = 0; i < kCandidateThreads / 32; ++i) {
            if (i < warp) {
                up_at += warp_counts[0][i];
                tie_at += warp_counts[1][i];
            }
            up_tile += warp_counts[0][i];
            tie_tile += warp_counts[1][i];
        }
        const unsigned below = (1u << lane) - 1u;
        up_at += __popc(up_mask & below);
        tie_at += __popc(tie_mask & below);
        if (up) {
            out_i[up_at] = v;
            out_v[up_at] = value;
        } else if (tie && tie_at < allowed) {
            out_i[above_all + tie_at] = v;
            out_v[above_all + tie_at] = value;
        }
        above_before += up_tile;
        ties_before += tie_tile;
        __syncthreads();
    }
}

void check_mix(const MixArgs& a) {
    if (a.count < 1 || a.count > kMaxStates || a.query_count < 0 || a.query_count > kMaxQueries) {
        throw std::invalid_argument("inkling2 mix: 1..8 states and at most 4 queries");
    }
}

} // namespace

void rms_norm(const float* x, const float* w, int hidden, int tokens, float eps,
              __nv_bfloat16* out, cudaStream_t stream, Q8Rows q, float* f32) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(hidden), 0, stream, rms_norm_kernel, x, w, hidden,
                             eps, out, q, f32);
    check_launch("rms_norm");
}

std::size_t mix_split_floats(int tokens, int hidden) {
    return std::size_t(tokens) * (std::size_t(row_warps(hidden)) * (kMixValues + kMaxQueries) +
                                  std::size_t(kMaxQueries) * std::size_t(hidden));
}

namespace {

bool split_mix(const MixArgs& a) { return a.split != nullptr && a.tokens <= kSplitRows; }

// The split mix's passes after its sums.
void mix_split_rows(const MixArgs& a, cudaStream_t stream) {
    const dim3 grid(unsigned(row_warps(a.hidden)), unsigned(a.tokens));
    const bool normed = a.out != nullptr || a.out_q.qs != nullptr || a.f32 != nullptr;
    if (a.raw != nullptr || normed) {
        ninfer::pdl::launch_arch(grid, 32, 0, stream, mix_split_rows_kernel, a, false);
        check_launch("mix_split_rows");
    }
    if (normed) {
        ninfer::pdl::launch_arch(grid, 32, 0, stream, mix_split_rows_kernel, a, true);
        check_launch("mix_split_rows");
    }
}

} // namespace

void mix(const MixArgs& args, cudaStream_t stream) {
    check_mix(args);
    row_threads(args.hidden);
    if (args.tokens <= 0 || args.query_count == 0) { return; }
    if (split_mix(args)) {
        ninfer::pdl::launch_arch(dim3(unsigned(row_warps(args.hidden)), unsigned(args.tokens)), 32,
                                 0, stream, mix_split_terms_kernel, args);
        check_launch("mix_split_terms");
        mix_split_rows(args, stream);
        return;
    }
    ninfer::pdl::launch_arch(args.tokens, row_threads(args.hidden), 0, stream, mix_kernel, args);
    check_launch("mix");
}

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, float* split,
              cudaStream_t stream, std::int64_t x_stride, std::int64_t out_stride) {
    if (m <= 0 || n <= 0) { return; }
    if (x_stride == 0) { x_stride = k; }
    if (out_stride == 0) { out_stride = m; }
    if (n <= kGemvRows) {
        const auto gemv = [&](auto tokens) {
            ninfer::pdl::launch_arch(m, kGemvThreads, 0, stream,
                                     gemv_kernel<decltype(tokens)::value>, w, x, m, k, x_stride,
                                     out, out_stride, ninfer::pdl::arch_dependent(stream));
        };
        switch (n) {
        case 1: gemv(std::integral_constant<int, 1>{}); break;
        case 2: gemv(std::integral_constant<int, 2>{}); break;
        case 3: gemv(std::integral_constant<int, 3>{}); break;
        case 4: gemv(std::integral_constant<int, 4>{}); break;
        case 5: gemv(std::integral_constant<int, 5>{}); break;
        case 6: gemv(std::integral_constant<int, 6>{}); break;
        case 7: gemv(std::integral_constant<int, 7>{}); break;
        default: gemv(std::integral_constant<int, 8>{}); break;
        }
        check_launch("gemv");
        return;
    }
    ops::F32TileBatch b;
    b.w[0]   = w;
    b.x[0]   = x;
    b.out[0] = out;
    b.count  = 1;
    ops::f32_tile_gemm(m, n, k, b, x_stride, out_stride, split, stream);
    check_launch("f32 tile product");
}

static_assert(kMaxGemvBatch == ops::kF32TileProducts, "one launch for a batch of products");

std::size_t gemm_split_floats(int count, int k) { return ops::f32_tile_split_floats(count, k); }

void gemm_f32_batch(int m, int n, int k, const GemvBatch& batch, float* split,
                    cudaStream_t stream, std::int64_t x_stride, std::int64_t out_stride) {
    if (batch.count < 0 || batch.count > kMaxGemvBatch) {
        throw std::invalid_argument("inkling2 gemm_f32_batch: at most 8 products");
    }
    if (m <= 0 || n <= 0 || batch.count == 0) { return; }
    if (x_stride == 0) { x_stride = k; }
    if (out_stride == 0) { out_stride = m; }
    if (n > kGemvRows) {
        ops::F32TileBatch b;
        for (int e = 0; e < batch.count; ++e) {
            b.w[e]   = batch.w[e];
            b.x[e]   = batch.x[e];
            b.out[e] = batch.out[e];
        }
        b.count = batch.count;
        ops::f32_tile_gemm(m, n, k, b, x_stride, out_stride, split, stream);
        check_launch("f32 tile products");
        return;
    }
    const bool short_k = k <= 128 && k % 4 == 0 && x_stride % 4 == 0;
    const auto launch = [&](auto tokens) {
        constexpr int N = decltype(tokens)::value;
        if (short_k) {
            ninfer::pdl::launch_arch(dim3(blocks_for(m, kShortRows), unsigned(batch.count)),
                                     kGemvThreads, 0, stream, gemv_short_kernel<N>, batch, m, k,
                                     x_stride, out_stride);
        } else {
            ninfer::pdl::launch_arch(dim3(unsigned(m), unsigned(batch.count)), kGemvThreads, 0,
                                     stream, gemv_batch_kernel<N>, batch, k, x_stride, out_stride);
        }
    };
    switch (n) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    default: launch(std::integral_constant<int, 8>{}); break;
    }
    check_launch("gemv_batch");
}

void control_inputs(const ControlInputs& args, cudaStream_t stream) {
    if (args.count <= 0 || args.tokens <= 0) { return; }
    if (args.tokens <= kControlWarpRows) {
        ninfer::pdl::launch_arch(dim3(args.tokens, args.count), row_threads(args.hidden), 0, stream,
                                 control_inputs_row_kernel, args);
    } else {
        row_threads(args.hidden);
        ninfer::pdl::launch_arch(dim3(blocks_for(args.tokens, kControlRowWarps), unsigned(args.count)),
                                 32 * kControlRowWarps, 0, stream, control_inputs_kernel, args);
    }
    check_launch("control_inputs");
}

void control_down(int rank, const GemvBatch& down, const ControlInputs& in, float* split,
                  cudaStream_t stream) {
    if (in.count <= 0 || in.tokens <= 0) { return; }
    if (in.tokens <= kGemvRows || in.scales == nullptr || down.count != in.count) {
        throw std::invalid_argument("inkling2 control_down: " + std::to_string(in.count) +
                                    " input(s) of " + std::to_string(in.tokens) + " rows");
    }
    ops::F32TileBatch b;
    ops::F32TileHalves h;
    for (int i = 0; i < in.count; ++i) {
        b.w[i]      = down.w[i];
        b.x[i]      = in.x[i];
        b.out[i]    = down.out[i];
        h.second[i] = in.message[i];
        h.scale[i]  = in.scales + std::int64_t(i) * in.tokens * 2;
    }
    b.count = in.count;
    h.half  = in.hidden;
    ops::f32_tile_gemm(rank, in.tokens, 2 * in.hidden, b, in.hidden, rank, split, stream, &h);
    check_launch("control_down");
}

void control_apply(const ControlApply& args, cudaStream_t stream) {
    if (args.count <= 0 || args.tokens <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(args.tokens, args.count), row_threads(args.hidden), 0, stream,
                             control_apply_kernel, args);
    check_launch("control_apply");
}

void loop_contrast(const LoopContrast& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    if (args.count < 0 || args.count > kMaxStates) {
        throw std::invalid_argument("inkling2 loop_contrast: 0 to 8 core blocks");
    }
    ninfer::pdl::launch_arch(dim3(args.tokens, args.count + 1), row_threads(args.hidden), 0, stream,
                             loop_contrast_kernel, args);
    check_launch("loop_contrast");
}

void attention_inputs(const QueryArgs& q, const KvArgs& kv, cudaStream_t stream) {
    const int heads    = q.tokens > 0 ? q.heads : 0;
    const int kv_heads = kv.rows.tokens > 0 ? kv.kv_heads : 0;
    if (heads > 0 && kv_heads > 0 && q.tokens != kv.rows.tokens) {
        throw std::invalid_argument("inkling2 attention_inputs: Q and K/V of different rows");
    }
    const int tokens = heads > 0 ? q.tokens : kv.rows.tokens;
    if (heads + kv_heads == 0) { return; }
    ninfer::pdl::launch_arch(dim3(tokens, heads + kv_heads), kD, 0, stream, attention_inputs_kernel,
                             q, kv, heads);
    check_launch("attention_inputs");
}

std::size_t attention_workspace_floats(int rows, int query_heads, int splits) {
    const std::size_t n = std::size_t(rows) * query_heads * splits;
    return n * kD + 2 * n;
}

void attention(const AttentionArgs& args, cudaStream_t stream) {
    const int group = args.kv_heads > 0 ? args.query_heads / args.kv_heads : 0;
    if (group < 1 || group > kMaxGroup || group * args.kv_heads != args.query_heads ||
        args.splits < 1 || args.splits > kMaxSplits ||
        (args.out == nullptr && args.out_q.qs == nullptr) ||
        (args.r == nullptr && args.extent > 0)) {
        throw std::invalid_argument("inkling2 attention: 1..4 query heads per key head, 1..512 "
                                    "splits and the relative features of a biased call");
    }
    const int t = args.rows.tokens;
    if (t <= 0) { return; }
    // The planes of a format only the wide run-time reads cover (kv_codec.cuh).
    const bool wide = wide_coding(args.k_plane.coding) || wide_coding(args.v_plane.coding);
    if (args.uniform) {
        if (args.rows.chunk || t > 8 || (args.splits > 1 && args.partial == nullptr)) {
            throw std::invalid_argument("inkling2 attention: a uniform block of 1..8 decode rows");
        }
        if (wide) {
            ninfer::pdl::launch_arch(dim3(1, args.kv_heads, args.splits), 256, 0, stream,
                                     attention_kernel<8, false, true>, args);
        } else {
            ninfer::pdl::launch_arch(dim3(1, args.kv_heads, args.splits), 256, 0, stream,
                                     attention_kernel<8>, args);
        }
        check_launch("attention");
        if (args.splits > 1) {
            ninfer::pdl::launch_arch(dim3(args.query_heads, t, 1), kCombineThreads, 0, stream,
                                     attention_combine_kernel, args);
            check_launch("attention_combine");
        }
        return;
    }
    if (args.rows.chunk) {
        if (args.splits != 1) { throw std::invalid_argument("inkling2 attention: chunk splits"); }
        if (args.far != nullptr) {
            if (args.window != 0 || args.ring != 0) {
                throw std::invalid_argument("inkling2 attention: a far field is a full visit's");
            }
            // Two groups of 32 rows a block; on Volta, whose products are emulated, one group a
            // block where two-group blocks would leave multiprocessors idle (a 256-row scoring
            // call).
            int groups = 2;
#if defined(NINFER_TIER_PASCAL) || defined(NINFER_TIER_VOLTA)
            if (ops::current_device_pre_turing() &&
                std::int64_t(blocks_for(t, 2 * kFarRows)) * args.kv_heads <
                    ops::detail::current_device_multiprocessors(80)) {
                groups = 1;
            }
#endif
            const dim3 grid(blocks_for(t, groups * kFarRows), unsigned(args.kv_heads));
            const unsigned threads = unsigned(64 * group * groups);
            const auto pick = [&]<int Groups, bool Wide>() {
                void (*kernel)(AttentionArgs) = group == 1 ? far_attention_kernel<1, Groups, Wide>
                                                : group == 2
                                                    ? far_attention_kernel<2, Groups, Wide>
                                                : group == 3
                                                    ? far_attention_kernel<3, Groups, Wide>
                                                    : far_attention_kernel<4, Groups, Wide>;
                return kernel;
            };
            const auto launch = [&]<int Groups>() {
                void (*kernel)(AttentionArgs) = wide ? pick.template operator()<Groups, true>()
                                                     : pick.template operator()<Groups, false>();
                ninfer::pdl::launch_arch(grid, threads, 0, stream, kernel, args);
            };
#if defined(NINFER_TIER_PASCAL) || defined(NINFER_TIER_VOLTA)
            if (groups == 1) {
                launch.template operator()<1>();
            } else {
                launch.template operator()<2>();
            }
#else
            launch.template operator()<2>();
#endif
            check_launch("far_attention");
        }
        // The near field on tensor cores for the release's three query heads per KV head; Pascal,
        // Volta, and other groups, on the SIMT kernel.
        bool tensor = group == 3;
#if defined(NINFER_TIER_PASCAL) || defined(NINFER_TIER_VOLTA)
        tensor = tensor && !ops::current_device_pre_turing();
#endif
        if (tensor) {
            const dim3 grid(blocks_for(t, kFarRows), unsigned(args.kv_heads));
            void (*kernel)(AttentionArgs) =
                args.far != nullptr ? (wide ? near_attention_kernel<3, true, true>
                                            : near_attention_kernel<3, true>)
                                    : (wide ? near_attention_kernel<3, false, true>
                                            : near_attention_kernel<3, false>);
            ninfer::pdl::launch_arch(grid, 192, 0, stream, kernel, args);
            check_launch("near_attention");
            return;
        }
        void (*kernel)(AttentionArgs) =
            args.far != nullptr
                ? (wide ? attention_kernel<8, true, true> : attention_kernel<8, true>)
                : (wide ? attention_kernel<8, false, true> : attention_kernel<8>);
        ninfer::pdl::launch_arch(dim3(blocks_for(t, 8), args.kv_heads, 1), 256, 0, stream, kernel,
                                 args);
        check_launch("attention");
        return;
    }
    if (args.row_group < 1 || args.row_group > kMaxRowGroup ||
        (args.row_group > 1 && (args.window != 0 || args.ring != 0)) || args.row_groups < 0) {
        throw std::invalid_argument("inkling2 attention: row groups of 1..4 rows, a full visit's");
    }
    const int groups = args.row_group == 1 || args.row_groups == 0 ? t : std::min(t, args.row_groups);
#if defined(NINFER_TIER_PASCAL) || defined(NINFER_TIER_VOLTA)
    if (ops::current_device_pre_turing()) {
        ninfer::pdl::launch_arch(dim3(groups, args.kv_heads, args.splits), 128 * args.row_group, 0,
                                 stream,
                                 wide ? attention_kernel<1, false, true> : attention_kernel<1>,
                                 args);
        check_launch("attention");
        if (args.splits > 1) {
            ninfer::pdl::launch_arch(dim3(args.query_heads, t, 1), kCombineThreads, 0, stream,
                                     attention_combine_kernel, args);
            check_launch("attention_combine");
        }
        return;
    }
#endif
    // Single rows (decode) take one row an octet; verification groups two.
    const int rows_per_octet = args.row_group == 1 ? 1 : 2;
    const int octets = (args.row_group + rows_per_octet - 1) / rows_per_octet;
    const dim3 grid(unsigned(groups), unsigned(args.kv_heads), unsigned(args.splits));
    const unsigned threads = 32u * kOctetWarps * unsigned(octets);
    const std::size_t fold_bytes = std::size_t(octets) * (kOctetWarps - 1) * rows_per_octet *
                                   kMaxGroup * (kD + 2) * sizeof(float);
    const KvCoding kc = args.k_plane.coding, vc = args.v_plane.coding;
    const auto launch = [&](auto codings) {
        constexpr KvCoding K = decltype(codings)::first, V = decltype(codings)::second;
        if (rows_per_octet == 1) {
            ninfer::pdl::launch_arch(grid, threads, fold_bytes, stream,
                                     decode_attention_kernel<K, V, 1>, args);
        } else {
            ninfer::pdl::launch_arch(grid, threads, fold_bytes, stream,
                                     decode_attention_kernel<K, V, 2>, args);
        }
    };
    if (kc == KvCoding::F16 && vc == KvCoding::F16) {
        launch(Codings<KvCoding::F16, KvCoding::F16>{});
    } else if (kc == KvCoding::Mxfp8 && vc == KvCoding::Mxfp8) {
        launch(Codings<KvCoding::Mxfp8, KvCoding::Mxfp8>{});
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int8G64) {
        launch(Codings<KvCoding::Int8G64, KvCoding::Int8G64>{});
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int4G32) {
        launch(Codings<KvCoding::Int8G64, KvCoding::Int4G32>{});
    } else if (kc == KvCoding::Lloyd4 && vc == KvCoding::Int4G32) {
        launch(Codings<KvCoding::Lloyd4, KvCoding::Int4G32>{});
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Fp8Row) {
        launch(Codings<KvCoding::Fp8Row, KvCoding::Fp8Row>{});
    } else if (kc == KvCoding::Nvfp4G16 && vc == KvCoding::Nvfp4G16) {
        launch(Codings<KvCoding::Nvfp4G16, KvCoding::Nvfp4G16>{});
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Nvfp4G16) {
        launch(Codings<KvCoding::Fp8Row, KvCoding::Nvfp4G16>{});
    } else if (kc == KvCoding::Int4E8 && vc == KvCoding::Int4G32) {
        launch(Codings<KvCoding::Int4E8, KvCoding::Int4G32>{});
    } else if (kc == KvCoding::RootE8 && vc == KvCoding::Int4G32) {
        launch(Codings<KvCoding::RootE8, KvCoding::Int4G32>{});
    } else {
        throw std::invalid_argument("inkling2 attention: K and V planes of a --kv-dtype this family builds");
    }
    check_launch("attention");
    if (args.splits > 1) {
        ninfer::pdl::launch_arch(dim3(args.query_heads, t, 1), kCombineThreads, 0, stream,
                                 attention_combine_kernel, args);
        check_launch("attention_combine");
    }
}

int window_decode_splits(int multiprocessors, int kv_heads, int window) {
    // 16 splits of 1,024 keys (four tiles each) against 12 (six): one row at most 1.6% faster,
    // four or eight rows, each row's blocks of their own, 12-32% slower (RTX 3090, 4090, 5090).
    constexpr int kMostWindowSplits = 12;
    const int most = std::clamp(window / (kSplitTiles * kTile), 1, kMostWindowSplits);
    const std::size_t fold_bytes = std::size_t(kOctetWarps - 1) * kMaxGroup * (kD + 2) * sizeof(float);
    int resident = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, decode_attention_kernel<KvCoding::F16, KvCoding::F16, 1>,
            32 * kOctetWarps, fold_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        resident = 0;
    }
    if (resident <= 0) { return most; }
    return std::clamp(resident * multiprocessors / std::max(1, kv_heads), 1, most);
}

void residual(const ResidualArgs& args, cudaStream_t stream) {
    if (args.rows.tokens <= 0) { return; }
    if (args.mix.query_count > 0) {
        check_mix(args.mix);
        if (args.mix.states[args.mix.count - 1] != args.cur) {
            throw std::invalid_argument("inkling2 residual: the mix's last state is the current one");
        }
    }
    const int threads = row_threads(args.hidden);
    // A short call given the split scratch spreads its rows over one-warp blocks.
    if (args.mix.split != nullptr && args.rows.tokens <= kSplitRows &&
        (args.mix.query_count == 0 || args.mix.tokens == args.rows.tokens)) {
        ninfer::pdl::launch_arch(dim3(unsigned(row_warps(args.hidden)), unsigned(args.rows.tokens)),
                                 32, 0, stream, residual_split_kernel, args);
        check_launch("residual_split");
        if (args.mix.query_count > 0) { mix_split_rows(args.mix, stream); }
        return;
    }
    ninfer::pdl::launch_arch(args.rows.tokens, threads, 0, stream, residual_kernel, args);
    check_launch("residual");
}

void combine_moe_rows(float* rows, const float* weights, int top_k, int hidden, int tokens,
                      cudaStream_t stream) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(hidden), 0, stream, combine_moe_rows_kernel, rows,
                             weights, top_k, hidden);
    check_launch("combine_moe_rows");
}

void keep_products(const ResidualArgs& args, int begin, int end, cudaStream_t stream) {
    if (end <= begin) { return; }
    ninfer::pdl::launch_arch(end - begin, row_threads(args.hidden), 0, stream, keep_products_kernel,
                             args, begin);
    check_launch("keep_products");
}

void keep_history(const float* x, std::int64_t stride, int channels, const std::int32_t* positions,
                  int begin, int end, const History& history, int sequence, cudaStream_t stream) {
    if (end <= begin) { return; }
    ninfer::pdl::launch_arch(end - begin, 256, 0, stream, keep_history_kernel, x, stride, channels,
                             positions, begin, history, sequence);
    check_launch("keep_history");
}

void route(const RouteArgs& args, cudaStream_t stream) {
    if (args.top_k > kMaxExpertsPerToken || args.top_k > args.experts || args.experts > kRouteThreads) {
        throw std::invalid_argument("inkling2 route: at most 16 of 256 experts");
    }
    if (args.tokens <= 0) { return; }
    if (args.sorted.bounds != nullptr) {
        if (args.tokens > kSortedRouteRows || args.experts > kSortedRouteExperts) {
            throw std::invalid_argument("inkling2 route: sorted pairs of at most 8 rows of 128 experts");
        }
        ninfer::pdl::launch_arch(1, args.tokens * kSortedRouteExperts, 0, stream,
                                 route_sorted_kernel, args);
        check_launch("route_sorted");
        return;
    }
    ninfer::pdl::launch_arch(args.tokens, kRouteThreads, 0, stream, route_kernel, args);
    check_launch("route");
}

void situ_rows(const float* gu, std::int64_t stride, int pairs, int width, const float* pair_scale,
               float gate_cap, float up_cap, __nv_bfloat16* out, cudaStream_t stream) {
    if (width % 32 != 0) { throw std::invalid_argument("inkling2 situ_rows: whole 32-value groups"); }
    if (pairs <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(pairs, blocks_for(width, kSituThreads)), kSituThreads, 0, stream,
                             situ_rows_kernel, gu, stride, width, pair_scale, gate_cap, up_cap,
                             out);
    check_launch("situ_rows");
}

void situ_q8(const float* gu, std::int64_t stride, int pairs, int width, const float* pair_scale,
             float gate_cap, float up_cap, std::int8_t* qs, half2* ds, cudaStream_t stream) {
    if (width % 32 != 0) { throw std::invalid_argument("inkling2 situ_q8: whole 32-value groups"); }
    if (pairs <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(pairs, blocks_for(width, kSituThreads)), kSituThreads, 0, stream,
                             situ_q8_kernel, gu, stride, width, pair_scale, gate_cap, up_cap, qs,
                             ds);
    check_launch("situ_q8");
}

void situ_matrix(const float* gu, std::int64_t stride, int pairs, int width,
                 const float* pair_scale, float gate_cap, float up_cap,
                 const ops::gguf::MoeMatrixActivation& plan, const ops::gguf::MoeRouting& routing,
                 void* out, cudaStream_t stream) {
    if (width % 32 != 0 || stride % 4 != 0 || plan.k != width) {
        throw std::invalid_argument("inkling2 situ_matrix: whole 32-value groups of the plan's K");
    }
    if (pairs <= 0) { return; }
    ops::gguf::quantize_moe_glu_activation(
        plan, routing, pairs, SituMiddle{gu, stride, width, pair_scale, gate_cap, up_cap}, out,
        stream);
}

void bf16_rows_f32(const __nv_bfloat16* table, int k, const std::int32_t* ids, int rows,
                   float* out, std::int64_t out_stride, cudaStream_t stream) {
    if (rows <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(unsigned(rows), blocks_for(k, 256)), 256, 0, stream,
                             bf16_rows_f32_kernel, table, k, ids, out, out_stride);
    check_launch("bf16_rows_f32");
}

void softcap_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, float cap,
                  cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, softcap_kernel, in, out, n, cap);
    check_launch("softcap");
}

void softcap_bf16(const float* in, std::int64_t in_stride, __nv_bfloat16* out,
                  std::int64_t out_stride, int width, int rows, float cap, cudaStream_t stream) {
    if (width <= 0 || rows <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(blocks_for(width, 256), rows), 256, 0, stream,
                             softcap_rows_kernel, in, in_stride, out, out_stride, width, cap);
    check_launch("softcap rows");
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, f32_to_bf16_kernel, in, out, n);
    check_launch("f32_to_bf16");
}

void place_rows(const __nv_bfloat16* rows, int count, int hidden, float* h, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(count) * hidden;
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, place_rows_kernel, rows, n, h);
    check_launch("place_rows");
}

void ring_copy(const RingCopyArgs& a, cudaStream_t stream) {
    if (a.end <= a.begin) { return; }
    ninfer::pdl::launch_arch(dim3(a.end - a.begin, a.kv_heads, 1), 64, 0, stream, ring_copy_kernel,
                             a);
    check_launch("ring_copy");
}

void spark_mix(const SparkMixArgs& args, cudaStream_t stream) {
    if (args.end <= args.begin) { return; }
    if (args.tap_count < 1 || args.tap_count > kMaxSparkTaps || args.context_count < 0 ||
        args.context_count + 1 > kMaxSparkMixes || args.slots <= 0) {
        throw std::invalid_argument("inkling2 spark_mix: 1..8 taps and mixes");
    }
    ninfer::pdl::launch_arch(args.end - args.begin, row_threads(args.hidden), 0, stream,
                             spark_mix_kernel, args);
    check_launch("spark_mix");
}

void spark_rotate(const SparkRotateArgs& args, cudaStream_t stream) {
    if (args.end <= args.begin || args.heads <= 0) { return; }
    ninfer::pdl::launch_arch(dim3(args.end - args.begin, args.heads), kD, 0, stream,
                             spark_rotate_kernel, args);
    check_launch("spark_rotate");
}

void add_rows(float* h, const float* y, std::int64_t y_stride, int hidden, int rows,
              cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * hidden;
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, add_rows_kernel, h, y, y_stride,
                             hidden, n);
    check_launch("add_rows");
}

void silu_mul(const float* gu, int width, int rows, __nv_bfloat16* out, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(rows) * width;
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, silu_mul_kernel, gu, width, n,
                             out);
    check_launch("silu_mul");
}

std::size_t spark_step_floats() { return std::size_t(3 * kSparkRank) + kSparkCandidates; }

std::size_t spark_candidates_bytes(int rows) {
    return std::size_t(std::max(rows, 0)) * sizeof(CandidateRow);
}

void spark_candidates(const float* base, std::int64_t stride, int vocab, int rows,
                      std::int32_t* ids, float* values, void* workspace, cudaStream_t stream) {
    constexpr int count = kSparkCandidates;
    if (rows < 1 || vocab < count || stride < vocab || workspace == nullptr) {
        throw std::invalid_argument("inkling2 spark_candidates: invalid rows, vocabulary or workspace");
    }
    auto* w = static_cast<CandidateRow*>(workspace);
    CUDA_CHECK(cudaMemsetAsync(w, 0, spark_candidates_bytes(rows), stream));
    const dim3 grid(kCandidateSlices, unsigned(rows));
    ninfer::pdl::launch_arch(grid, kCandidateThreads, 0, stream, candidates_high_kernel, base, stride,
                             vocab, w);
    check_launch("spark_candidates high");
    ninfer::pdl::launch_arch(grid, kCandidateThreads, 0, stream, candidates_low_kernel, base, stride,
                             vocab, count, w);
    check_launch("spark_candidates low");
    ninfer::pdl::launch_arch(grid, kCandidateThreads, 0, stream, candidates_count_kernel, base,
                             stride, vocab, count, w);
    check_launch("spark_candidates count");
    ninfer::pdl::launch_arch(grid, kCandidateThreads, 0, stream, candidates_write_kernel, base,
                             stride, vocab, count, w, ids, values);
    check_launch("spark_candidates write");
}

void spark_score(const SparkStepArgs& a, cudaStream_t stream) {
    if (a.row < 1 || a.hidden_size % 4 != 0 || a.cap <= 0.0f || a.candidate_ids == nullptr ||
        a.candidate_values == nullptr || (a.scores != nullptr && a.vocab < kSparkCandidates)) {
        throw std::invalid_argument("inkling2 spark_step: invalid step");
    }
    const int k = 2 * kSparkRank + 2 * a.hidden_size;
    ninfer::pdl::launch_arch(3 * kSparkRank / 8, 256, std::size_t(k) * 4, stream,
                             spark_joint_kernel, a);
    check_launch("spark_joint");
    if (a.scores != nullptr) {
        ninfer::pdl::launch_arch(blocks_for(a.vocab, 256), 256, 0, stream, spark_clear_kernel,
                                 a.scores, a.vocab);
        check_launch("spark_clear");
    }
    ninfer::pdl::launch_arch(kSparkCandidates / 8, 256, 0, stream, spark_logits_kernel, a);
    check_launch("spark_logits");
}

void spark_take(const SparkStepArgs& a, cudaStream_t stream) {
    ninfer::pdl::launch_arch(1, kSparkPickThreads, 0, stream, spark_pick_kernel, a);
    check_launch("spark_pick");
}

void spark_step(const SparkStepArgs& a, cudaStream_t stream) {
    spark_score(a, stream);
    spark_take(a, stream);
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, add_fixed_kernel, sums,
                             static_cast<const unsigned long long*>(products), flag, n);
    check_launch("add_fixed");
}

} // namespace ninfer::models::inkling2::kernels
