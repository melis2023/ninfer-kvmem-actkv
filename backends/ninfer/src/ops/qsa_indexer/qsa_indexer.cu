// ninfer::ops - the block indexer of Qwen3.8-Flash-Next's sparse attention (contract in
// include/ninfer/ops/qsa_indexer.h). Pooling runs one CTA per completed block. Selection scores the
// blocks into workspace, a few tokens with CTAs of up to eight queries and a span of blocks,
// prompts in tiles of tokens x blocks (grids sized by the capacity, so a graph replays them at any
// position). Up to 6,144 blocks, one CTA per query then runs a radix select of the 512th key and
// two ordered passes that keep ties at the lower block index and write the blocks in increasing
// order (ops/common/radix_select.cuh). A longer row is cut into parts of 4,096 blocks: the query's
// bound, a key that a sample of the row places below its 512th, lets each part keep the few keys of
// at least the bound in one read of the row, and one CTA selects the query's 512 among those.
#include "ninfer/ops/qsa_indexer.h"
#include "ops/common/direct_weight.cuh"
#include "ops/common/fp8_device.cuh"
#include "ninfer/ops/rope.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/math.h"
#include "ops/common/mma.cuh"
#include "ops/common/pre_sm80.cuh"
#include "ops/common/radix_select.cuh"
#include "ops/common/rope_angle.cuh"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim     = 128;
constexpr int kHeads       = 4;
constexpr int kRotaryPairs = 32;
constexpr int kBlock       = 4;
constexpr int kTopBlocks   = 512;
constexpr int kProjection  = kHeads * kHeadDim + kHeadDim;
constexpr int kThreads     = 512;

// Each physical KV page contains 16 independently scored blocks. Selection
// and tie breaking always use the logical block number.
__device__ __forceinline__ std::int64_t key_row(int block, const int* pages) {
    return pages ? std::int64_t(pages[block / 16]) * 16 + block % 16 : block;
}
__device__ __forceinline__ std::int64_t key_offset(int block, const int* pages) {
    return key_row(block, pages) * kHeadDim;
}

// Bytes of a row of INT8 pooled keys: 128 values, then their FP32 scale.
constexpr int kInt8Row = kQsaPooledInt8Row;

// The pooled keys' formats (qsa_indexer.h), a template choice of the kernels that read or write
// them.
constexpr int kKeysFp32 = 0;
constexpr int kKeysBf16 = 1;
constexpr int kKeysInt8 = 2;
constexpr int kKeysFp8  = 3;

// Four E4M3 codes, the low byte first, as FP32. sm_89 and newer convert pairs in one instruction.
// Elsewhere cuda_fp8.h's conversion is a software routine, and a code's seven magnitude bits moved
// into an FP16's exponent and mantissa give the same value times 2^-8: the exponent biases are 7 and
// 15, and an E4M3 subnormal (exponent 0) lands on an FP16 subnormal. FP16 to FP32 and the product
// with 2^8 are exact, so both paths read every finite code exactly.
__device__ __forceinline__ float4 e4m3x4_to_float4(unsigned codes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw low  = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(codes & 0xffffu), __NV_E4M3);
    const __half2_raw high = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(codes >> 16), __NV_E4M3);
    const float2 a = __half22float2(__half2(low)), b = __half22float2(__half2(high));
    return make_float4(a.x, a.y, b.x, b.y);
#else
    // Codes 0 and 1 at bits 8-15 and 24-31, then 2 and 3: each one's sign at an FP16's bit 15 and
    // its magnitude at bits 7-13.
    const unsigned spread[2] = {__byte_perm(codes, 0u, 0x1404u), __byte_perm(codes, 0u, 0x3424u)};
    float2 pair[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned bits = (spread[i] & 0x80008000u) | ((spread[i] >> 1) & 0x3f803f80u);
        pair[i]             = __half22float2(*reinterpret_cast<const __half2*>(&bits));
    }
    return make_float4(pair[0].x * 256.0f, pair[0].y * 256.0f, pair[1].x * 256.0f,
                       pair[1].y * 256.0f);
#endif
}

// Dims [4 quad, 4 quad + 4) of row `row` of the pooled keys: FP32, BF16 widened, INT8 read as
// q * scale, or E4M3 widened.
template <int Keys>
__device__ __forceinline__ float4 key_quad(const void* keys, std::int64_t row, int quad) {
    if constexpr (Keys == kKeysBf16) {
        const uint2 bits = reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(keys) +
                                                          row * kHeadDim)[quad];
        return make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                           __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u));
    } else if constexpr (Keys == kKeysFp8) {
        return e4m3x4_to_float4(reinterpret_cast<const unsigned*>(
            static_cast<const unsigned char*>(keys) + row * kHeadDim)[quad]);
    } else if constexpr (Keys == kKeysInt8) {
        const auto* base  = static_cast<const unsigned char*>(keys) + row * kInt8Row;
        const char4 q     = reinterpret_cast<const char4*>(base)[quad];
        const float scale = *reinterpret_cast<const float*>(base + kHeadDim);
        return make_float4(static_cast<float>(q.x) * scale, static_cast<float>(q.y) * scale,
                           static_cast<float>(q.z) * scale, static_cast<float>(q.w) * scale);
    } else {
        return reinterpret_cast<const float4*>(static_cast<const float*>(keys) +
                                               row * kHeadDim)[quad];
    }
}

// The scalar scoring CTA: eight warps of eight blocks a pass, for up to kScoreQueries queries.
constexpr int kScoreThreads = 256;
constexpr int kScoreWarps   = kScoreThreads / 32;
constexpr int kWarpBlocks   = 8; // eight blocks of four heads: a dot sum per lane
constexpr int kPassBlocks   = kScoreWarps * kWarpBlocks;
constexpr int kScoreQueries = 8;
constexpr int kScorePasses  = 8;
// Prompt tiles: queries prepared once per token, then scored in tiles of tokens x blocks.
constexpr int kTileThreads  = 256;
constexpr int kTileBlocks   = 64;
constexpr int kStageDims    = 16;
constexpr int kWideTokens   = 32;
constexpr int kNarrowTokens = 16;
constexpr int kTensorTokens = 32;
constexpr int kTensorBlocks = 128;
// Below these token counts the scalar kernel is faster: the tiles' separate query kernel and
// eight dependent stages cost 9-25 us, which a context of 525-700 blocks does not repay.
constexpr int kTileMinTokens   = 64;
constexpr int kTensorMinTokens = 80;
// A split selection's part, and the blocks past which rows split: one CTA reads a whole row three
// to five times, which below about 6,000 blocks costs less than the split's stages (RTX 4090, 1-8
// queries).
constexpr int kPartBlocks  = 4096;
constexpr int kWholeBlocks = 3 * kPartBlocks / 2;
// How many times a split selection's parts may fill the SMs in one launch (one_select_launch). On
// an RTX 4090 (128 SMs), 3-8 queries over a capacity of 64 parts take 1-3 us less in one launch
// than in three at most depths.
constexpr int kOneLaunchWaves = 4;
// The kept keys a query's parts share, with their blocks: its last CTA holds both in shared memory
// (32 KiB). A row that keeps more (thousands of ties at the bound) is selected whole.
constexpr int kRowEntries = 4096;
constexpr int kMaxParts   = 1024; // of the 4,194,240 blocks a call takes at most
// The stride of a row's sample: about 1,024 keys, or one in 96 of a longer row.
constexpr int kSampleKeys   = 1024;
constexpr int kSampleStride = 96;
constexpr int kMostSamples  = 4096;
// Each query's keys take four bytes a block, and queries are selected independently, so a call past
// the caller's budget runs span after span of a multiple of this many queries in it.
constexpr int kSelectSpan = 256;

// A scalar scoring CTA's queries and passes of kPassBlocks blocks.
struct ScalarPlan {
    int per_cta = 1;
    int passes  = 1;
};

// The CTAs of `plan` for `tokens` queries over `blocks` blocks.
__host__ __device__ inline int scalar_ctas(int tokens, int blocks, ScalarPlan plan) {
    const int spans = (blocks + kPassBlocks - 1) / kPassBlocks;
    return (spans + plan.passes - 1) / plan.passes * ((tokens + plan.per_cta - 1) / plan.per_cta);
}

// The plan of `tokens` queries over the `blocks` the last of them sees: the most queries times
// passes a CTA takes (more passes at a tie) while the CTAs keep every SM busy. A CTA's queries share
// each key read and its passes share its queries' preparation; one query takes at most two passes,
// whose many CTAs at long contexts hide the reads' latency better than eight. Measured on an RTX
// 3090 at 1-63 tokens and 2,048-262,144 blocks: within 27% of the best plan at every point and 1%
// over all, and at least 3% faster than one query a CTA over one pass of 512 threads.
__host__ __device__ inline ScalarPlan scalar_plan(int tokens, int blocks, int multiprocessors) {
    ScalarPlan plan;
    for (int per_cta = 1; per_cta <= kScoreQueries; per_cta *= 2) {
        if (per_cta > 1 && per_cta >= 2 * tokens) { break; }
        for (int passes = 1; passes <= kScorePasses; passes *= 2) {
            if (tokens == 1 && passes > 2) { break; }
            if (scalar_ctas(tokens, blocks, {per_cta, passes}) < multiprocessors) { break; }
            if (per_cta * passes > plan.per_cta * plan.passes ||
                (per_cta * passes == plan.per_cta * plan.passes && passes > plan.passes)) {
                plan = {per_cta, passes};
            }
        }
    }
    return plan;
}

// fl32(1e7^(-2i/64)) for i < 32: the text RoPE frequencies of theta 1e7 over 64 rotary dims.
__device__ __forceinline__ float rope_frequency(int pair) {
    return static_cast<float>(exp(-(2.0 * pair / 64.0) * 16.11809565095832)); // ln(1e7)
}

// YaRN's rotation: each pair's inverse frequency and the attention factor on cos and sin. A kernel
// parameter, so a captured graph keeps it. The kernels take it as a template choice: their unscaled
// instantiation is the original code, so it rounds as before.
struct QsaRope {
    float inverse_frequency[kRotaryPairs];
    float attention_factor;
    int scaled;
};

// cos and sin of pair `pair` at `position` under YaRN.
__device__ __forceinline__ void yarn_sincos(const QsaRope& rope, int pair, int position,
                                            float* sine, float* cosine) {
    rope_sincos(static_cast<float>(position), rope.inverse_frequency[pair], sine, cosine);
    *sine *= rope.attention_factor;
    *cosine *= rope.attention_factor;
}

// RMSNorm of a 128-vector held one value per thread of a 128-thread group, then the
// rotate-half rotation of its first 64 dims at `position`. `values` is the group's shared row.
template <bool Yarn>
__device__ void norm_rope_row(float* values, DirectWeight weight, float eps, bool unit_offset,
                              int position, int lane128, float* reduce, const QsaRope& rope) {
    const float x = values[lane128];
    float square  = x * x;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
    const int warp = lane128 >> 5;
    if ((lane128 & 31) == 0) reduce[warp] = square;
    __syncwarp();
    __syncthreads();
    const float total = reduce[0] + reduce[1] + reduce[2] + reduce[3];
    const float normed =
        x * rsqrtf(total / kHeadDim + eps) * ((unit_offset ? 1.0f : 0.0f) + weight[lane128]);
    __syncthreads();
    values[lane128] = normed;
    __syncthreads();
    if (lane128 < kRotaryPairs) {
        float sine, cosine;
        if constexpr (Yarn) {
            yarn_sincos(rope, lane128, position, &sine, &cosine);
        } else {
            rope_sincos(static_cast<float>(position), rope_frequency(lane128), &sine, &cosine);
        }
        const float x1 = values[lane128], x2 = values[lane128 + kRotaryPairs];
        values[lane128]                = x1 * cosine - x2 * sine;
        values[lane128 + kRotaryPairs] = x2 * cosine + x1 * sine;
    }
    __syncthreads();
}

// Writes a thread's value of the raw keys of the incomplete block after `kept` positions from
// `first_position` on, each at slot position mod 4: from the projection, or for a position before
// the call from the tail `from`, in place already when `to` is the same buffer.
__device__ __forceinline__ void advance_tail(const __nv_bfloat16* projection, int first_position,
                                             int kept, const float* from, float* to, int d) {
    const int end   = first_position + kept;
    const int start = end / kBlock * kBlock; // first position of the incomplete block
    for (int position = from == to ? max(start, first_position) : start; position < end;
         ++position) {
        const int at = (position % kBlock) * kHeadDim + d;
        to[at] =
            position < first_position
                ? from[at]
                : __bfloat162float(projection[static_cast<std::int64_t>(position - first_position) *
                                                  kProjection +
                                              kHeads * kHeadDim + d]);
    }
}

// One 128-thread CTA per block completing in the call: mean of its four raw keys (from the tail
// or the projection), norm, rope at the block's first position. The grid covers every block a call
// of `tokens` can complete; a CTA past the call's completed blocks has nothing to do. With `next`
// (a call of one CTA) the CTA then moves the tail over the call, as qsa_tail_kernel does. An INT8
// store keeps the key quantized by its largest magnitude, a BF16 or E4M3 one rounded
// (qsa_indexer.h).
template <bool Yarn, int Keys>
__global__ void __launch_bounds__(kHeadDim)
    qsa_pool_kernel(const __nv_bfloat16* projection, const int* first, int tokens,
                    DirectWeight key_norm, float eps, bool unit_offset, const float* tail,
                    float* next, int capacity, void* pooled, const int* pages, const QsaRope rope) {
    __shared__ float row[kHeadDim];
    __shared__ float reduce[4];
    pdl::arch_enter_glue();
    projection               = pdl::arch_coherent(projection);
    tail                     = pdl::arch_coherent(tail);
    const int first_position = *pdl::arch_coherent(first);
    const int block          = first_position / kBlock + static_cast<int>(blockIdx.x);
    const int d              = threadIdx.x;
    if (block >= (first_position + tokens) / kBlock || block >= capacity) {
        if (next != nullptr) { advance_tail(projection, first_position, tokens, tail, next, d); }
        return;
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kBlock; ++i) {
        const int position = block * kBlock + i;
        sum += position < first_position
                   ? tail[(position % kBlock) * kHeadDim + d]
                   : __bfloat162float(projection[static_cast<std::int64_t>(position - first_position) *
                                                     kProjection +
                                                 kHeads * kHeadDim + d]);
    }
    if (next != nullptr) { advance_tail(projection, first_position, tokens, tail, next, d); }
    row[d] = sum * 0.25f;
    __syncthreads();
    norm_rope_row<Yarn>(row, key_norm, eps, unit_offset, block * kBlock, d, reduce, rope);
    const std::int64_t at = key_row(block, pages);
    if constexpr (Keys == kKeysBf16) {
        static_cast<__nv_bfloat16*>(pooled)[at * kHeadDim + d] = __float2bfloat16_rn(row[d]);
    } else if constexpr (Keys == kKeysFp8) {
        static_cast<__nv_fp8_storage_t*>(pooled)[at * kHeadDim + d] =
            __nv_cvt_float_to_fp8(row[d], __NV_SATFINITE, __NV_E4M3);
    } else if constexpr (Keys == kKeysInt8) {
        // norm_rope_row's last barrier follows its last read of `reduce`.
        float magnitude = fabsf(row[d]);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            magnitude = fmaxf(magnitude, __shfl_xor_sync(0xffffffffu, magnitude, offset));
        }
        if ((d & 31) == 0) reduce[d >> 5] = magnitude;
        __syncthreads();
        const float largest = fmaxf(fmaxf(reduce[0], reduce[1]), fmaxf(reduce[2], reduce[3]));
        const float inverse = largest > 0.0f ? 127.0f / largest : 0.0f;
        const int q         = max(-127, min(127, __float2int_rn(row[d] * inverse)));
        auto* base          = static_cast<unsigned char*>(pooled) + at * kInt8Row;
        reinterpret_cast<signed char*>(base)[d] = static_cast<signed char>(q);
        if (d == 0) { *reinterpret_cast<float*>(base + kHeadDim) = largest / 127.0f; }
    } else {
        static_cast<float*>(pooled)[at * kHeadDim + d] = row[d];
    }
}

__global__ void qsa_tail_kernel(const __nv_bfloat16* projection, const int* first, int tokens,
                                float* tail) {
    pdl::arch_enter_glue();
    advance_tail(pdl::arch_coherent(projection), *pdl::arch_coherent(first), tokens, tail, tail,
                 threadIdx.x);
}

// One CTA per indexer of a qsa_indexer_advance launch.
constexpr int kAdvanceRows = 32;

struct QsaAdvanceRows {
    const __nv_bfloat16* projection[kAdvanceRows];
    const float* from[kAdvanceRows];
    float* to[kAdvanceRows];
    int shift[kAdvanceRows];
};

__global__ void qsa_advance_kernel(const QsaAdvanceRows rows, const int* first, const int* kept,
                                   int tokens) {
    pdl::arch_enter_glue();
    const int row = blockIdx.x;
    const int m   = kept != nullptr ? min(max(*pdl::arch_coherent(kept), 0), tokens) : tokens;
    advance_tail(pdl::arch_coherent(rows.projection[row]),
                 *pdl::arch_coherent(first) + rows.shift[row], m,
                 pdl::arch_coherent(rows.from[row]), rows.to[row], threadIdx.x);
}

// Orderable key of a non-negative or negative float: larger floats give larger keys.
__device__ __forceinline__ unsigned order_key(float value) {
    const unsigned bits = __float_as_uint(value);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

// One query preparation per token, shared by every block tile. Keep the original FP32
// normalization/reduction and angle boundaries; only its materialization location changes.
template <bool Yarn>
__global__ void __launch_bounds__(kThreads)
    qsa_query_kernel(const __nv_bfloat16* projection, const int* first, DirectWeight query_norm,
                     float eps, bool unit_offset, float* queries, const QsaRope rope) {
    __shared__ float row[kHeads * kHeadDim];
    __shared__ float reduce[kHeads][4];
    const int tid = threadIdx.x, head = tid / kHeadDim, lane = tid % kHeadDim;
    const int t = blockIdx.x, position = *first + t;
    if ((position + 1) / kBlock <= kTopBlocks) { return; }
    row[tid] = __bfloat162float(projection[static_cast<std::int64_t>(t) * kProjection + tid]);
    __syncthreads();
    norm_rope_row<Yarn>(row + head * kHeadDim, query_norm, eps, unit_offset, position, lane,
                        reduce[head], rope);
    queries[static_cast<std::int64_t>(t) * kHeads * kHeadDim + tid] = row[tid];
}

// Prompt scoring tiles: a 256-thread CTA scores Tok tokens (4 Tok query rows, one per head) against
// 64 blocks in FP32 FMA, a 16 x 16 thread grid where each thread owns Tok / 16 tokens and four
// blocks 1 apart. Dims arrive in eight 16-dim stages through double-buffered shared memory, the
// next stage's loads in flight while the current one is multiplied. Each stage's 16 products run in
// a fresh partial that is then added to the total: one FMA chain over all 128 dims erred up to
// 9.8e-8 of the products' absolute sum, the partials 4.6e-8 (the scalar route 4.4e-8) on an RTX
// 3090, 4090, 5090, 5060 Ti, 2080 Ti, Tesla V100 and A100. GeForce parts multiply FP32 as fast as
// TF32 on their tensor cores, which need three products for FP32 accuracy: at 512 tokens and 32768
// blocks the wide tile took 0.28-0.35 of the time of the earlier 3xTF32 MMA route on the RTX 3090,
// 4090, 5090 and 5060 Ti, and 0.33-0.42 of its FMA form on the 2080 Ti and V100.
template <int Tok, int Keys>
__global__ void __launch_bounds__(kTileThreads, 2)
    qsa_tile_score_kernel(const float* __restrict__ queries, const int* __restrict__ first,
                          const void* __restrict__ pooled, const int* pages,
                          unsigned* __restrict__ keys_workspace, int tokens, int capacity) {
    constexpr int kTokensPerThread = Tok / 16;
    constexpr int kRows            = Tok * kHeads;
    constexpr int kParts           = kStageDims / 4;          // float4 loads per row and stage
    constexpr int kLines           = kTileThreads / kParts;   // rows one pass of loads covers
    constexpr int kQueryLoads      = kRows / kLines;
    constexpr int kKeyLoads        = kTileBlocks / kLines;
    constexpr int kStages          = kHeadDim / kStageDims;
    static_assert(Tok % 16 == 0 && kRows % kLines == 0 && kTileBlocks % kLines == 0,
                  "whole passes of loads");
    // Rows padded by four floats, which keeps the float4 reads aligned.
    __shared__ __align__(16) float query_tile[2][kStageDims][kRows + 4];
    __shared__ __align__(16) float key_tile[2][kStageDims][kTileBlocks + 4];
    const int tid = threadIdx.x;
    const int t0 = blockIdx.x * Tok, b0 = blockIdx.y * kTileBlocks;
    const int start  = *first;
    const int blocks = min((start + min(t0 + Tok, tokens)) / kBlock, capacity);
    if (blocks <= kTopBlocks || b0 >= blocks) { return; }
    const int part = tid % kParts, line = tid / kParts;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* query_src[kQueryLoads];
    bool query_ok[kQueryLoads];
#pragma unroll
    for (int l = 0; l < kQueryLoads; ++l) {
        const int row   = line + kLines * l;
        const int token = t0 + row / kHeads;
        query_ok[l]     = token < tokens && (start + token + 1) / kBlock > kTopBlocks;
        query_src[l]    = reinterpret_cast<const float4*>(
                           queries + (static_cast<std::int64_t>(t0) * kHeads + row) * kHeadDim) +
                       part;
    }
    std::int64_t key_at[kKeyLoads];
    bool key_ok[kKeyLoads];
#pragma unroll
    for (int l = 0; l < kKeyLoads; ++l) {
        const int row = line + kLines * l;
        key_ok[l]     = b0 + row < blocks;
        key_at[l]     = key_row(key_ok[l] ? b0 + row : 0, pages);
    }
    float4 query_v[kQueryLoads], key_v[kKeyLoads];
    const auto load = [&](int stage) {
#pragma unroll
        for (int l = 0; l < kQueryLoads; ++l) {
            query_v[l] = query_ok[l] ? query_src[l][kParts * stage] : zero;
        }
#pragma unroll
        for (int l = 0; l < kKeyLoads; ++l) {
            key_v[l] = key_ok[l] ? key_quad<Keys>(pooled, key_at[l], kParts * stage + part)
                                 : zero;
        }
    };
    const auto put = [&](int buffer) {
#pragma unroll
        for (int l = 0; l < kQueryLoads; ++l) {
            const int row = line + kLines * l;
            query_tile[buffer][4 * part + 0][row] = query_v[l].x;
            query_tile[buffer][4 * part + 1][row] = query_v[l].y;
            query_tile[buffer][4 * part + 2][row] = query_v[l].z;
            query_tile[buffer][4 * part + 3][row] = query_v[l].w;
        }
#pragma unroll
        for (int l = 0; l < kKeyLoads; ++l) {
            const int row = line + kLines * l;
            key_tile[buffer][4 * part + 0][row] = key_v[l].x;
            key_tile[buffer][4 * part + 1][row] = key_v[l].y;
            key_tile[buffer][4 * part + 2][row] = key_v[l].z;
            key_tile[buffer][4 * part + 3][row] = key_v[l].w;
        }
    };
    load(0);
    put(0);
    __syncthreads();
    const int tx = tid & 15, ty = tid >> 4;
    constexpr int kOwnRows = 4 * kTokensPerThread;
    float total[kOwnRows][4];
#pragma unroll
    for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) total[i][j] = 0.0f;
    }
#pragma unroll 1
    for (int stage = 0; stage < kStages; ++stage) {
        const int buffer = stage & 1;
        if (stage + 1 < kStages) { load(stage + 1); }
        float partial[kOwnRows][4];
#pragma unroll
        for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) partial[i][j] = 0.0f;
        }
#pragma unroll
        for (int d = 0; d < kStageDims; ++d) {
            float q[kOwnRows];
#pragma unroll
            for (int k = 0; k < kTokensPerThread; ++k) {
                const float4 x =
                    *reinterpret_cast<const float4*>(&query_tile[buffer][d][4 * (ty + 16 * k)]);
                q[4 * k + 0] = x.x;
                q[4 * k + 1] = x.y;
                q[4 * k + 2] = x.z;
                q[4 * k + 3] = x.w;
            }
            const float4 key = *reinterpret_cast<const float4*>(&key_tile[buffer][d][4 * tx]);
            const float kv[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
            for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) partial[i][j] = fmaf(q[i], kv[j], partial[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < kOwnRows; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) total[i][j] += partial[i][j];
        }
        if (stage + 1 < kStages) { put(buffer ^ 1); }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < kTokensPerThread; ++k) {
        const int t       = t0 + ty + 16 * k;
        const int visible = min((start + t + 1) / kBlock, capacity);
        if (t < tokens && visible > kTopBlocks) {
            unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + 4 * tx + j;
                if (b < visible) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) score += fmaxf(total[4 * k + h][j], 0.0f);
                    keys[b] = order_key(score);
                }
            }
        }
    }
}

// The A100 class's prompt tile: 32 tokens x 128 blocks per 256-thread CTA in m16n8k8 TF32 MMA,
// whose TF32 rate there is eight times its FP32 FMA rate (0.63 of the wide SIMT tile's time and
// 0.39 of the earlier route's at 512 tokens and 32768 blocks). Each FP32 operand splits into a TF32
// high part and its TF32 residual; three products omit low*low. Each 8-dim step starts the high
// product and the two cross products in zeroed accumulators and adds them to the FP32 total in
// registers: the tensor cores lose bits when they add products into a larger accumulator, and one
// fragment accumulating all 16 steps erred up to 6.7e-7 of the products' absolute sum and selected
// blocks outside the contract's 1e-5 tie band on an RTX 5060 Ti. Per-step accumulators err at most
// 4.7e-8. Eight warps: warp & 1 takes tokens 16 (warp & 1) to 16 (warp & 1) + 15, warp >> 1 blocks
// 32 (warp >> 1) to 32 (warp >> 1) + 31; MMA k index c is dim 2c of the step's eight and c + 4 dim
// 2c + 1, for queries and keys alike. Only an sm_80 image runs it (tensor_scoring_here); the other
// images hold a trap in its place.
__global__ void __launch_bounds__(kTileThreads, 1)
    qsa_tensor_score_kernel(const float* __restrict__ queries, const int* __restrict__ first,
                            const float* __restrict__ pooled, const int* pages,
                            unsigned* __restrict__ keys_workspace, int tokens, int capacity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 800
    (void)queries, (void)first, (void)pooled, (void)keys_workspace, (void)tokens, (void)capacity;
    __trap();
#else
    namespace wmma = nvcuda::wmma;
    constexpr int kTiles  = kTensorBlocks / 32; // n8 tiles per warp
    constexpr int kSteps  = kHeadDim / 8;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0 = blockIdx.x * kTensorTokens, b0 = blockIdx.y * kTensorBlocks;
    const int start  = *first;
    const int blocks = min((start + min(t0 + kTensorTokens, tokens)) / kBlock, capacity);
    if (blocks <= kTopBlocks || b0 >= blocks) { return; }
    const float* query_base[2];
    bool query_ok[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int token  = t0 + 16 * wm + g + 8 * half;
        query_ok[half]   = token < tokens && (start + token + 1) / kBlock > kTopBlocks;
        query_base[half] = queries + static_cast<std::int64_t>(token) * kHeads * kHeadDim + 2 * c;
    }
    const float* key_base[kTiles];
    bool key_ok[kTiles];
#pragma unroll
    for (int n = 0; n < kTiles; ++n) {
        const int b  = b0 + 8 * kTiles * wn + 8 * n + g;
        key_ok[n]    = b < blocks;
        key_base[n]  = pooled + key_offset(key_ok[n] ? b : 0, pages) + 2 * c;
    }
    const float2 zero = make_float2(0.0f, 0.0f);
    const auto load = [&](int step, float2 (&query_v)[2][kHeads], float2 (&key_v)[kTiles]) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                query_v[half][h] = query_ok[half] ? *reinterpret_cast<const float2*>(
                                                        query_base[half] + h * kHeadDim + 8 * step)
                                                  : zero;
            }
        }
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            key_v[n] = key_ok[n] ? *reinterpret_cast<const float2*>(key_base[n] + 8 * step) : zero;
        }
    };
    const auto split = [](float x, unsigned& high, unsigned& low) {
        const float h = wmma::__float_to_tf32(x);
        high          = __float_as_uint(h);
        low           = __float_as_uint(wmma::__float_to_tf32(x - h));
    };
    float2 query_v[2][kHeads], key_v[kTiles];
    load(0, query_v, key_v);
    float total[kHeads][kTiles][4];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[h][n][e] = 0.0f;
        }
    }
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        float2 query_next[2][kHeads], key_next[kTiles];
        if (step + 1 < kSteps) { load(step + 1, query_next, key_next); }
        unsigned key_high[kTiles][2], key_low[kTiles][2];
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            split(key_v[n].x, key_high[n][0], key_low[n][0]);
            split(key_v[n].y, key_high[n][1], key_low[n][1]);
        }
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float x[4] = {query_v[0][h].x, query_v[1][h].x, query_v[0][h].y,
                                query_v[1][h].y};
            unsigned high[4], low[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) split(x[i], high[i], low[i]);
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
                float product[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cross[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_tf32_bits(product[0], product[1], product[2], product[3], high[0], high[1],
                              high[2], high[3], key_high[n][0], key_high[n][1]);
                mma_tf32_bits(cross[0], cross[1], cross[2], cross[3], high[0], high[1], high[2],
                              high[3], key_low[n][0], key_low[n][1]);
                mma_tf32_bits(cross[0], cross[1], cross[2], cross[3], low[0], low[1], low[2],
                              low[3], key_high[n][0], key_high[n][1]);
#pragma unroll
                for (int e = 0; e < 4; ++e) total[h][n][e] += product[e] + cross[e];
            }
        }
        if (step + 1 < kSteps) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int h = 0; h < kHeads; ++h) query_v[half][h] = query_next[half][h];
            }
#pragma unroll
            for (int n = 0; n < kTiles; ++n) key_v[n] = key_next[n];
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int t       = t0 + 16 * wm + g + 8 * half;
        const int visible = min((start + t + 1) / kBlock, capacity);
        if (t < tokens && visible > kTopBlocks) {
            unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int b = b0 + 8 * kTiles * wn + 8 * n + 2 * c + e;
                    if (b < visible) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < kHeads; ++h) {
                            score += fmaxf(total[h][n][2 * half + e], 0.0f);
                        }
                        keys[b] = order_key(score);
                    }
                }
            }
        }
    }
#endif
}

// One step of a transposed butterfly over the 2N sums v[0, 2N): a lane with `bit` set keeps
// v[N, 2N), the other v[0, N), and each kept sum adds its partner lane's. The kept sums move to
// v[0, N), each the addition a butterfly of that sum alone makes at this step, so after the steps
// of bits 16 to 1 lane l holds the warp's total of sum l, rounded as a butterfly would round it.
template <int N>
__device__ __forceinline__ void fold_sums(float* v, int lane, int bit) {
    const bool upper = (lane & bit) != 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float send = upper ? v[i] : v[i + N];
        const float keep = upper ? v[i + N] : v[i];
        v[i]             = keep + __shfl_xor_sync(0xffffffffu, send, bit);
    }
}

// The scores of the blocks a query sees, as orderable keys (the 1/sqrt(128) scale does not change
// the order); a query that sees at most 512 blocks needs none. The plan (scalar_plan) follows the
// blocks the call's last query sees, so a graph replayed at any position keeps the SMs busy: CTA i
// takes `per_cta` queries of group i / spans and `passes` x 64 blocks of span i % spans, and the
// CTAs past the plan's have none. Each warp prepares query heads (the RMSNorm's four 32-dim partial
// sums, their sum and the rotation, as one 128-thread group of a head computes them), then scores
// eight blocks a pass, each key read once for all the CTA's queries: a lane's four dims against
// every head, and the 32 sums of eight blocks and four heads in one transposed butterfly
// (fold_sums) whose additions are those of 32 separate butterflies, so the keys are those of a
// warp per block and query.
template <bool Yarn, int Keys>
__global__ void __launch_bounds__(kScoreThreads)
    qsa_score_kernel(const __nv_bfloat16* projection, const int* first, DirectWeight query_norm,
                     float eps, bool unit_offset, const void* pooled, const int* pages,
                     unsigned* __restrict__ keys_workspace, int capacity, int tokens,
                     int multiprocessors, const QsaRope rope, unsigned* __restrict__ state) {
    __shared__ __align__(16) float query[kScoreQueries][kHeads * kHeadDim];
    pdl::arch_enter_glue();
    projection    = pdl::arch_coherent(projection);
    first         = pdl::arch_coherent(first);
    pooled        = pdl::arch_coherent(pooled);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // A split selection's finished parts and kept keys, from zero (qsa_split_select_kernel).
    if (state != nullptr && blockIdx.x == 0) {
        for (int i = tid; i < 2 * tokens; i += kScoreThreads) state[i] = 0;
    }
    const int seen = min((*first + tokens) / kBlock, capacity);
    // No plan takes more CTAs than one query and one pass each.
    if (seen <= kTopBlocks ||
        static_cast<int>(blockIdx.x) >= (seen + kPassBlocks - 1) / kPassBlocks * tokens) {
        return;
    }
    const ScalarPlan plan = scalar_plan(tokens, seen, multiprocessors);
    const int passes      = plan.passes;
    const int spans       = ((seen + kPassBlocks - 1) / kPassBlocks + passes - 1) / passes;
    const int t0          = static_cast<int>(blockIdx.x) / spans * plan.per_cta;
    if (t0 >= tokens) { return; }
    const int queries   = min(plan.per_cta, tokens - t0);
    const int position0 = *first + t0;
    const int b0        = static_cast<int>(blockIdx.x) % spans * passes * kPassBlocks;
    // The CTA's last query sees the most blocks.
    const int most = min((position0 + queries) / kBlock, capacity);
    if (most <= kTopBlocks || b0 >= most) { return; }

    // Normalised, rotated query heads: row r is query r / 4's head r % 4, a lane holding dims
    // lane + 32 i, so the rotation's pair (lane, lane + 32) is its own.
    for (int r = warp; r < kHeads * queries; r += kScoreWarps) {
        const int q = r / kHeads, head = r % kHeads, position = position0 + q;
        const __nv_bfloat16* row =
            projection + static_cast<std::int64_t>(t0 + q) * kProjection + head * kHeadDim;
        float x[4], part[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __bfloat162float(row[32 * i + lane]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float square = x[i] * x[i];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
            part[i] = square;
        }
        const float total = part[0] + part[1] + part[2] + part[3];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = x[i] * rsqrtf(total / kHeadDim + eps) *
                   ((unit_offset ? 1.0f : 0.0f) + query_norm[32 * i + lane]);
        }
        float sine, cosine;
        if constexpr (Yarn) {
            yarn_sincos(rope, lane, position, &sine, &cosine);
        } else {
            rope_sincos(static_cast<float>(position), rope_frequency(lane), &sine, &cosine);
        }
        const float x1 = x[0], x2 = x[1];
        x[0] = x1 * cosine - x2 * sine;
        x[1] = x2 * cosine + x1 * sine;
#pragma unroll
        for (int i = 0; i < 4; ++i) query[q][head * kHeadDim + 32 * i + lane] = x[i];
    }
    __syncthreads();

    for (int pass = 0; pass < passes; ++pass) {
        const int base = b0 + (pass * kScoreWarps + warp) * kWarpBlocks;
        if (base >= most) { break; }
        float4 k[kWarpBlocks];
#pragma unroll
        for (int j = 0; j < kWarpBlocks; ++j) {
            k[j] = base + j < most ? key_quad<Keys>(pooled, key_row(base + j, pages), lane)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (int q = 0; q < queries; ++q) {
            const int blocks = min((position0 + q + 1) / kBlock, capacity);
            if (blocks <= kTopBlocks || base >= blocks) { continue; }
            float4 head_query[kHeads];
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                head_query[h] = reinterpret_cast<const float4*>(&query[q][h * kHeadDim])[lane];
            }
            float v[kWarpBlocks * kHeads];
#pragma unroll
            for (int j = 0; j < kWarpBlocks; ++j) {
#pragma unroll
                for (int h = 0; h < kHeads; ++h) {
                    const float4& a = head_query[h];
                    v[kHeads * j + h] = a.x * k[j].x + a.y * k[j].y + a.z * k[j].z + a.w * k[j].w;
                }
            }
            // Lane l ends with block l / 4's dot with head l % 4.
            fold_sums<16>(v, lane, 16);
            fold_sums<8>(v, lane, 8);
            fold_sums<4>(v, lane, 4);
            fold_sums<2>(v, lane, 2);
            fold_sums<1>(v, lane, 1);
            const float head0 = fmaxf(v[0], 0.0f);
            const float head1 = __shfl_down_sync(0xffffffffu, head0, 1);
            const float head2 = __shfl_down_sync(0xffffffffu, head0, 2);
            const float head3 = __shfl_down_sync(0xffffffffu, head0, 3);
            const int b       = base + lane / kHeads;
            if (lane % kHeads == 0 && b < blocks) {
                float score = 0.0f;
                score += head0;
                score += head1;
                score += head2;
                score += head3;
                keys_workspace[static_cast<std::int64_t>(t0 + q) * capacity + b] = order_key(score);
            }
        }
    }
}

// The query's selection by one CTA: every block when at most 512 are visible.
__device__ __forceinline__ void select_row(const unsigned* __restrict__ keys, int blocks,
                                           int* __restrict__ out, int* __restrict__ count,
                                           RadixSelectStorage& storage) {
    const int tid = threadIdx.x;
    if (blocks <= kTopBlocks) {
        for (int b = tid; b < blocks; b += kThreads) out[b] = b;
        if (tid == 0) *count = blocks;
        return;
    }
    const auto key_at = [keys](int b, bool& valid) {
        valid = true;
        return keys[b];
    };
    unsigned threshold = 0;
    int keep_equal     = 0;
    radix_select_threshold<kThreads>(key_at, blocks, kTopBlocks, storage, threshold, keep_equal);
    const int taken = radix_select_compact<kThreads>(key_at, blocks, threshold, keep_equal, storage,
                                                     [out](int b, int slot) { out[slot] = b; });
    if (tid == 0) *count = taken;
}

__global__ void __launch_bounds__(kThreads)
    qsa_select_kernel(const int* first, const unsigned* keys_workspace, int capacity,
                      int* __restrict__ selected, int* __restrict__ counts) {
    __shared__ RadixSelectStorage storage;
    pdl::arch_enter_glue();
    first            = pdl::arch_coherent(first);
    keys_workspace   = pdl::arch_coherent(keys_workspace);
    const int t      = blockIdx.x;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    select_row(keys_workspace + static_cast<std::int64_t>(t) * capacity, blocks,
               selected + static_cast<std::int64_t>(t) * kTopBlocks, counts + t, storage);
}

// A split selection's rows. `state` holds two words a query: finished parts (or the query's bound)
// and the kept keys its parts have taken places for; `table` the place and the number of each
// part's kept keys; `entries` `per_row` keys and then their blocks.
struct SplitRows {
    unsigned* state;
    int* table;
    unsigned* entries;
    int parts;   // of the capacity
    int per_row; // kRowEntries, or every part's 512 where those are fewer

    __device__ int* part(int t, int x) const {
        return table + (static_cast<std::int64_t>(t) * parts + x) * 2;
    }

    __device__ unsigned* keys(int t) const {
        return entries + static_cast<std::int64_t>(t) * 2 * per_row;
    }
};

// The block of sample i: one of the i-th stride, at a phase that changes from stride to stride, so
// a text that repeats with the stride is sampled at every phase.
__device__ __forceinline__ int sample_block(int i, int stride) {
    return i * stride + static_cast<int>((static_cast<unsigned>(i) * 2654435761u >> 16) %
                                         static_cast<unsigned>(stride));
}

// A key that 512 of the row's `blocks` keys are expected to reach, and few more: the key at the
// rank of the sample that its share of the 512 best passes by four deviations (a count's, at most a
// Poisson's) and four more. 0, which every key reaches, where the sample holds no such rank.
__device__ __forceinline__ unsigned row_bound(const unsigned* __restrict__ keys, int blocks,
                                              unsigned* cache, RadixSelectStorage& storage) {
    const int stride  = max(max(min((blocks + kSampleKeys - 1) / kSampleKeys, kSampleStride),
                                (blocks + kMostSamples - 1) / kMostSamples),
                            2);
    const int samples = blocks / stride;
    const float share = static_cast<float>(kTopBlocks) / static_cast<float>(stride);
    const int rank    = static_cast<int>(share + 4.0f * sqrtf(share)) + 4;
    if (rank >= samples) { return 0; }
    for (int i = threadIdx.x; i < samples; i += kThreads) cache[i] = keys[sample_block(i, stride)];
    __syncthreads();
    const auto key_at = [cache](int i, bool& valid) {
        valid = true;
        return cache[i];
    };
    unsigned threshold = 0;
    int keep_equal     = 0;
    radix_select_threshold<kThreads>(key_at, samples, rank, storage, threshold, keep_equal);
    __syncthreads();
    return keep_equal > 0 ? threshold : threshold + 1u;
}

// Part x of query t: its keys of at least `bound`, its 512 best where more are, go to the query's
// entries in increasing block order, at the place `table` records. A place past the entries is
// recorded and not written, and the query's last CTA reads the whole row instead.
__device__ __forceinline__ void keep_part(const unsigned* __restrict__ keys, int blocks, int t,
                                          int x, unsigned bound, const SplitRows& rows,
                                          unsigned* cache, RadixSelectStorage& storage) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int lo     = x * kPartBlocks;
    const int length = min(blocks - lo, kPartBlocks);
    for (int i = tid; i < length; i += kThreads) cache[i] = keys[lo + i];
    if (tid == 0) { storage.remaining = 0; }
    __syncthreads();
    int reached = 0;
    for (int base = warp * 32; base < length; base += kThreads) {
        reached +=
            __popc(__ballot_sync(0xffffffffu, base + lane < length && cache[base + lane] >= bound));
    }
    if (lane == 0 && reached > 0) { atomicAdd(&storage.remaining, reached); }
    __syncthreads();
    int kept = storage.remaining;
    __syncthreads();
    const auto key_at = [cache](int i, bool& valid) {
        valid = true;
        return cache[i];
    };
    unsigned threshold = bound == 0 ? 0u : bound - 1u;
    int keep_equal     = bound == 0 ? length : 0;
    if (kept > kTopBlocks) {
        kept = kTopBlocks;
        radix_select_threshold<kThreads>(key_at, length, kTopBlocks, storage, threshold,
                                         keep_equal);
        __syncthreads();
    }
    if (tid == 0) {
        const int at =
            kept > 0
                ? static_cast<int>(atomicAdd(&rows.state[2 * t + 1], static_cast<unsigned>(kept)))
                : 0;
        int* place        = rows.part(t, x);
        place[0]          = at;
        place[1]          = kept;
        storage.remaining = at;
    }
    __syncthreads();
    const int at = storage.remaining;
    if (kept == 0 || at + kept > rows.per_row) { return; }
    unsigned* const row_keys = rows.keys(t) + at;
    unsigned* const row_ids  = row_keys + rows.per_row;
    (void)radix_select_compact<kThreads>(key_at, length, threshold, keep_equal, storage,
                                         [row_keys, row_ids, lo, cache](int i, int slot) {
                                             row_keys[slot] = cache[i];
                                             row_ids[slot]  = static_cast<unsigned>(lo + i);
                                         });
}

// Query t's 512 best of its parts' entries, taken in block order, so that ties keep the lower block
// as one CTA over the whole row keeps them. The entries hold every key of at least the bound (or a
// part's 512 best, which hold all of the part's share): 512 of them or more hold the row's 512
// best. Fewer, or more than fit, select over the whole row.
__device__ __forceinline__ void select_entries(const unsigned* __restrict__ keys, int blocks, int t,
                                               const SplitRows& rows, unsigned* cache, int* places,
                                               RadixSelectStorage& storage, int* __restrict__ out,
                                               int* __restrict__ count) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int kWarps = kThreads / 32;
    const int parts      = (blocks + kPartBlocks - 1) / kPartBlocks;
    const int* table     = rows.part(t, 0);
    for (int i = tid; i < 2 * parts; i += kThreads) places[i] = __ldcg(table + i);
    __syncthreads();
    int total = 0;
    for (int x = 0; x < parts; ++x) total += places[2 * x + 1];
    if (total < kTopBlocks || total > rows.per_row) {
        __syncthreads();
        select_row(keys, blocks, out, count, storage);
        return;
    }
    const unsigned* row = rows.keys(t);
    int start           = 0;
    for (int x = 0; x < parts; ++x) {
        const int kept = places[2 * x + 1];
        if (x % kWarps == warp) {
            const unsigned* from = row + places[2 * x];
            for (int i = lane; i < kept; i += 32) {
                cache[start + i]               = __ldcg(from + i);
                cache[kRowEntries + start + i] = __ldcg(from + rows.per_row + i);
            }
        }
        start += kept;
    }
    __syncthreads();
    const auto key_at = [cache](int i, bool& valid) {
        valid = true;
        return cache[i];
    };
    unsigned threshold = 0;
    int keep_equal     = total;
    if (total > kTopBlocks) {
        radix_select_threshold<kThreads>(key_at, total, kTopBlocks, storage, threshold, keep_equal);
    }
    const int taken = radix_select_compact<kThreads>(
        key_at, total, threshold, keep_equal, storage,
        [out, cache](int i, int slot) { out[slot] = static_cast<int>(cache[kRowEntries + i]); });
    if (tid == 0) *count = taken;
}

// CTA (x, y): part x of query y, whose last part to finish (`state`, zeroed by qsa_score_kernel)
// selects among the parts' entries. Every CTA takes the row's bound from the same sample, which
// costs a few queries less than the launches of the three kernels below. A row of at most
// kWholeBlocks blocks is selected whole by the query's first CTA.
__global__ void __launch_bounds__(kThreads)
    qsa_split_select_kernel(const int* first, const unsigned* keys_workspace, int capacity,
                            const SplitRows rows, int* __restrict__ selected,
                            int* __restrict__ counts) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned cache[2 * kRowEntries];
    __shared__ int places[2 * kMaxParts];
    __shared__ bool last;
    pdl::arch_enter_glue();
    first          = pdl::arch_coherent(first);
    keys_workspace = pdl::arch_coherent(keys_workspace);
    const int part = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    const unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    int* out             = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    if (blocks <= kWholeBlocks) {
        if (part == 0) select_row(keys, blocks, out, counts + t, storage);
        return;
    }
    const int parts = (blocks + kPartBlocks - 1) / kPartBlocks;
    if (part >= parts) return;
    const unsigned bound = row_bound(keys, blocks, cache, storage);
    keep_part(keys, blocks, t, part, bound, rows, cache, storage);
    // Every thread's entries before thread 0's release; its acquire before every thread's reads.
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> finished(rows.state[2 * t]);
        last = finished.fetch_add(1u, cuda::memory_order_acq_rel) + 1u == unsigned(parts);
    }
    __syncthreads();
    if (!last) return;
    select_entries(keys, blocks, t, rows, cache, places, storage, out, counts + t);
}

// The same selection for more queries, whose parts outnumber the SMs: each query's bound once, then
// the parts, then a CTA per query among its entries. A short row waits for the last kernel.
__global__ void __launch_bounds__(kThreads)
    qsa_row_bound_kernel(const int* first, const unsigned* keys_workspace, int capacity,
                         unsigned* __restrict__ state) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned cache[kMostSamples];
    pdl::arch_enter_glue();
    first            = pdl::arch_coherent(first);
    keys_workspace   = pdl::arch_coherent(keys_workspace);
    const int t      = blockIdx.x;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    if (blocks <= kWholeBlocks) return;
    const unsigned bound =
        row_bound(keys_workspace + static_cast<std::int64_t>(t) * capacity, blocks, cache, storage);
    if (threadIdx.x == 0) {
        state[2 * t]     = bound;
        state[2 * t + 1] = 0;
    }
}

__global__ void __launch_bounds__(kThreads)
    qsa_part_kernel(const int* first, const unsigned* keys_workspace, int capacity,
                    const SplitRows rows) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned cache[kPartBlocks];
    pdl::arch_enter_glue();
    first          = pdl::arch_coherent(first);
    keys_workspace = pdl::arch_coherent(keys_workspace);
    const int part = blockIdx.x, t = blockIdx.y;
    const int blocks = min((*first + t + 1) / kBlock, capacity);
    if (blocks <= kWholeBlocks || part * kPartBlocks >= blocks) return;
    keep_part(keys_workspace + static_cast<std::int64_t>(t) * capacity, blocks, t, part,
              __ldcg(rows.state + 2 * t), rows, cache, storage);
}

__global__ void __launch_bounds__(kThreads)
    qsa_entries_kernel(const int* first, const unsigned* keys_workspace, int capacity,
                       const SplitRows rows, int* __restrict__ selected, int* __restrict__ counts) {
    __shared__ RadixSelectStorage storage;
    __shared__ unsigned cache[2 * kRowEntries];
    __shared__ int places[2 * kMaxParts];
    pdl::arch_enter_glue();
    first                = pdl::arch_coherent(first);
    keys_workspace       = pdl::arch_coherent(keys_workspace);
    const int t          = blockIdx.x;
    const int blocks     = min((*first + t + 1) / kBlock, capacity);
    const unsigned* keys = keys_workspace + static_cast<std::int64_t>(t) * capacity;
    int* out             = selected + static_cast<std::int64_t>(t) * kTopBlocks;
    if (blocks <= kWholeBlocks) {
        select_row(keys, blocks, out, counts + t, storage);
        return;
    }
    select_entries(keys, blocks, t, rows, cache, places, storage, out, counts + t);
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("qsa_indexer: ") + message); }
}

void require_projection(const Tensor& projection) {
    require(projection.dtype == DType::BF16 && projection.is_contiguous() &&
                projection.data != nullptr && projection.ne[0] == kProjection &&
                projection.ne[1] > 0 && projection.ne[2] == 1 && projection.ne[3] == 1,
            "projection must be contiguous BF16 [640, tokens]");
}

const int* require_position(const Tensor& first_position) {
    require(first_position.dtype == DType::I32 && first_position.data != nullptr &&
                first_position.numel() >= 1,
            "first_position must be a device I32 word");
    return static_cast<const int*>(first_position.data);
}

void require_norm(const Tensor* norm, const char* message) {
    require(norm != nullptr && norm->data != nullptr &&
                (norm->dtype == DType::BF16 || norm->dtype == DType::FP32) &&
                norm->is_contiguous() && norm->ne[0] == kHeadDim && norm->ne[1] == 1,
            message);
}

void require_pooled(const Tensor& pooled) {
    require((((pooled.dtype == DType::FP32 || pooled.dtype == DType::BF16 ||
               pooled.dtype == DType::FP8_E4M3FN) &&
              pooled.ne[0] == kHeadDim) ||
             (pooled.dtype == DType::I8 && pooled.ne[0] == kInt8Row)) &&
                pooled.is_contiguous() && pooled.data != nullptr && pooled.ne[1] > 0 &&
                pooled.ne[2] == 1,
            "pooled must be contiguous FP32, BF16 or FP8_E4M3FN [128, capacity] or I8 [132, capacity]");
}

int key_format(const Tensor& pooled) {
    switch (pooled.dtype) {
    case DType::BF16: return kKeysBf16;
    case DType::I8: return kKeysInt8;
    case DType::FP8_E4M3FN: return kKeysFp8;
    default: return kKeysFp32;
    }
}

// Scoring routes. The scalar kernel prepares its queries in every CTA and reads the keys once per
// CTA's queries; the tiles read them once per 16 or 32 tokens after one query kernel.
enum class ScoreRoute : std::uint8_t { Scalar, Narrow, Wide, Tensor };

// Whether the current device is an A100-class part (compute capability 8.0) running this binary's
// sm_80 code, whose TF32 tensor cores outrun its FP32 FMA (qsa_tensor_score_kernel).
bool tensor_scoring_here() {
    if (current_device_tier() != DeviceTier::Ampere) { return false; }
    return detail::current_device_compute_capability(0) == 80;
}

// The route of `tokens` queries over `capacity` blocks. The grid is sized by the capacity (a graph
// replays it at any position), so the choice is too. Wide tiles halve the key reads of narrow ones
// and win once their CTAs fill the SMs; narrow tiles keep more CTAs at work below that. The A100's
// tensor tile wins at half a wave of its CTAs. Measured on the cards of the score kernels' comments
// at 1-2048 tokens and 700-114688 blocks, full and 525-block contexts.
ScoreRoute score_route(std::int32_t tokens, std::int32_t capacity, bool fp32) {
    const std::int64_t multiprocessors = detail::current_device_multiprocessors(82);
    const auto tiles = [&](int tile_tokens, int tile_blocks) {
        return static_cast<std::int64_t>((tokens + tile_tokens - 1) / tile_tokens) *
               ((capacity + tile_blocks - 1) / tile_blocks);
    };
    // The tensor tile reads FP32 keys only; the other formats take the SIMT routes.
    if (fp32 && tensor_scoring_here()) {
        if (tokens < kTensorMinTokens) { return ScoreRoute::Scalar; }
        return 2 * tiles(kTensorTokens, kTensorBlocks) >= multiprocessors ? ScoreRoute::Tensor
                                                                          : ScoreRoute::Narrow;
    }
    if (tokens < kTileMinTokens) { return ScoreRoute::Scalar; }
    return tiles(kWideTokens, kTileBlocks) >= multiprocessors ? ScoreRoute::Wide
                                                              : ScoreRoute::Narrow;
}

// Whether rows of up to `capacity` blocks select split. The grids are sized by the capacity; a
// query that sees fewer blocks is selected whole.
bool split_selection(std::int32_t capacity) { return capacity > kWholeBlocks; }

int select_parts(std::int32_t capacity) { return (capacity + kPartBlocks - 1) / kPartBlocks; }

// Whether a split selection takes one launch (qsa_split_select_kernel) rather than three: while the
// parts of every query fill the SMs at most kOneLaunchWaves times. A part past a query's blocks
// returns at once, so a decode round's few queries take one launch at any capacity.
bool one_select_launch(std::int32_t tokens, std::int32_t capacity) {
    return static_cast<std::int64_t>(tokens) * select_parts(capacity) <=
           std::int64_t(kOneLaunchWaves) * detail::current_device_multiprocessors(82);
}

// The workspace of one pass over `tokens` queries: their keys, a tiled route's prepared queries and
// a split selection's rows.
struct SelectWorkspace {
    Tensor keys, queries, state, table, entries;
};

template <class Allocator>
SelectWorkspace select_workspace(Allocator& workspace, std::int32_t tokens, std::int32_t capacity,
                                 bool tiled) {
    SelectWorkspace w;
    w.keys = workspace.alloc(DType::I32, {capacity, tokens});
    if (tiled && capacity > kTopBlocks) {
        w.queries = workspace.alloc(DType::FP32, {kHeads * kHeadDim, tokens});
    }
    if (split_selection(capacity)) {
        const int parts = select_parts(capacity);
        w.state         = workspace.alloc(DType::I32, {2, tokens});
        w.table         = workspace.alloc(DType::I32, {2 * parts, tokens});
        w.entries =
            workspace.alloc(DType::I32, {2 * std::min(kRowEntries, parts * kTopBlocks), tokens});
    }
    return w;
}

std::size_t select_layout_bytes(std::int32_t tokens, std::int32_t capacity, bool spans) {
    WorkspaceLayoutBuilder layout;
    // A span's first position.
    if (spans) { (void)layout.alloc(DType::I32, {1}); }
    // kTensorMinTokens > kTileMinTokens: a device's tiled routes start here or above.
    (void)select_workspace(layout, tokens, capacity, tokens >= kTileMinTokens);
    return layout.peak_bytes(1);
}

// How many of a call's `tokens` queries one pass scores: every one within `bytes` of workspace (or
// when 0), else the most multiple of kSelectSpan within it, and at least kSelectSpan.
std::int32_t select_span(std::int32_t tokens, std::int32_t capacity, std::size_t bytes) {
    if (bytes == 0 || select_layout_bytes(tokens, capacity, false) <= bytes) { return tokens; }
    std::int32_t span = kSelectSpan;
    while (span + kSelectSpan < tokens &&
           select_layout_bytes(span + kSelectSpan, capacity, true) <= bytes) {
        span += kSelectSpan;
    }
    return std::min(tokens, span);
}

// The position of a span's first query, for the kernels that read a call's first position.
__global__ void qsa_span_position_kernel(const int* first, int offset, int* position) {
    *position = *first + offset;
}

QsaRope make_rope(const RopeYarn& yarn) {
    require(!(yarn.interpolation_factor > 1.0F), "linear position interpolation is not supported");
    QsaRope rope{};
    if (yarn.factor > 1.0F) {
        const RopeYarnFrequencies f =
            rope_yarn_frequencies(2 * kRotaryPairs, kRotaryPairs, 1.0e7F, yarn);
        for (int i = 0; i < kRotaryPairs; ++i) rope.inverse_frequency[i] = f.inverse_frequency[i];
        rope.attention_factor = f.attention_factor;
        rope.scaled           = 1;
    }
    return rope;
}

void require_tail(const Tensor& tail) {
    require(tail.dtype == DType::FP32 && tail.is_contiguous() && tail.data != nullptr &&
                tail.ne[0] == kHeadDim && tail.ne[1] == kBlock - 1,
            "tail must be contiguous FP32 [128, 3]");
}

// A call of `tokens` positions completes at most tokens / 4 + 1 blocks, wherever it starts.
void launch_pool(const Tensor& projection, const int* first, const Tensor& key_norm, float eps,
                 bool unit_offset, const RopeYarn& yarn, const Tensor& tail, float* next,
                 Tensor& pooled, cudaStream_t stream, const int* pages) {
    const QsaRope rope        = make_rope(yarn);
    const std::int32_t tokens = projection.ne[1];
    // Chosen by conditionals, as launch_select_span chooses the scoring kernels.
    const int format  = key_format(pooled);
    const bool scaled = rope.scaled != 0;
    auto* const pool_kernel =
        format == kKeysBf16
            ? (scaled ? qsa_pool_kernel<true, kKeysBf16> : qsa_pool_kernel<false, kKeysBf16>)
        : format == kKeysInt8
            ? (scaled ? qsa_pool_kernel<true, kKeysInt8> : qsa_pool_kernel<false, kKeysInt8>)
        : format == kKeysFp8
            ? (scaled ? qsa_pool_kernel<true, kKeysFp8> : qsa_pool_kernel<false, kKeysFp8>)
            : (scaled ? qsa_pool_kernel<true, kKeysFp32> : qsa_pool_kernel<false, kKeysFp32>);
    pdl::launch_arch(static_cast<unsigned>(tokens / kBlock + 1), kHeadDim, 0, stream, pool_kernel,
                     static_cast<const __nv_bfloat16*>(projection.data), first, tokens,
                     direct_weight(key_norm), eps, unit_offset,
                     static_cast<const float*>(tail.data), next, pooled.ne[1], pooled.data, pages,
                     rope);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void qsa_indexer_append(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        Tensor& pooled, Tensor& tail, cudaStream_t stream, const int* pages) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.key_norm, "key_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    require_tail(tail);
    const std::int32_t tokens = projection.ne[1];
    // A call of one CTA moves the tail too.
    const bool fused = tokens < kBlock;
    launch_pool(projection, first, *weights.key_norm, eps, weights.unit_offset, yarn, tail,
                fused ? static_cast<float*>(tail.data) : nullptr, pooled, stream, pages);
    if (fused) { return; }
    pdl::launch_arch(1, kHeadDim, 0, stream, qsa_tail_kernel,
                     static_cast<const __nv_bfloat16*>(projection.data), first, tokens,
                     static_cast<float*>(tail.data));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_indexer_pool(const Tensor& projection, const Tensor& first_position,
                      const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                      const Tensor& tail, Tensor& pooled, cudaStream_t stream, const int* pages) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.key_norm, "key_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    require_tail(tail);
    launch_pool(projection, first, *weights.key_norm, eps, weights.unit_offset, yarn, tail, nullptr,
                pooled, stream, pages);
}

void qsa_indexer_advance(std::span<const QsaTailAdvance> indexers, const Tensor& first_position,
                         std::int32_t tokens, const Tensor* kept, cudaStream_t stream) {
    const int* first = require_position(first_position);
    require(tokens > 0, "tokens must be positive");
    const int* count = kept != nullptr ? require_position(*kept) : nullptr;
    for (std::size_t at = 0; at < indexers.size(); at += kAdvanceRows) {
        const std::size_t n = std::min<std::size_t>(kAdvanceRows, indexers.size() - at);
        QsaAdvanceRows rows{};
        for (std::size_t i = 0; i < n; ++i) {
            const QsaTailAdvance& row = indexers[at + i];
            require(row.projection != nullptr && row.from != nullptr && row.to != nullptr,
                    "an indexer to advance needs its projection and tails");
            rows.projection[i] = static_cast<const __nv_bfloat16*>(row.projection);
            rows.from[i]       = static_cast<const float*>(row.from);
            rows.to[i]         = static_cast<float*>(row.to);
            rows.shift[i]      = row.shift;
        }
        pdl::launch_arch(static_cast<unsigned>(n), kHeadDim, 0, stream, qsa_advance_kernel, rows,
                         first, count, tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

std::size_t qsa_indexer_select_workspace_bytes(std::int32_t tokens, std::int32_t capacity,
                                               std::size_t span_bytes) {
    require(tokens > 0 && capacity > 0, "tokens and capacity must be positive");
    const std::int32_t span = select_span(tokens, capacity, span_bytes);
    return select_layout_bytes(span, capacity, span < tokens);
}

namespace {

void launch_select_span(const Tensor& projection, const int* first,
                        const QsaIndexerWeights& weights, float eps, const QsaRope& rope,
                        const Tensor& pooled, std::int32_t capacity, WorkspaceArena& workspace,
                        Tensor& selected, Tensor& counts, cudaStream_t stream, ScoreRoute route,
                        const int* pages) {
    const std::int32_t tokens = projection.ne[1];
    auto scope = workspace.scope();
    const SelectWorkspace w =
        select_workspace(workspace, tokens, capacity, route != ScoreRoute::Scalar);
    const auto* const keys = static_cast<const unsigned*>(w.keys.data);
    const bool split       = split_selection(capacity);
    // The kernels are chosen by conditionals: MSVC's host pass cannot deduce one pointer type
    // from these template-ids.
    const int format  = key_format(pooled);
    const bool scaled = rope.scaled != 0;
    // The scalar scoring zeroes the state of a selection in one launch.
    const bool one_launch =
        split && route == ScoreRoute::Scalar && one_select_launch(tokens, capacity);
    if (capacity > kTopBlocks) {
        if (route == ScoreRoute::Scalar) {
            // Enough CTAs for the plan at any position: the full capacity's, or twice the SMs,
            // which a plan short of its largest queries times passes stays under.
            const int multiprocessors =
                static_cast<int>(detail::current_device_multiprocessors(82));
            const int ctas = std::max(
                2 * multiprocessors,
                scalar_ctas(tokens, capacity, scalar_plan(tokens, capacity, multiprocessors)));
            auto* const score_kernel =
                format == kKeysBf16   ? (scaled ? qsa_score_kernel<true, kKeysBf16>
                                              : qsa_score_kernel<false, kKeysBf16>)
                : format == kKeysInt8 ? (scaled ? qsa_score_kernel<true, kKeysInt8>
                                              : qsa_score_kernel<false, kKeysInt8>)
                : format == kKeysFp8
                    ? (scaled ? qsa_score_kernel<true, kKeysFp8> : qsa_score_kernel<false, kKeysFp8>)
                    : (scaled ? qsa_score_kernel<true, kKeysFp32>
                            : qsa_score_kernel<false, kKeysFp32>);
            pdl::launch_arch(static_cast<unsigned>(ctas), kScoreThreads, 0, stream, score_kernel,
                             static_cast<const __nv_bfloat16*>(projection.data), first,
                             direct_weight(*weights.query_norm), eps, weights.unit_offset,
                             static_cast<const void*>(pooled.data), pages,
                             static_cast<unsigned*>(w.keys.data), capacity, tokens, multiprocessors,
                             rope,
                             one_launch ? static_cast<unsigned*>(w.state.data)
                                        : static_cast<unsigned*>(nullptr));
        } else {
            auto* const query_kernel =
                rope.scaled ? qsa_query_kernel<true> : qsa_query_kernel<false>;
            query_kernel<<<tokens, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(projection.data), first,
                direct_weight(*weights.query_norm), eps, weights.unit_offset,
                static_cast<float*>(w.queries.data), rope);
            CUDA_CHECK(cudaGetLastError());
            const int tile_tokens = route == ScoreRoute::Narrow ? kNarrowTokens : kWideTokens;
            const int tile_blocks = route == ScoreRoute::Tensor ? kTensorBlocks : kTileBlocks;
            const dim3 grid(static_cast<unsigned>((tokens + tile_tokens - 1) / tile_tokens),
                            static_cast<unsigned>((capacity + tile_blocks - 1) / tile_blocks));
            if (route == ScoreRoute::Tensor) {
                qsa_tensor_score_kernel<<<grid, kTileThreads, 0, stream>>>(
                    static_cast<const float*>(w.queries.data), first,
                    static_cast<const float*>(pooled.data), pages,
                    static_cast<unsigned*>(w.keys.data), tokens, capacity);
            } else {
                const bool wide = route == ScoreRoute::Wide;
                auto* const score_kernel =
                    format == kKeysBf16   ? (wide ? qsa_tile_score_kernel<kWideTokens, kKeysBf16>
                                                  : qsa_tile_score_kernel<kNarrowTokens, kKeysBf16>)
                    : format == kKeysInt8 ? (wide ? qsa_tile_score_kernel<kWideTokens, kKeysInt8>
                                                  : qsa_tile_score_kernel<kNarrowTokens, kKeysInt8>)
                    : format == kKeysFp8 ? (wide ? qsa_tile_score_kernel<kWideTokens, kKeysFp8>
                                                 : qsa_tile_score_kernel<kNarrowTokens, kKeysFp8>)
                                         : (wide ? qsa_tile_score_kernel<kWideTokens, kKeysFp32>
                                                 : qsa_tile_score_kernel<kNarrowTokens, kKeysFp32>);
                score_kernel<<<grid, kTileThreads, 0, stream>>>(
                    static_cast<const float*>(w.queries.data), first, pooled.data, pages,
                    static_cast<unsigned*>(w.keys.data), tokens, capacity);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }
    auto* const ids   = static_cast<int*>(selected.data);
    auto* const sizes = static_cast<int*>(counts.data);
    if (!split) {
        pdl::launch_arch(static_cast<unsigned>(tokens), kThreads, 0, stream, qsa_select_kernel,
                         first, keys, capacity, ids, sizes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int parts = select_parts(capacity);
    const SplitRows rows{static_cast<unsigned*>(w.state.data), static_cast<int*>(w.table.data),
                         static_cast<unsigned*>(w.entries.data), parts,
                         std::min(kRowEntries, parts * kTopBlocks)};
    const dim3 grid(static_cast<unsigned>(parts), static_cast<unsigned>(tokens));
    if (one_launch) {
        pdl::launch_arch(grid, kThreads, 0, stream, qsa_split_select_kernel, first, keys, capacity,
                         rows, ids, sizes);
    } else {
        pdl::launch_arch(static_cast<unsigned>(tokens), kThreads, 0, stream, qsa_row_bound_kernel,
                         first, keys, capacity, rows.state);
        CUDA_CHECK(cudaGetLastError());
        pdl::launch_arch(grid, kThreads, 0, stream, qsa_part_kernel, first, keys, capacity, rows);
        CUDA_CHECK(cudaGetLastError());
        pdl::launch_arch(static_cast<unsigned>(tokens), kThreads, 0, stream, qsa_entries_kernel,
                         first, keys, capacity, rows, ids, sizes);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void qsa_indexer_select(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                        Tensor& counts, cudaStream_t stream, std::size_t span_bytes,
                        const int* pages, std::int32_t blocks) {
    require_projection(projection);
    const int* first = require_position(first_position);
    require_norm(weights.query_norm, "query_norm must be BF16 or FP32 [128]");
    require(eps > 0.0f, "eps must be positive");
    require_pooled(pooled);
    const QsaRope rope = make_rope(yarn);
    const std::int32_t tokens = projection.ne[1];
    require(selected.dtype == DType::I32 && selected.is_contiguous() && selected.data != nullptr &&
                selected.ne[0] == kTopBlocks && selected.ne[1] == tokens,
            "selected must be contiguous I32 [512, tokens]");
    require(counts.dtype == DType::I32 && counts.is_contiguous() && counts.data != nullptr &&
                counts.ne[0] == tokens,
            "counts must be contiguous I32 [tokens]");
    // The tiles' blocks run along the grid's y dimension, at most 65,535 tiles of 64.
    require(pooled.ne[1] <= 65535 * kTileBlocks,
            "pooled capacity must be at most 4,194,240 blocks");
    require(blocks >= 0 && blocks <= pooled.ne[1], "blocks must be within pooled's capacity");
    // Neither the blocks in use nor a span's remainder may change how scores round.
    const ScoreRoute route = pooled.ne[1] > kTopBlocks
                                 ? score_route(tokens, pooled.ne[1], pooled.dtype == DType::FP32)
                                 : ScoreRoute::Scalar;
    const std::int32_t capacity = blocks > 0 ? blocks : pooled.ne[1];
    const std::int32_t span     = select_span(tokens, capacity, span_bytes);
    if (span == tokens) {
        launch_select_span(projection, first, weights, eps, rope, pooled, capacity, workspace,
                           selected, counts, stream, route, pages);
        return;
    }
    auto scope = workspace.scope();
    auto* position = static_cast<int*>(workspace.alloc(DType::I32, {1}).data);
    for (std::int32_t begin = 0; begin < tokens;) {
        const std::int32_t count = std::min(span, tokens - begin);
        if (begin != 0) {
            qsa_span_position_kernel<<<1, 1, 0, stream>>>(first, begin, position);
            CUDA_CHECK(cudaGetLastError());
        }
        const Tensor span_projection(static_cast<__nv_bfloat16*>(projection.data) +
                                         std::size_t(begin) * kProjection,
                                     DType::BF16, {kProjection, count});
        Tensor span_selected(static_cast<int*>(selected.data) + std::size_t(begin) * kTopBlocks,
                             DType::I32, {kTopBlocks, count});
        Tensor span_counts(static_cast<int*>(counts.data) + begin, DType::I32, {count});
        launch_select_span(span_projection, begin == 0 ? first : position, weights, eps, rope,
                           pooled, capacity, workspace, span_selected, span_counts, stream, route,
                           pages);
        begin += count;
    }
}

} // namespace ninfer::ops
