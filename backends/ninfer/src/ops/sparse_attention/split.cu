// ninfer::ops - the sparse attention of up to eight queries over a BF16 cache on tensor cores, and
// its form that starts from the raw projections (contracts in include/ninfer/ops/sparse_attention.h
// and split.h).
//
// A CTA of eight warps holds its 64 keys and values in shared memory at once. Warp w scores keys
// 8 w .. 8 w + 7 against every query head of its KV head (the first rows of a 16-row tile; the
// others are never read), the block shares the rows' maxima, and warp w adds P V over the 64 keys
// for dimensions 32 w .. 32 w + 31. The query and the keys are BF16, so a score sums exact products
// in FP32; a probability enters P V in three BF16 parts (24 bits, all of it).
//
// In a captured chain the kernel becomes resident behind the launch before it and loads once that
// launch has ended. Old rows loaded ahead of its end gained nothing on an RTX 5090.
#include "ops/sparse_attention/split.h"

#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "core/pdl_arch.cuh"
#include "ops/common/device_tier.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kernel/rope.cuh"
#include "ops/rmsnorm_rope/d256.cuh"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using namespace detail;

constexpr int kHeadDim = kSparseHeadDim;
constexpr int kKeys    = kSparseSplitPositions;
constexpr int kSplits  = kSparseSplits;
constexpr int kPartial = kSparsePartialFloats;
constexpr int kWarps   = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRows    = 16;
constexpr int kStride  = kHeadDim + 8; // 528-byte rows put ldmatrix's rows on distinct banks
constexpr int kPStride = kKeys + 8;
constexpr int kPParts  = 3;

template <bool Overlay>
struct SplitLayout;

template <>
struct SplitLayout<false> {
    __nv_bfloat16 keys[kKeys][kStride];
    __nv_bfloat16 values[kKeys][kStride];
    __nv_bfloat16 queries[kRows][kStride];
    __nv_bfloat16 probs[kPParts][kRows][kPStride];
    float maxima[kWarps][kRows];
    float sums[kWarps][kRows];
};

template <>
struct SplitLayout<true> {
    // keys and queries are dead after QK finishes; overlaying values on keys and probs on queries
    // cuts dynamic SMEM from 82.0 KiB to 42.25 KiB, admitting 2 CTAs/SM on 100 KiB SMs.
    union {
        __nv_bfloat16 keys[kKeys][kStride];
        __nv_bfloat16 values[kKeys][kStride];
    };
    union {
        __nv_bfloat16 queries[kRows][kStride];
        __nv_bfloat16 probs[kPParts][kRows][kPStride];
    };
    float maxima[kWarps][kRows];
    float sums[kWarps][kRows];
};

__device__ __forceinline__ int listed_positions(int position, int count) {
    return 4 * count + (position + 1 - (position + 1) / 4 * 4);
}

__device__ __forceinline__ unsigned bf16_pair(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&v);
}

// The loops stay rolled: unrolled into 15 KB of code the kernel ran slower on an RTX 5090.
template <int Group, int Shift, bool Overlay>
__global__ void __launch_bounds__(kThreads, Overlay ? 2 : 1)
    split_attention_kernel(const __nv_bfloat16* q, const std::int32_t* first,
                           const std::int32_t* selected, const std::int32_t* counts,
                           const __nv_bfloat16* k_pages, const __nv_bfloat16* v_pages,
                           const std::int32_t* block_table, float scale, float* partial,
                           int kv_heads) {
    static_assert(Group <= kRows);
    extern __shared__ __align__(16) unsigned char split_shared[];
    auto& m = *reinterpret_cast<SplitLayout<Overlay>*>(split_shared);
    pdl::arch_enter();
    first              = pdl::arch_coherent(first);
    selected           = pdl::arch_coherent(selected);
    counts             = pdl::arch_coherent(counts);
    const int t        = blockIdx.x;
    const int kv_head  = blockIdx.y;
    const int begin    = static_cast<int>(blockIdx.z) * kKeys;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int count    = counts[t];
    const int position = *first + t;
    const int total    = listed_positions(position, count);
    if (begin >= total) { return; }
    const __nv_bfloat16* rows =
        q + (static_cast<std::int64_t>(t) * kv_heads + kv_head) * Group * kHeadDim;
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < Group * (kHeadDim / 8); i += kThreads) {
        const int row = i / (kHeadDim / 8), piece = i % (kHeadDim / 8);
        cp_async<16, Cache::cg>(&m.queries[row][8 * piece], rows + row * kHeadDim + 8 * piece);
    }
    // The list runs in fours: a selected block's positions, or the query's own block. Warp w brings
    // the list's positions begin + 8 w .. + 7, lane l the 16-byte piece l of each row.
    const int index   = begin + 8 * warp;
    const int own     = (position + 1) / 4 * 4;
    const int* blocks = selected + static_cast<std::int64_t>(t) * kSparseTopBlocks + (index >> 2);
    const int start0  = index < 4 * count ? blocks[0] * 4 : own;
    const int start1  = index + 4 < 4 * count ? blocks[1] * 4 : own;
    const int page0   = index < total ? block_table[start0 >> Shift] : 0;
    const int page1   = index + 4 < total ? block_table[start1 >> Shift] : 0;
    uint4 v_reg[8];
    if constexpr (Overlay) {
        // Commit keys cp.async first so K arrives for QK without delay, then stage values into 32
        // free registers (v_reg[8]) in parallel with K's flight + QK (keeps 42.25 KiB SMEM for 2
        // CTAs/SM while avoiding a deferred V DRAM round-trip on smaller block counts).
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool live = index + j < total;
            const int p     = (j < 4 ? start0 : start1) + (j & 3);
            const std::int64_t page_head =
                static_cast<std::int64_t>(j < 4 ? page0 : page1) * kv_heads + kv_head;
            const std::int64_t offset = live ? ((page_head << Shift) + (p & ((1 << Shift) - 1))) *
                                                    kHeadDim + 8 * lane
                                             : 0;
            const int row = 8 * warp + j;
            cp_async_zfill<16, Cache::cg>(&m.keys[row][8 * lane], k_pages + offset, live ? 16 : 0);
        }
        cp_commit();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool live = index + j < total;
            const int p     = (j < 4 ? start0 : start1) + (j & 3);
            const std::int64_t page_head =
                static_cast<std::int64_t>(j < 4 ? page0 : page1) * kv_heads + kv_head;
            const std::int64_t offset = live ? ((page_head << Shift) + (p & ((1 << Shift) - 1))) *
                                                    kHeadDim + 8 * lane
                                             : 0;
            if (live) {
                asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v_reg[j].x), "=r"(v_reg[j].y), "=r"(v_reg[j].z),
                               "=r"(v_reg[j].w)
                             : "l"(v_pages + offset));
            } else {
                v_reg[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const bool live = index + j < total;
            const int p     = (j < 4 ? start0 : start1) + (j & 3);
            const std::int64_t page_head =
                static_cast<std::int64_t>(j < 4 ? page0 : page1) * kv_heads + kv_head;
            const std::int64_t offset = live ? ((page_head << Shift) + (p & ((1 << Shift) - 1))) *
                                                    kHeadDim + 8 * lane
                                             : 0;
            const int row = 8 * warp + j;
            cp_async_zfill<16, Cache::cg>(&m.keys[row][8 * lane], k_pages + offset, live ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(&m.values[row][8 * lane], v_pages + offset,
                                          live ? 16 : 0);
        }
        cp_commit();
    }
    cp_wait<0>();
    __syncthreads();

    const int g            = lane >> 2;
    const int tq           = lane & 3;
    unsigned query_address = smem_addr(&m.queries[lane & 15][(lane >> 4) * 8]);
    unsigned key_address   = smem_addr(&m.keys[8 * warp + (lane & 7)][((lane >> 3) & 1) * 8]);
    // Two sums of eight steps each, so that the steps of one hide the other's latency.
    float score[4] = {}, odd[4] = {};
#pragma unroll 1
    for (int k = 0; k < kHeadDim / 32; ++k) {
        unsigned a[4], b[2], c[4], d[2];
        ldmatrix_x2(b[0], b[1], key_address);
        ldmatrix_x4(a[0], a[1], a[2], a[3], query_address);
        ldmatrix_x2(d[0], d[1], key_address + 2 * 16);
        ldmatrix_x4(c[0], c[1], c[2], c[3], query_address + 2 * 16);
        mma_bf16(score[0], score[1], score[2], score[3], a[0], a[1], a[2], a[3], b[0], b[1]);
        mma_bf16(odd[0], odd[1], odd[2], odd[3], c[0], c[1], c[2], c[3], d[0], d[1]);
        query_address += 2 * 32;
        key_address += 2 * 32;
    }
    const int key0   = index + 2 * tq;
    float row_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        score[i]        = key0 + (i & 1) < total ? (score[i] + odd[i]) * scale : -INFINITY;
        row_max[i >> 1] = fmaxf(row_max[i >> 1], score[i]);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 1));
        row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 2));
    }
    if (tq == 0) {
        m.maxima[warp][g]     = row_max[0];
        m.maxima[warp][g + 8] = row_max[1];
    }
    __syncthreads();
    if constexpr (Overlay) {
        // All warps have finished reading keys and queries; commit register-staged values into the
        // overlaid values buffer (8x STS.128, zero DRAM wait).
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<uint4*>(&m.values[8 * warp + j][8 * lane]) = v_reg[j];
        }
    }
#pragma unroll 1
    for (int w = 0; w < kWarps; ++w) {
        row_max[0] = fmaxf(row_max[0], m.maxima[w][g]);
        row_max[1] = fmaxf(row_max[1], m.maxima[w][g + 8]);
    }
    float p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i] = __expf(score[i] - row_max[i >> 1]); }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum = p[2 * r] + p[2 * r + 1];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if (tq == 0) { m.sums[warp][g + 8 * r] = sum; }
    }
#pragma unroll 1
    for (int part = 0; part < kPParts; ++part) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const unsigned bits = bf16_pair(p[2 * r], p[2 * r + 1]);
            *reinterpret_cast<unsigned*>(&m.probs[part][g + 8 * r][8 * warp + 2 * tq]) = bits;
            const float2 taken = bf16x2_bits_to_float2(bits);
            p[2 * r] -= taken.x;
            p[2 * r + 1] -= taken.y;
        }
    }
    __syncthreads();
    unsigned prob_address = smem_addr(&m.probs[0][lane & 15][(lane >> 4) * 8]);
    unsigned value_address =
        smem_addr(&m.values[(lane & 7) + ((lane >> 3) & 1) * 8][32 * warp + (lane >> 4) * 8]);
    constexpr int kPart = kRows * kPStride;
    float sums[4][4]    = {};
#pragma unroll 1
    for (int k = 0; k < kKeys / 16; ++k) {
        unsigned b[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            ldmatrix_x4_t(b[j][0], b[j][1], b[j][2], b[j][3], value_address + 2 * 16 * j);
        }
#pragma unroll 1
        for (int part = 0; part < kPParts; ++part) {
            unsigned a[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], prob_address + 2 * part * kPart);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mma_bf16(sums[j][0], sums[j][1], sums[j][2], sums[j][3], a[0], a[1], a[2], a[3],
                         b[j >> 1][2 * (j & 1)], b[j >> 1][2 * (j & 1) + 1]);
            }
        }
        prob_address += 2 * 16;
        value_address += 2 * 16 * kStride;
    }
    const std::int64_t slot0 =
        (static_cast<std::int64_t>(t) * kSplits + blockIdx.z) * kv_heads * Group + kv_head * Group;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = g + 8 * r;
        if (row >= Group) { continue; }
        float* const slot = partial + (slot0 + row) * kPartial;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<float2*>(slot + 32 * warp + 8 * j + 2 * tq) =
                make_float2(sums[j][2 * r], sums[j][2 * r + 1]);
        }
        if (warp == 0 && tq == 0) {
            float sum = 0.0f;
#pragma unroll 1
            for (int w = 0; w < kWarps; ++w) { sum += m.sums[w][row]; }
            *reinterpret_cast<float2*>(slot + kHeadDim) = make_float2(row_max[r], sum);
        }
    }
}

// One CTA per (query, query head), one thread per output dim: the used splits' partial softmaxes,
// eight at a time, rescaled to the running maximum. QHeads is a template argument for the reason
// sparse_attention_merge_kernel gives.
template <int QHeads>
__global__ void __launch_bounds__(kHeadDim)
    split_attention_merge_kernel(const float* partial, const std::int32_t* first,
                                 const std::int32_t* counts, const __nv_bfloat16* gate,
                                 __nv_bfloat16* __restrict__ out) {
    pdl::arch_enter_glue();
    partial     = pdl::arch_coherent(partial);
    gate        = pdl::arch_coherent(gate);
    const int t = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const std::int64_t at = (static_cast<std::int64_t>(t) * QHeads + head) * kHeadDim + d;
    const __nv_bfloat16 gate_bits =
        gate != nullptr ? gate[at] : __ushort_as_bfloat16(static_cast<unsigned short>(0));
    const int total =
        listed_positions(*pdl::arch_coherent(first) + t, pdl::arch_coherent(counts)[t]);
    const float* slot =
        partial + (static_cast<std::int64_t>(t) * kSplits * QHeads + head) * kPartial;
    constexpr int kTogether       = 8;
    constexpr std::int64_t kSlots = std::int64_t(QHeads) * kPartial;
    float maximum = -INFINITY, sum = 0.0f, value = 0.0f;
#pragma unroll 1
    for (int left = total; left > 0; left -= kTogether * kKeys) {
        float2 tops[kTogether];
        float values[kTogether];
#pragma unroll
        for (int s = 0; s < kTogether; ++s) {
            tops[s]   = make_float2(-INFINITY, 0.0f);
            values[s] = 0.0f;
            if (s * kKeys < left) {
                tops[s]   = *reinterpret_cast<const float2*>(slot + s * kSlots + kHeadDim);
                values[s] = slot[s * kSlots + d];
            }
        }
        const float before = maximum;
#pragma unroll
        for (int s = 0; s < kTogether; ++s) { maximum = fmaxf(maximum, tops[s].x); }
        const float rescale = __expf(before - maximum);
        sum *= rescale;
        value *= rescale;
#pragma unroll
        for (int s = 0; s < kTogether; ++s) {
            const float weight = __expf(tops[s].x - maximum);
            sum += tops[s].y * weight;
            value += values[s] * weight;
        }
        slot += kTogether * kSlots;
    }
    const __nv_bfloat16 merged = __float2bfloat16_rn(value / sum);
    out[at] =
        gate != nullptr
            ? __float2bfloat16_rn(__bfloat162float(merged) * sigmoid(__bfloat162float(gate_bits)))
            : merged;
}

// The norm and rotation of rmsnorm_rope's text form and the BF16 append of kv_cache_append in one
// launch: a warp takes one query head, one key head (into the cache) or one value head's copy.
constexpr int kEntryWarps = 4;

template <int QHeads, int KHeads>
__global__ void __launch_bounds__(kEntryWarps * 32) sparse_attention_entry_kernel(
    const std::int32_t* __restrict__ rope, const std::int32_t* __restrict__ positions,
    const __nv_bfloat162* __restrict__ q_norm, const __nv_bfloat162* __restrict__ k_norm,
    const __nv_bfloat162* q_in, const __nv_bfloat162* k_in, const __nv_bfloat162* v_in,
    const std::int32_t* __restrict__ block_table, __nv_bfloat162* __restrict__ q_out,
    __nv_bfloat162* __restrict__ k_pages, __nv_bfloat162* __restrict__ v_pages, int tokens) {
    pdl::arch_enter_glue();
    q_in                 = pdl::arch_coherent(q_in);
    k_in                 = pdl::arch_coherent(k_in);
    v_in                 = pdl::arch_coherent(v_in);
    constexpr int kPairs = kHeadDim / 2;
    const int token      = blockIdx.x;
    const int lane       = threadIdx.x & 31;
    const int unit       = static_cast<int>(blockIdx.y) * kEntryWarps + (threadIdx.x >> 5);
    if (unit >= QHeads + 2 * KHeads) { return; }
    const bool query   = unit < QHeads;
    const int head     = query ? unit : (unit - QHeads) % KHeads;
    std::int64_t pairs = (static_cast<std::int64_t>(token) * QHeads + head) * kPairs;
    if (!query) {
        const int p = positions[0] + token;
        pairs       = paged_kv_element_offset<kHeadDim, KHeads>(block_table, head, p, 0) / 2;
    }
    if (unit >= QHeads + KHeads) {
        const std::int64_t from = (static_cast<std::int64_t>(token) * KHeads + head) * kPairs;
        __stwb(reinterpret_cast<int4*>(v_pages + pairs + 4 * lane),
               load_vec<int4>(v_in + from + 4 * lane));
        return;
    }
    const auto normalized = rmsnorm_rope_d256_normalize(
        query ? q_in : k_in, query ? q_norm : k_norm,
        (static_cast<std::int64_t>(token) * (query ? QHeads : KHeads) + head) * kPairs, lane);
    __nv_bfloat162* const out = (query ? q_out : k_pages) + pairs;
#pragma unroll
    for (int k = 1; k < 4; ++k) { out[lane + 32 * k] = normalized.pair[k]; }
    // As rmsnorm_rope_d256_text_kernel: each half of the warp computes one of the two coefficient
    // pairs a lane rotates with, and the partners swap them.
    constexpr int kHalfPair = 16;
    const bool upper        = lane >= kHalfPair;
    float s = 0.0F, c = 0.0F;
    fixed_sincos<RopeKernelMode::Text1D>(rope, tokens, token,
                                         (lane & (kHalfPair - 1)) * 2 + (upper ? 1 : 0), &s, &c);
    const float s_partner = __shfl_xor_sync(0xffffffffU, s, kHalfPair);
    const float c_partner = __shfl_xor_sync(0xffffffffU, c, kHalfPair);
    out[lane] =
        rmsnorm_rope_d256_rotate(normalized.pair[0], upper ? c_partner : c, upper ? c : c_partner,
                                 upper ? s_partner : s, upper ? s : s_partner, lane);
}

template <int QHeads, int KHeads>
void launch_entry(const SparseAttentionEntry& entry, const Tensor& q, const PagedKVLayerView& cache,
                  cudaStream_t stream) {
    const auto pairs = [](const Tensor& t) { return static_cast<const __nv_bfloat162*>(t.data); };
    const int tokens = q.ne[2];
    pdl::launch_arch(
        dim3(tokens, (QHeads + 2 * KHeads + kEntryWarps - 1) / kEntryWarps), dim3(kEntryWarps * 32),
        0, stream, sparse_attention_entry_kernel<QHeads, KHeads>,
        static_cast<const std::int32_t*>(entry.rope_positions->data),
        static_cast<const std::int32_t*>(entry.positions->data), pairs(*entry.q_norm),
        pairs(*entry.k_norm), pairs(*entry.q), pairs(*entry.k), pairs(*entry.v),
        static_cast<const std::int32_t*>(cache.block_table.data),
        static_cast<__nv_bfloat162*>(q.data), static_cast<__nv_bfloat162*>(cache.k_pages.data),
        static_cast<__nv_bfloat162*>(cache.v_pages.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("sparse attention: ") + message); }
}

template <int Group, int Shift, bool Overlay>
void launch_partials_mode(const SplitAttention& call, int device, cudaStream_t stream) {
    constexpr int kDevices = 64;
    static std::array<std::once_flag, kDevices> opted;
    std::call_once(opted[static_cast<std::size_t>(device)], [] {
        CUDA_CHECK(cudaFuncSetAttribute(split_attention_kernel<Group, Shift, Overlay>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(sizeof(SplitLayout<Overlay>))));
    });
    pdl::launch_arch(dim3(call.tokens, call.kv_heads, kSplits), dim3(kThreads),
                     sizeof(SplitLayout<Overlay>), stream,
                     split_attention_kernel<Group, Shift, Overlay>,
                     static_cast<const __nv_bfloat16*>(call.q), call.first, call.selected,
                     call.counts, static_cast<const __nv_bfloat16*>(call.k_pages),
                     static_cast<const __nv_bfloat16*>(call.v_pages), call.block_table, call.scale,
                     call.partial, call.kv_heads);
    CUDA_CHECK(cudaGetLastError());
}

template <int Group, int Shift>
void launch_partials(const SplitAttention& call, cudaStream_t stream) {
    constexpr int kDevices = 64;
    static std::array<int, kDevices> sm_counts{};
    static std::array<std::once_flag, kDevices> sm_once;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    require(device >= 0 && device < kDevices, "device index out of range");
    std::call_once(sm_once[static_cast<std::size_t>(device)], [&] {
        int count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        sm_counts[static_cast<std::size_t>(device)] = count;
    });
    // Only overlay KV/QP shared memory for 2 CTAs/SM when the grid exceeds the SM count; smaller
    // grids already run at <= 1 CTA/SM and keep the un-overlaid 82 KiB layout unchanged.
    const int grid_ctas = call.tokens * call.kv_heads * kSplits;
    if (grid_ctas > sm_counts[static_cast<std::size_t>(device)]) {
        launch_partials_mode<Group, Shift, true>(call, device, stream);
    } else {
        launch_partials_mode<Group, Shift, false>(call, device, stream);
    }
}

template <int Group>
void launch_partials(const SplitAttention& call, cudaStream_t stream) {
    if (call.streamed) {
        launch_partials<Group, 2>(call, stream);
    } else {
        launch_partials<Group, kPagedKVPageShift>(call, stream);
    }
}

void launch_merge(const SplitAttention& call, cudaStream_t stream) {
    const int q_heads = call.kv_heads * call.group;
    const auto merge  = q_heads == 4    ? split_attention_merge_kernel<4>
                        : q_heads == 6  ? split_attention_merge_kernel<6>
                        : q_heads == 8  ? split_attention_merge_kernel<8>
                        : q_heads == 12 ? split_attention_merge_kernel<12>
                        : q_heads == 16 ? split_attention_merge_kernel<16>
                        : q_heads == 18 ? split_attention_merge_kernel<18>
                                        : split_attention_merge_kernel<24>;
    if (call.gate.ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, call.gate.ready)); }
    pdl::launch_arch(dim3(call.tokens, q_heads), dim3(kHeadDim), 0, stream, merge,
                     static_cast<const float*>(call.partial), call.first, call.counts,
                     static_cast<const __nv_bfloat16*>(call.gate.data),
                     static_cast<__nv_bfloat16*>(call.out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

namespace detail {

bool split_attention_supported(std::int32_t group, std::int32_t q_heads) {
    return current_device_tier() >= DeviceTier::Ampere &&
           (group == 12 || group == 8 || group == 6 || group == 4) &&
           (q_heads == 4 || q_heads == 6 || q_heads == 8 || q_heads == 12 || q_heads == 16 ||
            q_heads == 18 || q_heads == 24);
}

void launch_split_attention(const SplitAttention& call, cudaStream_t stream) {
    switch (call.group) {
    case 12:
        launch_partials<12>(call, stream);
        break;
    case 8:
        launch_partials<8>(call, stream);
        break;
    case 6:
        launch_partials<6>(call, stream);
        break;
    default:
        launch_partials<4>(call, stream);
        break;
    }
    launch_merge(call, stream);
}

} // namespace detail

bool sparse_attention_enters(const PagedKVLayerView& cache, std::int32_t q_heads,
                             std::int32_t tokens) {
    const std::int32_t heads = cache.num_kv_heads;
    return cache.storage == KvCacheStorage::BFloat16 && cache.k_pages.ne[1] == kPagedKVPageSize &&
           tokens >= 1 && tokens <= kSparseSplitTokens &&
           ((q_heads == 16 && heads == 2) || (q_heads == 24 && (heads == 2 || heads == 4)));
}

void sparse_attention_enter(const SparseAttentionEntry& entry, const PagedKVLayerView& cache,
                            Tensor& q, cudaStream_t stream) {
    const std::int32_t heads = cache.num_kv_heads, q_heads = q.ne[1], tokens = q.ne[2];
    require(sparse_attention_enters(cache, q_heads, tokens), "an entry outside its domain");
    const auto plane = [&](const Tensor* t, std::int32_t rows) {
        return t != nullptr && t->data != nullptr && t->dtype == DType::BF16 &&
               t->is_contiguous() && t->ne[0] == kHeadDim && t->ne[1] == rows && t->ne[2] == tokens;
    };
    require(plane(entry.q, q_heads) && plane(&q, q_heads) && plane(entry.k, heads) &&
                plane(entry.v, heads),
            "the entry's q, k, v and rotated q must be contiguous BF16 [256, heads, tokens]");
    const auto words = [&](const Tensor* t, std::int32_t count) {
        return t != nullptr && t->data != nullptr && t->dtype == DType::I32 && t->numel() >= count;
    };
    require(words(entry.rope_positions, tokens) && words(entry.positions, 1) &&
                cache.block_table.data != nullptr && cache.k_pages.data != nullptr &&
                cache.v_pages.data != nullptr,
            "the entry's positions must be device I32 and its cache allocated");
    for (const Tensor* norm : {entry.q_norm, entry.k_norm}) {
        require(norm != nullptr && norm->data != nullptr && norm->dtype == DType::BF16 &&
                    norm->numel() == kHeadDim,
                "the entry's norms must be BF16 [256]");
    }
    if (q_heads == 16) {
        launch_entry<16, 2>(entry, q, cache, stream);
    } else if (heads == 2) {
        launch_entry<24, 2>(entry, q, cache, stream);
    } else {
        launch_entry<24, 4>(entry, q, cache, stream);
    }
}

} // namespace ninfer::ops
