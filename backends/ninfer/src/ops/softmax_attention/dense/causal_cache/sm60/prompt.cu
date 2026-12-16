#include "ops/softmax_attention/dense/causal_cache/sm60/prompt.h"

#if defined(NINFER_TIER_PASCAL)
#include "core/device_launch.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/dense/causal_cache/small_t.cuh"
#include "ops/softmax_attention/dense/causal_cache/sm60/kv_decode.cuh"
#endif

#include "ops/common/device_tier.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
#if defined(NINFER_TIER_PASCAL)
namespace {

using sm60_attention::Coding;
using sm60_attention::decode_row8;
using sm60_attention::kHeadDim;
using sm60_attention::kKvStride;
using sm60_attention::kSliceDim;
using sm60_attention::kTile;

constexpr int kWarps   = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRows    = kWarps * 2; // 16 query rows per CTA (2 per warp)
constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ std::int32_t valid_tokens(const std::int32_t* valid_columns,
                                                     std::int32_t tokens) {
    return valid_columns == nullptr ? tokens : max(0, min(tokens, valid_columns[0]));
}

template <class Metadata, Coding K, Coding V, bool RotatedKeys, bool RotatedValues, bool Partial>
__launch_bounds__(kThreads) __global__
    void prompt_sm60_kernel(const __nv_bfloat16* __restrict__ q,
                            const std::int32_t* __restrict__ positions,
                            const std::int32_t* __restrict__ valid_columns, Metadata metadata,
                            const void* __restrict__ cache_k, const void* __restrict__ cache_v,
                            const void* __restrict__ scale_k, const void* __restrict__ scale_v,
                            std::int32_t tokens, std::int32_t q_heads, std::int32_t kv_heads,
                            float scale, __nv_bfloat16* __restrict__ out,
                            CausalKeyPartition partition, float* __restrict__ partial_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // 16*256*4 (16 KiB) + 32*65*4 (8.125 KiB) + 16*32*4 (2 KiB) = 26.125 KiB <= 48 KiB.
    __shared__ __align__(16) float q_s[kRows][kHeadDim];
    __shared__ __align__(16) float kv_s[kTile][kKvStride];
    __shared__ __align__(16) float p_s[kRows][kTile];

    const int group     = q_heads / kv_heads;
    const int kv_head   = static_cast<int>(blockIdx.y);
    const int block     = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    const int row0      = block * kRows;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int valid     = valid_tokens(valid_columns, tokens);
    const int row_count = valid * group;
    const int rows      = tokens * group;
    const auto q_index  = [&](int row, int d) {
        return (static_cast<std::int64_t>(row / group) * q_heads + kv_head * group + row % group) *
                   kHeadDim +
               d;
    };

    // Load the CTA's 16 query rows into FP32 shared memory, rotating keys when needed.
    for (int r = warp; r < kRows; r += kWarps) {
        const int row   = row0 + r;
        const bool live = row < row_count;
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = live ? __bfloat162float(__ldg(q + q_index(row, lane + 32 * i))) : 0.0f;
        }
        if constexpr (RotatedKeys) { normalized_hadamard_d256_inplace(vals, lane); }
#pragma unroll
        for (int i = 0; i < 8; ++i) { q_s[r][lane + 32 * i] = live ? vals[i] : 0.0f; }
    }
    __syncthreads();

    int window = 0;
    for (int t = row0 / group; t <= (min(row0 + kRows, row_count) - 1) / group && t < valid; ++t) {
        window = max(window, positions[t] + 1);
    }

    const int r0    = warp * 2;
    const int r1    = r0 + 1;
    const int row_a = row0 + r0;
    const int row_b = row0 + r1;
    const int qabs0 = row_a < row_count ? positions[row_a / group] : -1;
    const int qabs1 = row_b < row_count ? positions[row_b / group] : -1;
    const int warp_max_pos = max(qabs0, qabs1);

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const std::int32_t* table = metadata.block_table();
    const auto tile_page      = [&](int k0) -> int {
        const int physical = table[k0 >> kPagedKVPageShift];
        if constexpr (Partial) {
            return causal_strided_page(physical, partition);
        } else {
            return physical;
        }
    };

    const int load_k = tid >> 3; // 0..31
    const int sub    = tid & 7;  // 0..7 -> 8 dims
    const int tiles  = (window + kTile - 1) / kTile;

    for (int tile = 0; tile < tiles; ++tile) {
        const int k0   = tile * kTile;
        const int page = tile_page(k0);
        if constexpr (Partial) {
            if (page < 0) { continue; }
        }
        const int key_load     = k0 + load_k;
        const bool load_live   = key_load < window;
        const std::int64_t row_kv =
            (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
            (key_load & kPagedKVPageMask);

        // Phase 1: S = Q K^T over four 64-dim slices.
        float s0 = 0.0f;
        float s1 = 0.0f;
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            const int d0 = slice * kSliceDim;
            float vals[8];
            if (load_live) {
                decode_row8<K>(cache_k, scale_k, row_kv, d0 + 8 * sub, vals);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = 0.0f; }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { kv_s[load_k][8 * sub + i] = vals[i]; }
            __syncthreads();

            if (warp_max_pos >= k0) {
                const float* q0p = &q_s[r0][d0];
                const float* q1p = &q_s[r1][d0];
                const float* kp  = &kv_s[lane][0];
#pragma unroll 8
                for (int d = 0; d < kSliceDim; ++d) {
                    const float kv = kp[d];
                    s0             = fmaf(q0p[d], kv, s0);
                    s1             = fmaf(q1p[d], kv, s1);
                }
            }
            __syncthreads();
        }

        // Online softmax for r0 and r1 (lane = key index within the tile).
        if (warp_max_pos >= k0) {
            const int key   = k0 + lane;
            const bool k0ok = qabs0 >= 0 && key < window && key <= qabs0;
            const bool k1ok = qabs1 >= 0 && key < window && key <= qabs1;
            const float sc0 = k0ok ? s0 * scale : -CUDART_INF_F;
            const float sc1 = k1ok ? s1 * scale : -CUDART_INF_F;

            const float bm0    = warp_max(sc0);
            const float bm1    = warp_max(sc1);
            const float nm0    = fmaxf(m0, bm0);
            const float nm1    = fmaxf(m1, bm1);
            const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * kLog2E);
            const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * kLog2E);
            const float p0 =
                (nm0 > -CUDART_INF_F && sc0 > -CUDART_INF_F) ? exp2_approx((sc0 - nm0) * kLog2E) : 0.0f;
            const float p1 =
                (nm1 > -CUDART_INF_F && sc1 > -CUDART_INF_F) ? exp2_approx((sc1 - nm1) * kLog2E) : 0.0f;
            p_s[r0][lane] = p0;
            p_s[r1][lane] = p1;
            l0            = l0 * alpha0 + warp_sum(p0);
            l1            = l1 * alpha1 + warp_sum(p1);
            m0            = nm0;
            m1            = nm1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o0[i] *= alpha0;
                o1[i] *= alpha1;
            }
        }
        __syncwarp();

        // Phase 2: O += P V over four 64-dim slices.
        // o0[2*slice] holds dim 64*slice + lane; o0[2*slice+1] holds dim 64*slice + 32 + lane.
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            const int d0 = slice * kSliceDim;
            float vals[8];
            if (load_live) {
                decode_row8<V>(cache_v, scale_v, row_kv, d0 + 8 * sub, vals);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = 0.0f; }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) { kv_s[load_k][8 * sub + i] = vals[i]; }
            __syncthreads();

            if (warp_max_pos >= k0) {
                float a0_lo = o0[2 * slice], a0_hi = o0[2 * slice + 1];
                float a1_lo = o1[2 * slice], a1_hi = o1[2 * slice + 1];
#pragma unroll 4
                for (int k = 0; k < kTile; ++k) {
                    const float pk0 = p_s[r0][k];
                    const float pk1 = p_s[r1][k];
                    const float vlo = kv_s[k][lane];
                    const float vhi = kv_s[k][lane + 32];
                    a0_lo           = fmaf(pk0, vlo, a0_lo);
                    a0_hi           = fmaf(pk0, vhi, a0_hi);
                    a1_lo           = fmaf(pk1, vlo, a1_lo);
                    a1_hi           = fmaf(pk1, vhi, a1_hi);
                }
                o0[2 * slice]     = a0_lo;
                o0[2 * slice + 1] = a0_hi;
                o1[2 * slice]     = a1_lo;
                o1[2 * slice + 1] = a1_hi;
            }
            __syncthreads();
        }
    }

    // Store normalized outputs (unrotating values directly in registers when RotatedValues).
    const auto store_row = [&](int row, float m, float l, float (&o)[8]) {
        if (row >= rows) { return; }
        const bool live = row < row_count;
        const float inv = (live && l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[i] = live ? o[i] * inv : 0.0f; }
        if constexpr (RotatedValues) { normalized_hadamard_d256_inplace(o, lane); }
        if constexpr (Partial) {
            const float lse  = (live && l > 0.0f) ? m + logf(l) : -CUDART_INF_F;
            const int q_head = kv_head * group + row % group;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                causal_store_partial_output(partial_out, q_head, lane + 32 * i, row / group,
                                            q_heads, live ? o[i] : 0.0f, lse, lane == 0 && i == 0);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out[q_index(row, lane + 32 * i)] = __float2bfloat16_rn(live ? o[i] : 0.0f);
            }
        }
    };
    store_row(row_a, m0, l0, o0);
    store_row(row_b, m1, l1, o1);
#else
    (void)q;
    (void)positions;
    (void)valid_columns;
    (void)metadata;
    (void)cache_k;
    (void)cache_v;
    (void)scale_k;
    (void)scale_v;
    (void)tokens;
    (void)q_heads;
    (void)kv_heads;
    (void)scale;
    (void)out;
    (void)partition;
    (void)partial_out;
#endif
}

template <class F>
void with_codings(KvCacheStorage storage, F&& f) {
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return f.template operator()<Coding::Bf16, Coding::Bf16, false, false>();
    case KvCacheStorage::Int8Group64:
        return f.template operator()<Coding::Int8, Coding::Int8, true, false>();
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return f.template operator()<Coding::Int8, Coding::Int4, true, false>();
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return f.template operator()<Coding::Lloyd4, Coding::Int4, true, false>();
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return f.template operator()<Coding::Int4E8, Coding::Int4, true, false>();
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return f.template operator()<Coding::RootE8, Coding::Int4, true, false>();
    case KvCacheStorage::Fp8E4M3Row256:
        return f.template operator()<Coding::Fp8, Coding::Fp8, true, false>();
    case KvCacheStorage::Nvfp4Group16:
        return f.template operator()<Coding::Nvfp4, Coding::Nvfp4, true, true>();
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return f.template operator()<Coding::Fp8, Coding::Nvfp4, true, true>();
    case KvCacheStorage::Bf16Packed:
        throw std::invalid_argument(
            "causal_attention_prompt_sm60: a bf16p KV cache needs sm_75 or newer");
    default:
        break;
    }
    throw std::invalid_argument("causal_attention_prompt_sm60: unknown KV storage");
}

template <bool Partial, class View, class Metadata>
void launch(const Tensor& q, const Tensor& positions, const std::int32_t* valid_columns,
            float scale, const View& cache, Metadata metadata, Tensor* out,
            CausalKeyPartition partition, float* partial_out, cudaStream_t stream) {
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t tokens   = q.ne[2];
    const std::int32_t kv_heads = cache.num_kv_heads;
    if (cache.head_dim != kHeadDim || q.ne[0] != kHeadDim || kv_heads <= 0 ||
        q_heads % kv_heads != 0 || tokens <= 0) {
        throw std::invalid_argument("causal_attention_prompt_sm60: unsupported geometry");
    }
    const std::int32_t rows = tokens * (q_heads / kv_heads);
    const dim3 grid(static_cast<unsigned>((rows + kRows - 1) / kRows),
                    static_cast<unsigned>(kv_heads));
    with_codings(cache.storage, [&]<Coding K, Coding V, bool RotatedKeys, bool RotatedValues>() {
        prompt_sm60_kernel<Metadata, K, V, RotatedKeys, RotatedValues, Partial>
            <<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int32_t*>(positions.data), valid_columns, metadata,
                cache.k_pages.data, cache.v_pages.data, cache.k_scale_pages.data,
                cache.v_scale_pages.data, tokens, q_heads, kv_heads, scale,
                out == nullptr ? nullptr : static_cast<__nv_bfloat16*>(out->data), partition,
                partial_out);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace
#endif

bool causal_attention_prompt_sm60_applies(KvCacheStorage storage, std::int32_t batch) {
    return storage != KvCacheStorage::Bf16Packed && batch == 1 && current_device_pascal();
}

void causal_attention_prompt_sm60_launch(const Tensor& q, const Tensor& positions, float scale,
                                         const PagedKVLayerView& cache, Tensor& out,
                                         cudaStream_t stream) {
#if defined(NINFER_TIER_PASCAL)
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    launch<false>(q, positions, nullptr, scale, cache, metadata, &out, {}, nullptr, stream);
#else
    (void)q;
    (void)positions;
    (void)scale;
    (void)cache;
    (void)out;
    (void)stream;
    throw std::logic_error("causal_attention_prompt_sm60: this build does not target Pascal");
#endif
}

void causal_attention_prompt_sm60_launch(const Tensor& q, const Tensor& positions,
                                         const Tensor& valid_columns, const Tensor& table_rows,
                                         float scale, const PagedKVBatchLayerView& cache,
                                         Tensor& out, cudaStream_t stream) {
#if defined(NINFER_TIER_PASCAL)
    const PagedKVBatchMetadata<false> metadata{
        .tables        = static_cast<const std::int32_t*>(cache.block_tables.data),
        .valid_columns = nullptr,
        .table_rows    = static_cast<const std::int32_t*>(table_rows.data),
        .table_stride  = cache.block_tables.ne[0],
    };
    launch<false>(q, positions, static_cast<const std::int32_t*>(valid_columns.data), scale, cache,
                  metadata, &out, {}, nullptr, stream);
#else
    (void)q;
    (void)positions;
    (void)valid_columns;
    (void)table_rows;
    (void)scale;
    (void)cache;
    (void)out;
    (void)stream;
    throw std::logic_error("causal_attention_prompt_sm60: this build does not target Pascal");
#endif
}

void causal_attention_prompt_sm60_partial_launch(const Tensor& q, const Tensor& positions,
                                                 const Tensor& valid_columns,
                                                 const Tensor& table_rows, float scale,
                                                 PagedKVBatchLayerView cache, float* partial_out,
                                                 cudaStream_t stream) {
#if defined(NINFER_TIER_PASCAL)
    if (q.ne[3] != 1 || partial_out == nullptr) {
        throw std::invalid_argument(
            "causal_attention_prompt_sm60_partial: one sequence and a partial output are required");
    }
    const PagedKVBatchMetadata<false> metadata{
        .tables        = static_cast<const std::int32_t*>(cache.block_tables.data),
        .valid_columns = nullptr,
        .table_rows    = static_cast<const std::int32_t*>(table_rows.data),
        .table_stride  = cache.block_tables.ne[0],
    };
    const CausalKeyPartition partition{
        .segment_keys = 0, .page_stride = cache.page_stride, .page_residue = cache.page_residue};
    launch<true>(q, positions, static_cast<const std::int32_t*>(valid_columns.data), scale, cache,
                 metadata, nullptr, partition, partial_out, stream);
#else
    (void)q;
    (void)positions;
    (void)valid_columns;
    (void)table_rows;
    (void)scale;
    (void)cache;
    (void)partial_out;
    (void)stream;
    throw std::logic_error("causal_attention_prompt_sm60: this build does not target Pascal");
#endif
}

} // namespace ninfer::ops::detail
