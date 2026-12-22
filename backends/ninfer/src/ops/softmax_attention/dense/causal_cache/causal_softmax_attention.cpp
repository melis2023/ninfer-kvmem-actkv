// ninfer::ops - causal cached Softmax Attention validation and finite route dispatch.
#include "ninfer/ops/softmax_attention.h"

#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/sigmoid_mul.h"

#include "core/layout.h"
#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/kv_cache/d256_profile.h"
#include "ops/softmax_attention/dense/causal_cache/geometry.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_plan.h"
#include "ops/softmax_attention/dense/causal_cache/prompt_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_fast_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_fast_plan.h"
#include "ops/softmax_attention/dense/causal_cache/prompt_policy.h"
#include "ops/softmax_attention/dense/causal_cache/sm60/prompt.h"
#include "ops/softmax_attention/dense/causal_cache/sm70/prompt.h"
#include "ops/softmax_attention/dense/causal_cache/route.h"
#include "ops/softmax_attention/dense/causal_cache/small_t_launch.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim                      = 256;
constexpr float kExpectedScale                       = 0.0625f;
constexpr std::int32_t kMaximumVerifyTokens          = 16;
constexpr std::int32_t kMaximumSingleRowVerifyTokens = 64;
constexpr std::uint32_t kTwoChunkPromptVisibleKeys   = 512;
constexpr std::uint32_t kThreeChunkPromptVisibleKeys = 1024;
// Visible keys per query row from which chunked small-T beats the prompt route for a single-row
// prefill of 17 to 64 rows. Fitted on an RTX 5090 over every KV storage, widths 17-64 and 256 to
// 64K visible keys: each value is the multiple with the least total time lost against the
// faster route (the crossover lies between about 32 and 128 keys per row).
constexpr std::uint32_t kSmallPrefillKeysPerRow24 = 64;
constexpr std::uint32_t kSmallPrefillKeysPerRow16 = 80;

std::int32_t causal_attention_chunk_tokens(std::int32_t q_heads, std::int32_t width,
                                           std::int32_t batch_size, KvCacheStorage storage,
                                           CausalAttentionExecutionEnvelope envelope) {
    if (causal_attention_model_query_heads(q_heads) == 16) return 6;
    // Balance the two narrow BF16 chunks; INT8 benefits from 5+4/5 at long contexts.
    const bool bf16 = storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Bf16Packed;
    if (batch_size == 1 && ((bf16 && width >= 9 && width <= 12) ||
                            (storage == KvCacheStorage::Int8Group64 && width >= 9 && width <= 10 &&
                             envelope.max_visible_keys > 4096)))
        return (width + 1) / 2;
    return 8;
}

void require_causal_geometry(AttentionHeadGeometry geometry, const char* op) {
    if (!valid_attention_head_geometry(geometry) || geometry.head_dim != kHeadDim ||
        !causal_attention_geometry_supported(geometry.query_heads, geometry.kv_heads)) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
}

// Whether a prompt-route launch over this cache runs the fast NVFP4 kernel: NVFP4-G16 storage on a
// card running the 120a code, the fast prompt kernel selected (--fast-prefill-kernel,
// NINFER_PROMPT_FAST or the profile's attn_prompt_fast), more than 2048 visible keys and a single
// query row.
bool prompt_nvfp4_fast(KvCacheStorage storage, CausalAttentionExecutionEnvelope envelope,
                       std::int32_t batch_size) {
#if defined(NINFER_SM120_NVFP4)
    return storage == KvCacheStorage::Nvfp4Group16 && batch_size == 1 &&
           current_device_blackwell() &&
           detail::causal_attention_prompt_fast_kernel(storage, envelope.fast_prompt_kernel) &&
           detail::nvfp4_fast_prompt_applies(envelope.max_visible_keys);
#else
    (void)storage;
    (void)envelope;
    (void)batch_size;
    return false;
#endif
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

D256KVCacheProfile causal_cache_profile(KvCacheStorage storage) {
    if (storage == KvCacheStorage::Float16) {
        throw std::invalid_argument(
            "causal_softmax_attention: native FP16 KV is a sparse-attention profile");
    }
    return d256_kv_cache_profile(storage);
}

std::uint32_t validate_cache(const PagedKVLayerView& cache, std::int32_t kv_heads, const char* op) {
    const D256KVCacheProfile profile = causal_cache_profile(cache.storage);
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_table.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != profile.key_code_dtype ||
        cache.v_pages.dtype != profile.value_code_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    require_shape(cache.k_pages, profile.key_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, profile.value_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_table.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block table must be I32");
    }
    require_shape(cache.block_table, logical_pages, 1, 1, 1, op, "block table");
    require_contiguous_nonnull(cache.block_table, op, "block table");

    if (profile.scale_leading_extent == 0) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": the KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    if (cache.k_scale_pages.dtype != profile.key_scale_dtype ||
        cache.v_scale_pages.dtype != profile.value_scale_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, profile.scale_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k scale pages");
    require_shape(cache.v_scale_pages, profile.value_scale_leading_extent, kPagedKVPageSize,
                  kv_heads,
                  physical_pages, op, "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                   const char* op) {
    const D256KVCacheProfile profile = causal_cache_profile(cache.storage);
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.k_pages.dtype != profile.key_code_dtype ||
        cache.v_pages.dtype != profile.value_code_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    require_shape(cache.k_pages, profile.key_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k pages");
    require_shape(cache.v_pages, profile.value_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    if (cache.block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, op, "block tables");
    require_contiguous_nonnull(cache.block_tables, op, "block tables");

    if (profile.scale_leading_extent == 0) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": the KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    if (cache.k_scale_pages.dtype != profile.key_scale_dtype ||
        cache.v_scale_pages.dtype != profile.value_scale_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, profile.scale_leading_extent, kPagedKVPageSize, kv_heads,
                  physical_pages, op, "cache k scale pages");
    require_shape(cache.v_scale_pages, profile.value_scale_leading_extent, kPagedKVPageSize,
                  kv_heads,
                  physical_pages, op, "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

void validate_envelope(CausalAttentionExecutionEnvelope envelope, const PagedKVLayerView& cache,
                       std::int32_t tokens, const char* op) {
    const std::uint32_t capacity = validate_cache(cache, cache.num_kv_heads, op);
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
    if (envelope.max_visible_keys < static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument(std::string(op) + ": execution envelope is shorter than T");
    }
}

void validate_attention_tensors(const Tensor& q, const Tensor& positions, const Tensor& out,
                                AttentionHeadGeometry geometry, const PagedKVLayerView& cache,
                                CausalAttentionExecutionEnvelope envelope, float scale,
                                const char* op) {
    require_causal_geometry(geometry, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_shape(q, kHeadDim, q_heads, tokens, 1, op, "q");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_shape(out, kHeadDim, q_heads, tokens, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    validate_envelope(envelope, cache, tokens, op);
}

void validate_batched_attention_tensors(const Tensor& q, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& kv_table_rows,
                                        const Tensor& out, const PagedKVBatchLayerView& cache,
                                        AttentionHeadGeometry geometry,
                                        CausalAttentionExecutionEnvelope envelope, float scale,
                                        const char* op) {
    require_causal_geometry(geometry, op);
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": batch metadata must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = geometry.query_heads;
    const std::int32_t kv_heads = geometry.kv_heads;
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (!batch_rows_admitted(width, batch) || (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument(std::string(op) + ": unsupported B/W domain");
    }
    require_shape(q, kHeadDim, q_heads, width, batch, op, "q");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_shape(out, kHeadDim, q_heads, width, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        (!masked && envelope.max_visible_keys < static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(
            std::string(op) + ": invalid execution envelope or table min=" +
            std::to_string(envelope.min_visible_keys) + " max=" +
            std::to_string(envelope.max_visible_keys) + " capacity=" +
            std::to_string(capacity) + " width=" + std::to_string(width) + " batch=" +
            std::to_string(batch) + " masked=" + std::to_string(masked ? 1 : 0) +
            " table_rows=" + std::to_string(cache.block_tables.ne[1]));
    }
}

struct SmallTWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
SmallTWorkspace allocate_small_t_workspace(Allocator& workspace, std::int32_t q_heads,
                                           std::int32_t tokens, std::int32_t splits,
                                           std::int32_t batch_size) {
    return {
        workspace.alloc(DType::FP32, {kHeadDim, q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
    };
}

struct SmallTTileWorkspace {
    SmallTWorkspace partial;
    Tensor valid;
    Tensor rows;
};

// The partials and per-tile metadata of the parallel query tiles over `width` columns.
template <class Allocator>
SmallTTileWorkspace allocate_small_t_tile_workspace(Allocator& workspace, std::int32_t q_heads,
                                                    std::int32_t width, std::int32_t tile_width,
                                                    KvCacheStorage storage,
                                                    CausalAttentionExecutionEnvelope envelope) {
    const std::int32_t tiles  = width / tile_width;
    const std::int32_t splits = detail::causal_attention_split_capacity(q_heads, tile_width,
                                                                        storage, envelope, tiles);
    SmallTWorkspace partial =
        allocate_small_t_workspace(workspace, q_heads, tile_width, splits, tiles);
    Tensor valid = workspace.alloc(DType::I32, {tiles});
    Tensor rows  = workspace.alloc(DType::I32, {tiles});
    return {partial, valid, rows};
}

template <typename Launch>
void for_each_small_t_chunk(const Tensor& q, const Tensor& positions, WorkspaceArena& workspace,
                            KvCacheStorage cache_storage, CausalAttentionExecutionEnvelope envelope,
                            Tensor& out, Launch&& launch) {
    for (std::int32_t begin = 0; begin < q.ne[2];
         begin +=
         causal_attention_chunk_tokens(q.ne[1], q.ne[2], 1, cache_storage, envelope)) {
        const std::int32_t count = std::min(
            causal_attention_chunk_tokens(q.ne[1], q.ne[2], 1, cache_storage, envelope),
            q.ne[2] - begin);
        auto chunk_scope = workspace.scope();
        const std::int32_t splits =
            detail::causal_attention_split_capacity(q.ne[1], count, cache_storage, envelope);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], count, splits, 1);
        Tensor q_chunk          = q.slice(2, begin, count);
        Tensor position_chunk   = positions.slice(0, begin, count);
        Tensor out_chunk        = out.slice(2, begin, count);
        launch(begin, count, q_chunk, position_chunk, partial, out_chunk);
    }
}

// Returns whether the gate was applied.
bool launch_chunked_small_t(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                            CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                            Tensor& out, cudaStream_t stream, const void* gate,
                            float* partial_out) {
    if (const std::int32_t tile = detail::causal_attention_parallel_tile_width(
            q.ne[1], q.ne[2], q.ne[3], cache.storage);
        tile > 0) {
        // One batched append, then every tile reads the cache at once; the reduce applies the gate.
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                             stream);
        auto tile_scope = workspace.scope();
        SmallTTileWorkspace tiles = allocate_small_t_tile_workspace(
            workspace, q.ne[1], q.ne[2], tile, cache.storage, envelope);
        detail::causal_attention_small_t_tiles_launch(
            q, positions, valid_columns.data == nullptr ? nullptr : &valid_columns, &table_rows,
            scale, cache, envelope, tile, tiles.valid, tiles.rows, tiles.partial.acc,
            tiles.partial.m, tiles.partial.l, out, stream, gate, partial_out);
        return true;
    }
    for (std::int32_t begin = 0; begin < q.ne[2];
         begin += causal_attention_chunk_tokens(q.ne[1], q.ne[2], q.ne[3], cache.storage,
                                                        envelope)) {
        const std::int32_t count  = std::min(causal_attention_chunk_tokens(
                                                q.ne[1], q.ne[2], q.ne[3], cache.storage, envelope),
                                             q.ne[2] - begin);
        auto chunk_scope          = workspace.scope();
        const std::int32_t splits = detail::causal_attention_split_capacity(
            q.ne[1], count, cache.storage, envelope, q.ne[3]);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], count, splits, q.ne[3]);
        detail::causal_attention_small_t_launch(q, k, v, positions, valid_columns, table_rows,
                                                scale, cache, envelope, begin, count, partial.acc,
                                                partial.m, partial.l, out, stream, nullptr,
                                                partial_out);
    }
    return false;
}

void launch_cached_chunked_small_t(const Tensor& q, const Tensor& positions, float scale,
                                   const PagedKVLayerView& cache,
                                   CausalAttentionExecutionEnvelope envelope,
                                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    if (const std::int32_t tile =
            detail::causal_attention_parallel_tile_width(q.ne[1], q.ne[2], 1, cache.storage);
        tile > 0) {
        auto tile_scope = workspace.scope();
        SmallTTileWorkspace tiles = allocate_small_t_tile_workspace(
            workspace, q.ne[1], q.ne[2], tile, cache.storage, envelope);
        detail::causal_attention_small_t_tiles_launch(
            q, positions, nullptr, nullptr, scale, single_row_paged_kv_batch_view(cache), envelope,
            tile, tiles.valid, tiles.rows, tiles.partial.acc, tiles.partial.m, tiles.partial.l,
            out, stream);
        return;
    }
    for_each_small_t_chunk(
        q, positions, workspace, cache.storage, envelope, out,
        [&](std::int32_t, std::int32_t, const Tensor& q_chunk, const Tensor& position_chunk,
            SmallTWorkspace& partial, Tensor& out_chunk) {
            detail::causal_attention_cached_small_t_launch(q_chunk, position_chunk, scale, cache,
                                                           envelope, partial.acc, partial.m,
                                                           partial.l, out_chunk, stream);
        });
}

} // namespace

namespace detail {

CausalAttentionRoute causal_attention_resolve_route(std::int32_t call_q_heads, std::int32_t width,
                                                    std::int32_t batch_size, KvCacheStorage storage,
                                                    CausalAttentionExecutionEnvelope envelope) {
    (void)causal_cache_profile(storage);
    if (kv_storage_sealed(storage)) {
        return sealed::prompt_width(width) ? CausalAttentionRoute::Prompt
                                           : CausalAttentionRoute::SmallT;
    }
    // A tensor-parallel share takes the routes measured for its model.
    const std::int32_t q_heads = causal_attention_model_query_heads(call_q_heads);
    if (envelope.small_prefill && batch_size == 1 && width > kMaximumVerifyTokens &&
        width <= kMaximumSingleRowVerifyTokens) {
        const std::uint32_t keys_per_row =
            q_heads == 16 ? kSmallPrefillKeysPerRow16 : kSmallPrefillKeysPerRow24;
        if (envelope.max_visible_keys >= static_cast<std::uint32_t>(width) * keys_per_row) {
            return CausalAttentionRoute::ChunkedSmallT;
        }
        return CausalAttentionRoute::Prompt;
    }
    const std::int32_t maximum_verify_tokens = batch_size == 1 && envelope.wide_verification
                                                   ? kMaximumSingleRowVerifyTokens
                                                   : kMaximumVerifyTokens;
    if (envelope.invariant_segment_keys != 0 && width <= maximum_verify_tokens) {
        // Invariant reductions: every verification width on the split-KV kernels, whose splits
        // the segments fix.
        return width <= (q_heads == 24 ? 8 : 6) ? CausalAttentionRoute::SmallT
                                                : CausalAttentionRoute::ChunkedSmallT;
    }
    if (q_heads == 24 && width <= maximum_verify_tokens) {
        if (batch_size == 1) {
            std::uint32_t prompt_limit = 0;
            switch (storage) {
            case KvCacheStorage::Float16:
                throw std::invalid_argument("native FP16 KV requires sparse attention");
            case KvCacheStorage::Mxfp8:
                throw std::invalid_argument("MXFP8 KV is Inkling 2's own cache");
            case KvCacheStorage::SealedK4V4:
            case KvCacheStorage::SealedK4V2:
            case KvCacheStorage::SealedK2V2:
                break; // routed above
            case KvCacheStorage::BFloat16:
            case KvCacheStorage::Bf16Packed:
                prompt_limit = width <= 4 ? 128 : width <= 8 ? 256 : 640;
                break;
            case KvCacheStorage::Int8Group64:
            case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
            case KvCacheStorage::RotatedLloyd4KeyInt4Value:
            case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
            case KvCacheStorage::RotatedE8RootKeyInt4Value:
                // The INT8 family shares one prompt and one small-T kernel, so its codings share
                // INT8's cutoff; rk8v4 and rk4v4 used to fall through to small-T. On the 27B
                // (2026-09-24) that made 9-16 columns over 64-224 keys 1.1-1.9x faster, except
                // rk8v4 at 9 columns over 224 keys (12% slower), the same trade INT8 makes there.
                prompt_limit = width <= 8 ? 0 : 256;
                break;
            case KvCacheStorage::Fp8E4M3Row256:
                prompt_limit = width <= 4 ? 0 : width <= 8 ? 128 : 320;
                break;
            case KvCacheStorage::Nvfp4Group16:
                prompt_limit = width <= 8 ? 0 : 256;
                break;
            case KvCacheStorage::Fp8KeyNvfp4Value:
                prompt_limit = width <= 4 ? 0 : width <= 8 ? 128 : 320;
                break;
            }
            if (envelope.max_visible_keys <= prompt_limit) return CausalAttentionRoute::Prompt;
        }
        return width <= 8 ? CausalAttentionRoute::SmallT : CausalAttentionRoute::ChunkedSmallT;
    }
    if (width <= 6) return CausalAttentionRoute::SmallT;
    if (batch_size > 1) return CausalAttentionRoute::ChunkedSmallT;
    const std::uint32_t prompt_visible_keys =
        width <= 12 ? kTwoChunkPromptVisibleKeys : kThreeChunkPromptVisibleKeys;
    if (q_heads == 16 && width <= maximum_verify_tokens &&
        envelope.max_visible_keys > prompt_visible_keys)
        return CausalAttentionRoute::ChunkedSmallT;
    return CausalAttentionRoute::Prompt;
}

const char* causal_attention_route_name(CausalAttentionRoute route) {
    switch (route) {
    case CausalAttentionRoute::SmallT:
        return "small_t";
    case CausalAttentionRoute::ChunkedSmallT:
        return "chunked_small_t";
    case CausalAttentionRoute::Prompt:
        return "prompt";
    }
    return "unknown";
}

} // namespace detail

std::uint32_t causal_attention_invariant_segment_keys(std::uint32_t max_context) {
    // The smallest geometry's split capacity (CausalD256H24Kv4::SmallTMaximumSplits), so one
    // segment serves either geometry.
    constexpr std::uint32_t kMaximumSegments = 85;
    const std::uint32_t keys =
        (max_context + kMaximumSegments - 1) / kMaximumSegments + kPagedKVPageSize - 1;
    return std::max<std::uint32_t>(kPagedKVPageSize, keys / kPagedKVPageSize * kPagedKVPageSize);
}

int causal_softmax_attention_route_family(AttentionHeadGeometry geometry,
                                          KvCacheStorage cache_storage,
                                          CausalAttentionExecutionEnvelope envelope,
                                          std::int32_t batch_size, std::int32_t width) {
    require_causal_geometry(geometry, "causal_softmax_attention route family");
    switch (detail::causal_attention_resolve_route(geometry.query_heads, width, batch_size,
                                                   cache_storage, envelope)) {
    case detail::CausalAttentionRoute::SmallT:
        return 0;
    case detail::CausalAttentionRoute::ChunkedSmallT:
        return 1;
    case detail::CausalAttentionRoute::Prompt:
        return 2;
    }
    return 2;
}

int causal_softmax_attention_small_t_launches(AttentionHeadGeometry geometry,
                                              KvCacheStorage cache_storage,
                                              CausalAttentionExecutionEnvelope envelope,
                                              std::int32_t batch_size, std::int32_t width) {
    require_causal_geometry(geometry, "causal_softmax_attention small-T launches");
    switch (detail::causal_attention_resolve_route(geometry.query_heads, width, batch_size,
                                                   cache_storage, envelope)) {
    case detail::CausalAttentionRoute::SmallT:
        return 1;
    case detail::CausalAttentionRoute::ChunkedSmallT: {
        // Parallel query tiles run as one launch; otherwise launch_chunked_small_t's loop runs
        // one per chunk of this width.
        if (detail::causal_attention_parallel_tile_width(geometry.query_heads, width, batch_size,
                                                         cache_storage) > 0) {
            return 1;
        }
        const std::int32_t chunk = causal_attention_chunk_tokens(geometry.query_heads, width,
                                                                 batch_size, cache_storage, envelope);
        return (width + chunk - 1) / chunk;
    }
    case detail::CausalAttentionRoute::Prompt:
        return 0;
    }
    return 0;
}

void causal_softmax_attention_load_modules(AttentionHeadGeometry geometry,
                                           KvCacheStorage cache_storage, bool cached_input,
                                           std::int32_t max_width) {
    require_causal_geometry(geometry, "causal_softmax_attention module load");
    if (max_width < 1) {
        throw std::invalid_argument(
            "causal_softmax_attention module load: max_width must be positive");
    }
    if (kv_storage_sealed(cache_storage)) { return sealed::load_modules(geometry, cache_storage); }
    detail::causal_attention_small_t_load_modules(geometry.query_heads, geometry.kv_heads,
                                                  cache_storage, cached_input, max_width);
}

std::int32_t causal_softmax_attention_prompt_wave_tokens(AttentionHeadGeometry geometry) {
    require_causal_geometry(geometry, "causal_softmax_attention prompt wave");
    int device          = 0;
    int multiprocessors = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    // Every prompt kernel runs one CTA per SM over at most kPromptWaveRows query rows of one head,
    // and kPromptWaveRows is a multiple of every prompt kernel's row block.
    const std::int32_t row_blocks = std::max(1, multiprocessors / geometry.query_heads);
    return row_blocks * detail::kPromptWaveRows;
}

std::int32_t causal_softmax_attention_prompt_aligned_chunk(AttentionHeadGeometry geometry,
                                                          KvCacheStorage storage,
                                                          bool fast_prompt_kernel,
                                                          std::int32_t requested) {
    require_causal_geometry(geometry, "causal_softmax_attention prompt chunk");
    if (kv_storage_sealed(storage)) { return sealed::prompt_aligned_chunk(geometry, requested); }
    constexpr std::int32_t kGranule = 128;
    if (requested < 2 * kGranule || !kv_cache_is_int8_family(storage)) { return requested; }
    const std::int32_t rows =
        current_device_pascal()
            ? 16
            : (detail::causal_attention_prompt_fast_kernel(storage, fast_prompt_kernel)
                   ? detail::kPromptWaveRows
                   : 64);
    int device              = 0;
    int multiprocessors     = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    if (multiprocessors <= 0) { return requested; }
    const auto efficiency = [&](std::int32_t chunk) {
        const std::int64_t ctas  = static_cast<std::int64_t>((chunk + rows - 1) / rows) *
                                  geometry.query_heads;
        const std::int64_t waves = (ctas + multiprocessors - 1) / multiprocessors;
        return static_cast<double>(ctas) / static_cast<double>(waves * multiprocessors);
    };
    std::int32_t best   = requested;
    double best_filled  = efficiency(requested);
    const std::int32_t lo = std::max(kGranule, requested / 2 / kGranule * kGranule);
    for (std::int32_t chunk = lo; chunk <= requested + 2 * kGranule; chunk += kGranule) {
        const double filled = efficiency(chunk);
        const bool nearer   = std::abs(chunk - requested) < std::abs(best - requested);
        if (filled > best_filled + 1e-9 || (filled > best_filled - 1e-9 && nearer)) {
            best        = chunk;
            best_filled = filled;
        }
    }
    return best;
}

static std::size_t workspace_capacity_bytes(AttentionHeadGeometry geometry,
                                            KvCacheStorage cache_storage,
                                            CausalAttentionExecutionEnvelope envelope,
                                            std::int32_t batch_size, std::int32_t min_width,
                                            std::int32_t max_width) {
    const std::int32_t q_heads = geometry.query_heads;
    // Propagate d256_kv_cache_profile's own diagnostic for an unrecognized storage selection
    // rather than folding it into the generic message below.
    (void)causal_cache_profile(cache_storage);
    if (cache_storage == KvCacheStorage::Bf16Packed && current_device_pre_turing()) {
        throw std::invalid_argument("--kv-dtype bf16p needs sm_75 or newer");
    }
    if (min_width <= 0 || max_width < min_width || !batch_rows_admitted(max_width, batch_size) ||
        (batch_size > 1 && max_width > kMaximumVerifyTokens) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys) {
        throw std::invalid_argument(
            "causal_softmax_attention workspace: invalid profile or interval");
    }

    if (kv_storage_sealed(cache_storage)) {
        return sealed::attention_workspace_bytes(geometry, cache_storage, envelope, batch_size,
                                                 min_width, max_width);
    }

    const auto chunk_capacity = [&](std::int32_t width) {
        const std::int32_t splits = detail::causal_attention_split_capacity(
            q_heads, width, cache_storage, envelope, batch_size);
        WorkspaceLayoutBuilder layout;
        (void)allocate_small_t_workspace(layout, q_heads, width, splits, batch_size);
        return layout.peak_bytes(1);
    };
    const auto exact_capacity = [&](std::int32_t width) {
        const detail::CausalAttentionRoute route = detail::causal_attention_resolve_route(
            q_heads, width, batch_size, cache_storage, envelope);
        if (route == detail::CausalAttentionRoute::Prompt) { return std::size_t{0}; }
        if (route == detail::CausalAttentionRoute::SmallT) { return chunk_capacity(width); }
        std::size_t maximum = 0;
        if (const std::int32_t tile = detail::causal_attention_parallel_tile_width(
                q_heads, width, batch_size, cache_storage);
            tile > 0) {
            WorkspaceLayoutBuilder layout;
            (void)allocate_small_t_tile_workspace(layout, q_heads, width, tile, cache_storage,
                                                  envelope);
            return layout.peak_bytes(1);
        }
        for (std::int32_t begin = 0; begin < width;
             begin += causal_attention_chunk_tokens(q_heads, width, batch_size,
                                                            cache_storage, envelope)) {
            maximum = std::max(
                maximum,
                chunk_capacity(std::min(causal_attention_chunk_tokens(
                                            q_heads, width, batch_size, cache_storage, envelope),
                                        width - begin)));
        }
        return maximum;
    };

    std::size_t maximum = 0;
    const std::int32_t maximum_verify_tokens =
        batch_size == 1 && (envelope.wide_verification || envelope.small_prefill)
            ? kMaximumSingleRowVerifyTokens
            : kMaximumVerifyTokens;
    if (min_width <= maximum_verify_tokens) {
        const std::int32_t last = std::min(max_width, maximum_verify_tokens);
        for (std::int32_t width = min_width; width <= last; ++width) {
            maximum = std::max(maximum, exact_capacity(width));
        }
    }
    if (batch_size == 1 &&
        (kv_cache_is_int8_family(cache_storage) ||
         cache_storage == KvCacheStorage::Fp8E4M3Row256) &&
        detail::causal_attention_prompt_fast_kernel(cache_storage, envelope.fast_prompt_kernel)) {
        // The fast prompt kernels' (INT8 family, row-scaled FP8) split partials. Only widths past
        // every graph-captured call split (int8/prompt_fast_plan.h), and those always take the prompt
        // route, so each plans at the envelope's maximum, which bounds every launch inside it. The
        // FP8 fast CTA is four warps, so its plan never takes the wide eight-warp candidate.
        const detail::CausalPromptI8FastSplitPolicy policy =
            detail::causal_attention_prompt_fast_split_policy();
        const std::int32_t multiprocessors = detail::current_device_multiprocessors(170);
        const bool wide                    = cache_storage == KvCacheStorage::Fp8E4M3Row256
                                                 ? false
                                                 : detail::causal_prompt_i8_fast_wide(cache_storage);
        for (std::int32_t width = std::max(min_width, detail::kCausalPromptI8FastMinSplitWidth);
             width <= max_width && policy.maximum > 1; ++width) {
            const detail::CausalPromptI8FastPlan plan = detail::causal_prompt_i8_fast_plan(
                q_heads, width, envelope.max_visible_keys, multiprocessors, wide, policy);
            maximum = std::max(
                maximum, detail::causal_prompt_i8_fast_split_bytes(q_heads, width, plan.splits));
        }
    }
    if (prompt_nvfp4_fast(cache_storage, envelope, batch_size)) {
        // The fast NVFP4 prompt kernel's split partials. A launch plans its split count from the
        // visible keys it passes, and fewer keys never select more splits, so each width reserves
        // its plan at the most keys within the envelope at which it still runs the kernel: a width
        // takes the prompt route up to some key count (single-row prefill widths and narrow
        // verification widths leave it for small-T past theirs), and the kernel needs more than
        // 2048 keys.
        const auto prompt_route = [&](std::int32_t width, std::uint32_t keys) {
            CausalAttentionExecutionEnvelope at = envelope;
            at.max_visible_keys                 = keys;
            return detail::causal_attention_resolve_route(q_heads, width, batch_size,
                                                          cache_storage, at) ==
                   detail::CausalAttentionRoute::Prompt;
        };
        for (std::int32_t width = min_width; width <= max_width; ++width) {
            std::uint32_t keys = envelope.max_visible_keys;
            if (!prompt_route(width, keys)) {
                // The prompt route holds for every key count up to its last one.
                std::uint32_t low  = 0;
                std::uint32_t high = keys;
                while (high - low > 1) {
                    const std::uint32_t middle = low + (high - low) / 2;
                    if (prompt_route(width, middle)) {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                keys = low;
            }
            if (keys < envelope.min_visible_keys || !detail::nvfp4_fast_prompt_applies(keys)) {
                continue;
            }
            const detail::RotatedFastPromptPlan plan =
                detail::rotated_fast_prompt_plan(q_heads, width, keys);
            maximum = std::max(
                maximum, detail::rotated_fast_prompt_split_bytes(q_heads, width, plan.splits));
        }
    }
    return maximum;
}

std::size_t causal_softmax_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, KvCacheStorage cache_storage,
    CausalAttentionExecutionEnvelope envelope, std::int32_t batch_size, std::int32_t min_width,
    std::int32_t max_width) {
    require_causal_geometry(geometry, "causal_softmax_attention workspace");
    const std::size_t planned =
        workspace_capacity_bytes(geometry, cache_storage, envelope, batch_size, min_width, max_width);
    if (envelope.invariant_segment_keys == 0) { return planned; }
    // One planned workspace serves the calls of both schedules: a model's draft layers keep the
    // tuned splits over the same envelope.
    CausalAttentionExecutionEnvelope tuned = envelope;
    tuned.invariant_segment_keys           = 0;
    return std::max(planned, workspace_capacity_bytes(geometry, cache_storage, tuned, batch_size,
                                                      min_width, max_width));
}

void causal_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                              float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, cudaStream_t stream, const Tensor* gate,
                              Tensor* partial) {
    constexpr const char* op = "causal_softmax_attention";
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       geometry, envelope, scale, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("causal_softmax_attention: k/v must be BF16");
    }
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    const std::int32_t kv_heads = geometry.kv_heads;
    require_shape(k, kHeadDim, kv_heads, width, batch, op, "k");
    require_shape(v, kHeadDim, kv_heads, width, batch, op, "v");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    if (gate != nullptr) {
        require_shape(*gate, kHeadDim, static_cast<std::int32_t>(q.ne[1]), width, batch, op,
                      "gate");
        require_contiguous_nonnull(*gate, op, "gate");
        if (gate->dtype != DType::BF16) {
            throw std::invalid_argument("causal_softmax_attention: gate must be BF16");
        }
    }
    float* partial_out = nullptr;
    if (partial != nullptr) {
        if (gate != nullptr || partial->dtype != DType::FP32 || !partial->is_contiguous() ||
            partial->data == nullptr ||
            static_cast<std::size_t>(partial->numel()) !=
                causal_attention_partial_elements(geometry.query_heads, width * batch)) {
            throw std::invalid_argument("causal_softmax_attention: invalid partial output");
        }
        partial_out = static_cast<float*>(partial->data);
    }
    // A position-split rank holds only some of each window's keys: its output is a partial.
    if (cache.page_stride < 1 || cache.page_stride > kCausalAttentionMaximumMergeRanks ||
        cache.page_residue < 0 || cache.page_residue >= cache.page_stride ||
        (cache.page_stride > 1 && partial_out == nullptr)) {
        throw std::invalid_argument(
            "causal_softmax_attention: a position-split cache needs a valid rank and a partial");
    }

    if (kv_storage_sealed(cache.storage)) {
        if (partial_out != nullptr) {
            throw std::invalid_argument(
                "causal_softmax_attention: a sealed KV cache does not take position-split "
                "attention");
        }
        sealed::AttentionTerms terms;
        if (gate != nullptr) { terms.gate = {.data = gate->data, .type = sealed::RowType::Bf16}; }
        sealed::attention(&q, k, v, positions, valid_columns, kv_table_rows, geometry, scale, cache,
                          envelope, workspace, &out, terms, stream);
        return;
    }

    const bool packed = cache.storage == KvCacheStorage::Bf16Packed;
    if (packed && cache.page_stride != 1) {
        throw std::invalid_argument(
            "causal_softmax_attention: a bf16p KV cache does not take position-split attention");
    }

    auto scope = workspace.scope();
    const detail::CausalAttentionRoute route =
        detail::causal_attention_resolve_route(q.ne[1], width, batch, cache.storage, envelope);
    // A bf16p cache's small-T kernels read packed rows only: the call's rows are appended first.
    if (packed && route != detail::CausalAttentionRoute::Prompt) {
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                             stream);
    }
    if (route == detail::CausalAttentionRoute::ChunkedSmallT) {
        const bool fusable = kv_cache_is_int8_family(cache.storage);
        const bool gated   = launch_chunked_small_t(
            q, k, v, positions, valid_columns, kv_table_rows, scale, cache, envelope, workspace,
            out, stream, (gate != nullptr && fusable) ? gate->data : nullptr, partial_out);
        if (gate != nullptr && !gated) { sigmoid_mul(*gate, out, stream); }
        return;
    }
    if (route == detail::CausalAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::causal_attention_split_capacity(q.ne[1], width, cache.storage, envelope, batch);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        // Only the shared BF16/INT8-family reducer carries a gate; its epilogue rounds exactly as
        // the standalone multiply does, whatever the key/value coding (int8, rk8v4, rk4v4,
        // rk4v4-e8, rk2v4-e8). The FP8, NVFP4 and K8V4 storages reach their own reduce kernels, so
        // they take the standalone multiply like the routes that cannot fold it at all; every
        // caller still sees one contract.
        const bool fusable = cache.storage == KvCacheStorage::BFloat16 || packed ||
                             kv_cache_is_int8_family(cache.storage);
        detail::causal_attention_small_t_launch(
            q, k, v, positions, valid_columns, kv_table_rows, scale, cache, envelope, 0, width,
            partial.acc, partial.m, partial.l, out, stream,
            (gate != nullptr && fusable) ? gate->data : nullptr, partial_out);
        if (gate != nullptr && !fusable) { sigmoid_mul(*gate, out, stream); }
        return;
    }
    // A position-split rank's prompt: the rows it holds appended, then its keys' partial output
    // (sm70/prompt.h), every storage on one route.
    if (partial_out != nullptr) {
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                             stream);
        if (current_device_pascal()) {
            detail::causal_attention_prompt_sm60_partial_launch(
                q, positions, valid_columns, kv_table_rows, scale, cache, partial_out, stream);
        } else {
            detail::causal_attention_prompt_partial_launch(
                q, positions, valid_columns, kv_table_rows, scale, cache, partial_out, stream);
        }
        return;
    }
#if defined(NINFER_SM120_NVFP4)
    if (prompt_nvfp4_fast(cache.storage, envelope, batch)) {
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                             stream);
        detail::causal_attention_prompt_nvfp4_fast_launch(
            q, positions, valid_columns.data == nullptr ? nullptr : &valid_columns,
            &kv_table_rows, scale, cache, envelope.max_visible_keys, workspace, out, stream);
        if (gate != nullptr) { sigmoid_mul(*gate, out, stream); }
        return;
    }
#endif
    if (detail::causal_attention_prompt_sm60_applies(cache.storage, batch)) {
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                             stream);
        detail::causal_attention_prompt_sm60_launch(q, positions, valid_columns, kv_table_rows,
                                                    scale, cache, out, stream);
        if (gate != nullptr) { sigmoid_mul(*gate, out, stream); }
        return;
    }
    if (detail::causal_attention_prompt_sm70_applies(cache.storage, batch)) {
        detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                             stream);
        detail::causal_attention_prompt_sm70_launch(q, positions, valid_columns, kv_table_rows,
                                                    scale, cache, out, stream);
        if (gate != nullptr) { sigmoid_mul(*gate, out, stream); }
        return;
    }
    detail::causal_attention_prompt_launch(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                           cache, envelope.max_visible_keys, workspace, out,
                                           envelope.fast_prompt_kernel, stream);
    if (gate != nullptr) { sigmoid_mul(*gate, out, stream); }
}

void causal_softmax_attention_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                                     const Tensor& valid_columns, const Tensor& kv_table_rows,
                                     AttentionHeadGeometry geometry, PagedKVBatchLayerView cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "causal_softmax_attention_append";
    require_causal_geometry(geometry, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("causal_softmax_attention_append: k/v must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument("causal_softmax_attention_append: batch metadata must be I32");
    }
    const std::int32_t width    = k.ne[2];
    const std::int32_t batch    = k.ne[3];
    const std::int32_t kv_heads = geometry.kv_heads;
    if (!batch_rows_admitted(width, batch) || (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument("causal_softmax_attention_append: unsupported B/W domain");
    }
    require_shape(k, kHeadDim, kv_heads, width, batch, op, "k");
    require_shape(v, kHeadDim, kv_heads, width, batch, op, "v");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument("causal_softmax_attention_append: invalid KV cache heads");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kCausalAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        (!masked && envelope.max_visible_keys < static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(
            "causal_softmax_attention_append: invalid execution envelope or table");
    }
    if (cache.page_stride < 1 || cache.page_stride > kCausalAttentionMaximumMergeRanks ||
        cache.page_residue < 0 || cache.page_residue >= cache.page_stride ||
        (cache.storage == KvCacheStorage::Bf16Packed && cache.page_stride != 1)) {
        throw std::invalid_argument("causal_softmax_attention_append: invalid position split");
    }
    // Every prompt route of causal_softmax_attention appends with this launch before it attends.
    if (detail::causal_attention_resolve_route(geometry.query_heads, width, batch, cache.storage,
                                               envelope) != detail::CausalAttentionRoute::Prompt) {
        throw std::invalid_argument(
            "causal_softmax_attention_append: the call does not take the prompt route");
    }
    if (kv_storage_sealed(cache.storage)) {
        sealed::attention(nullptr, k, v, positions, valid_columns, kv_table_rows, geometry,
                          kExpectedScale, cache, envelope, workspace, nullptr, {}, stream);
        return;
    }
    detail::kv_cache_append_batch_launch(k, v, positions, valid_columns, kv_table_rows, cache,
                                         stream);
}

void causal_softmax_attention_cached(const Tensor& q, const Tensor& positions,
                                     AttentionHeadGeometry geometry, float scale,
                                     const PagedKVLayerView& cache,
                                     CausalAttentionExecutionEnvelope envelope,
                                     WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "causal_softmax_attention_cached";
    validate_attention_tensors(q, positions, out, geometry, cache, envelope, scale, op);
    if (cache.page_stride != 1) {
        throw std::invalid_argument(
            "causal_softmax_attention_cached: a position-split cache takes the batched form");
    }
    if (kv_storage_sealed(cache.storage)) {
        throw std::invalid_argument(
            "causal_softmax_attention_cached: a sealed KV cache stores the rows it attends with");
    }

    auto scope = workspace.scope();
    const detail::CausalAttentionRoute route =
        detail::causal_attention_resolve_route(q.ne[1], q.ne[2], 1, cache.storage, envelope);
    if (route == detail::CausalAttentionRoute::ChunkedSmallT) {
        launch_cached_chunked_small_t(q, positions, scale, cache, envelope, workspace, out, stream);
        return;
    }
    if (route == detail::CausalAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::causal_attention_split_capacity(q.ne[1], q.ne[2], cache.storage, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], q.ne[2], splits, 1);
        detail::causal_attention_cached_small_t_launch(
            q, positions, scale, cache, envelope, partial.acc, partial.m, partial.l, out, stream);
        return;
    }
#if defined(NINFER_SM120_NVFP4)
    if (prompt_nvfp4_fast(cache.storage, envelope, 1)) {
        detail::causal_attention_prompt_nvfp4_fast_launch(
            q, positions, nullptr, nullptr, scale, single_row_paged_kv_batch_view(cache),
            envelope.max_visible_keys, workspace, out, stream);
        return;
    }
#endif
    if (detail::causal_attention_prompt_sm60_applies(cache.storage, 1)) {
        detail::causal_attention_prompt_sm60_launch(q, positions, scale, cache, out, stream);
        return;
    }
    if (detail::causal_attention_prompt_sm70_applies(cache.storage, 1)) {
        detail::causal_attention_prompt_sm70_launch(q, positions, scale, cache, out, stream);
        return;
    }
    detail::causal_attention_prompt_attention_launch(q, positions, scale, cache,
                                                     envelope.max_visible_keys, workspace, out,
                                                     envelope.fast_prompt_kernel, stream);
}

} // namespace ninfer::ops
