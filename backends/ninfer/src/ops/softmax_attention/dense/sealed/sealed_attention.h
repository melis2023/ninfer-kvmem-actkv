#pragma once

// Attention over a sealed KV cache (docs/maintainer/sealed-kv.md), host code: the launch plans and
// the workspace of a call. causal_softmax_attention routes sealed storages here; a family whose
// head dimension is 128 calls it directly.

#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/softmax_attention_envelope.h"
#include "ops/softmax_attention/dense/sealed/launch.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sealed {

// Head dimension 256 or 128, at most 64 query heads a KV head.
[[nodiscard]] bool attention_supported(AttentionHeadGeometry geometry);

// A call of up to 64 columns a row runs the small kernels, a wider one of a single row the prompt
// kernels.
[[nodiscard]] bool prompt_width(std::int32_t width);

// The most transient bytes of any call of `batch` rows of min_width to max_width columns.
[[nodiscard]] std::size_t attention_workspace_bytes(AttentionHeadGeometry geometry,
                                                    KvCacheStorage storage,
                                                    CausalAttentionExecutionEnvelope envelope,
                                                    std::int32_t batch, std::int32_t min_width,
                                                    std::int32_t max_width);

// What a family's attention has beside its queries, keys and values (launch.h).
struct AttentionTerms {
    Gate gate{};
    const float* sinks       = nullptr; // device
    std::int64_t sink_stride = 0;
    Bias bias{};
};

// Writes the rows into the edge store and, in a prompt call, seals the pages they complete, then
// attends: q [D, Hq, W, B], k and v [D, Hkv, W, B], each BF16, F16 or FP32, out BF16 shaped as q;
// positions I32 [W, B] and sequential in a row; valid_columns I32 [B] or empty; table_rows I32 [B].
// A call with `out` null writes the cache alone.
void attention(const Tensor* q, const Tensor& k, const Tensor& v, const Tensor& positions,
               const Tensor& valid_columns, const Tensor& table_rows,
               AttentionHeadGeometry geometry, float scale, const PagedKVBatchLayerView& cache,
               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor* out,
               const AttentionTerms& terms, cudaStream_t stream);

// kv_cache_append to a sealed cache that sparse attention reads: the rows enter the edge store and,
// past kSealedKVStoreColumns columns, the chunk's window, from which the pages they complete are
// sealed. k and v [D, Hkv, T], positions I32 [T].
void store_selected(const Tensor& k, const Tensor& v, const Tensor& positions,
                    const PagedKVLayerView& cache, cudaStream_t stream);
// Loads its kernels and those of kv_cache_seal.
void load_selected(std::int32_t head_dim, KvCacheStorage storage);

// Loads the kernels of a cache's calls (with a relative bias if `biased`) and of kv_cache_seal: a
// kernel that loads at its first launch waits for the device, behind a graph that may itself wait
// for the host.
void load_modules(AttentionHeadGeometry geometry, KvCacheStorage storage, bool biased = false);

// The prompt chunk near `requested` whose row blocks leave the fewest SMs idle in the last wave.
[[nodiscard]] std::int32_t prompt_aligned_chunk(AttentionHeadGeometry geometry,
                                                std::int32_t requested);

} // namespace ninfer::ops::sealed
