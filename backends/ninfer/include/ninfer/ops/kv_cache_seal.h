#pragma once

#include "core/sealed_kv.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops {

// The attention that reads a cache: it fixes the order of the value bytes in edge and sealed pages.
enum class SealedKVReader : std::uint8_t {
    EveryPage,      // causal_softmax_attention
    SelectedBlocks, // sparse_softmax_attention; head dimension 256
};

// One complete page of one layer: its rows in the edge store and its bytes in the pool, each the
// first KV head's.
struct SealedKVPage {
    const std::uint8_t* key_edges   = nullptr;
    const std::uint8_t* value_edges = nullptr;
    std::uint8_t* key_page          = nullptr;
    std::uint8_t* value_page        = nullptr;
};

/**
 * Seal pages whose 64 rows lie in an edge store (docs/maintainer/sealed-kv.md).
 *
 * For each entry and KV head h the Op reads the edge pages at key_edges and value_edges plus
 * h * 4 * sealed_kv_edge_page_bytes(head_dim) and writes the sealed pages at key_page and
 * value_page plus h times the page's bytes, 64 * sealed_kv_row_bytes(bits, head_dim). With x the
 * rows an edge page decodes to, a page stores for each block of 16 rows
 *
 *   mean[d]       = sum_t x[t, d] / 16
 *   mean_scale    = BF16(max_d |mean[d]| / 7)
 *   mean_code[d]  = clamp(RNE(mean[d] / mean_scale), -8, 7)
 *
 * and for each row the residual r[d] = x[d] - mean_scale * mean_code[d], its scale
 * BF16(rms(r) * step), and the symbols of the trellis code that minimize the squared error of
 * r / scale over each chain of 64 values, tail-biting through one free pass (ops/kv_cache/sealed/
 * format.h). The stored bytes follow from the edge bytes alone, so sealing a page again writes the
 * same ones. Head dimension 256 or 128; the pages of one call do not overlap. `reader` is the
 * attention that reads the cache.
 */
void kv_cache_seal(std::span<const SealedKVPage> pages, KvCacheStorage storage,
                   std::int32_t head_dim, std::int32_t kv_heads, cudaStream_t stream,
                   SealedKVReader reader = SealedKVReader::EveryPage);

} // namespace ninfer::ops
