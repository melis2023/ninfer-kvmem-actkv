#include "models/sealed_sequences.h"

#include "core/paged_kv_view.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/softmax_attention_envelope.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ninfer::models {
namespace {

int role_bits(KvCacheStorage storage, bool values) {
    switch (storage) {
    case KvCacheStorage::SealedK4V4:
        return 4;
    case KvCacheStorage::SealedK4V2:
        return values ? 2 : 4;
    case KvCacheStorage::SealedK2V2:
        return 2;
    default:
        throw std::invalid_argument("SealedSequences: not a sealed KV storage");
    }
}

ops::CausalAttentionExecutionEnvelope envelope_of(std::int32_t pages) {
    ops::CausalAttentionExecutionEnvelope envelope{};
    envelope.min_visible_keys = 1;
    envelope.max_visible_keys = static_cast<std::uint32_t>(pages) * kPagedKVPageSize;
    return envelope;
}

} // namespace

SealedSequences::SealedSequences(KvCacheStorage storage, ops::AttentionHeadGeometry geometry,
                                 std::int32_t sequences, std::int32_t positions, bool biased,
                                 SealedPagePool pool)
    : storage_(storage), geometry_(geometry), sequences_(sequences),
      pages_((positions + kPagedKVPageSize - 1) / kPagedKVPageSize), pool_(std::move(pool)) {
    if (!kv_storage_sealed(storage) || !ops::sealed::attention_supported(geometry) ||
        sequences <= 0 || positions <= 0) {
        throw std::invalid_argument("SealedSequences: unsupported cache");
    }
    if (pool_.table == nullptr) {
        std::vector<std::int32_t> pages(static_cast<std::size_t>(sequences) *
                                        static_cast<std::size_t>(pages_));
        std::iota(pages.begin(), pages.end(), 0);
        identity_ = DeviceBuffer(pages.size() * sizeof(std::int32_t));
        identity_.copy_from_host(pages.data(), identity_.bytes);
        pool_ = {.table = static_cast<const std::int32_t*>(identity_.p),
                 .pages = sequences * pages_,
                 .find  = [own = static_cast<std::uint32_t>(pages_)](std::uint32_t sequence,
                                                                    std::uint32_t page) {
                     return sequence * own + page;
                 }};
    }
    ops::sealed::load_modules(geometry, storage, biased);
}

std::size_t SealedSequences::position_bytes(KvCacheStorage storage,
                                            ops::AttentionHeadGeometry geometry, bool values) {
    return static_cast<std::size_t>(
               sealed_kv_row_bytes(role_bits(storage, values), geometry.head_dim)) *
           static_cast<std::size_t>(geometry.kv_heads);
}

std::size_t SealedSequences::edge_bytes(ops::AttentionHeadGeometry geometry) {
    return 2 * static_cast<std::size_t>(
                   sealed_kv_edge_role_bytes(geometry.head_dim, geometry.kv_heads));
}

std::size_t SealedSequences::workspace_bytes(std::int32_t batch, std::int32_t width) const {
    return ops::sealed::attention_workspace_bytes(geometry_, storage_, envelope_of(pages_), batch,
                                                  1, width);
}

void SealedSequences::attend(const Layer& layer, const Call& call, WorkspaceArena& workspace,
                             cudaStream_t stream) const {
    PagedKVBatchLayerView cache;
    const auto role = [&](std::uint8_t* pages, bool values) {
        return Tensor(pages, DType::U8,
                      {sealed_kv_row_bytes(role_bits(storage_, values), geometry_.head_dim),
                       kPagedKVPageSize, geometry_.kv_heads, pool_.pages});
    };
    cache.k_pages = role(layer.keys, false);
    cache.v_pages = role(layer.values, true);
    cache.block_tables =
        Tensor(const_cast<std::int32_t*>(pool_.table), DType::I32, {pages_, sequences_});
    cache.storage          = storage_;
    cache.edges.keys       = layer.edges;
    cache.edges.values     = layer.edges + edge_bytes() / 2;
    cache.edges.slot_bytes = static_cast<std::int64_t>(edge_bytes());
    cache.edges.slots      = call.sequences;
    cache.edges.transient  = call.branch;
    Tensor out(call.out, DType::BF16,
               {geometry_.head_dim, geometry_.query_heads, call.width, call.batch});
    ops::sealed::attention(
        &call.queries, call.keys, call.values,
        Tensor(const_cast<std::int32_t*>(call.positions), DType::I32, {call.width, call.batch}),
        Tensor{}, Tensor(const_cast<std::int32_t*>(call.sequences), DType::I32, {call.batch}),
        geometry_, call.scale, cache, envelope_of(pages_), workspace,
        call.out == nullptr ? nullptr : &out, call.terms, stream);
}

void SealedSequences::seal(std::span<const Layer> layers, std::uint32_t sequence,
                           std::uint32_t first, std::uint32_t end, cudaStream_t stream) const {
    std::vector<ops::SealedKVPage> pages;
    const std::size_t edges = edge_bytes();
    for (std::uint32_t page = std::max(1U, first / kPagedKVPageSize); page < end / kPagedKVPageSize;
         ++page) {
        const std::size_t edge =
            static_cast<std::size_t>(sealed_kv_edge_index(static_cast<int>(page))) *
            static_cast<std::size_t>(sealed_kv_edge_page_bytes(geometry_.head_dim));
        const std::size_t held = pool_.find(sequence, page);
        const auto place       = [&](std::uint8_t* base, bool values) {
            return base + held * kPagedKVPageSize * position_bytes(values);
        };
        for (const Layer& layer : layers) {
            const std::uint8_t* slot = layer.edges + sequence * edges + edge;
            pages.push_back({.key_edges   = slot,
                             .value_edges = slot + edges / 2,
                             .key_page    = place(layer.keys, false),
                             .value_page  = place(layer.values, true)});
        }
    }
    if (!pages.empty()) {
        ops::kv_cache_seal(pages, storage_, geometry_.head_dim, geometry_.kv_heads, stream);
    }
}

} // namespace ninfer::models
