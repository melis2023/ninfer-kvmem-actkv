// ninfer::ops::sealed - launch plans, workspace and dispatch of attention over a sealed KV cache.
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"

#include "ninfer/ops/sigmoid_mul.h"

#include "core/layout.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/math.h"
#include "ops/kv_cache/sealed/launch.h"
#include "ops/softmax_attention/dense/sealed/launch.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::ops::sealed {
namespace {

constexpr std::int32_t kFallbackMultiprocessors = 82;
constexpr std::int32_t kTileRows                = 64; // the most rows of a small CTA
constexpr std::int32_t kPromptRowBlock          = 128;
constexpr std::int32_t kPromptMaximumSplits     = 8;

std::int32_t group_of(AttentionHeadGeometry geometry) {
    return geometry.query_heads / geometry.kv_heads;
}

// Warps a small kernel keeps resident on an SM (small.cu's launch bounds).
constexpr std::int32_t kSmallResidentWarps = 8;

SmallPlan small_plan(AttentionHeadGeometry geometry, std::int32_t width, std::int32_t batch,
                     CausalAttentionExecutionEnvelope envelope) {
    const std::int32_t group = group_of(geometry);
    SmallPlan plan;
    plan.column_tiles        = div_up(width, std::max(1, kTileRows / group));
    plan.tile_width          = div_up(width, plan.column_tiles);
    plan.row_tiles           = div_up(plan.tile_width * group, 16);
    plan.max_positions       = static_cast<std::int32_t>(envelope.max_visible_keys);
    const std::int32_t pages = div_up(plan.max_positions, kPageRows);
    if (envelope.invariant_segment_keys != 0) {
        plan.fixed_runs = true;
        plan.split_pages =
            std::max(1, static_cast<std::int32_t>(envelope.invariant_segment_keys) / kPageRows);
        plan.splits = div_up(pages, plan.split_pages);
        return plan;
    }
    // One wave of CTAs: a page more a CTA costs less than a second wave's start.
    const std::int32_t ctas = detail::current_device_multiprocessors(kFallbackMultiprocessors) *
                              std::max(1, kSmallResidentWarps / plan.row_tiles);
    const std::int32_t rows = geometry.kv_heads * batch * plan.column_tiles;
    plan.splits             = std::clamp(ctas / rows, 1, std::min(pages, 512));
    return plan;
}

struct SmallWorkspace {
    Queries queries;
    Partials partials;
};

template <class Allocator>
Queries allocate_queries(Allocator& workspace, std::int64_t tiles, std::int32_t head_dim) {
    const auto rows = static_cast<std::size_t>(tiles) * 16;
    Queries queries;
    queries.codes  = static_cast<std::uint8_t*>(workspace.alloc_bytes(rows * head_dim).data);
    queries.scales = static_cast<float*>(workspace.alloc_bytes(rows * sizeof(float)).data);
    queries.sums =
        static_cast<std::int32_t*>(workspace.alloc_bytes(rows * sizeof(std::int32_t)).data);
    return queries;
}

template <class Allocator>
Partials allocate_partials(Allocator& workspace, std::int64_t rows, std::int32_t head_dim) {
    Partials partials;
    partials.sums = static_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(rows) * head_dim * sizeof(float)).data);
    partials.stats = static_cast<float4*>(
        workspace.alloc_bytes(static_cast<std::size_t>(rows) * sizeof(float4)).data);
    return partials;
}

template <class Allocator>
SmallWorkspace allocate_small(Allocator& workspace, AttentionHeadGeometry geometry,
                              const SmallPlan& plan, std::int32_t batch) {
    const std::int64_t tiles =
        static_cast<std::int64_t>(batch) * plan.column_tiles * geometry.kv_heads;
    SmallWorkspace out;
    out.queries  = allocate_queries(workspace, tiles * plan.row_tiles, geometry.head_dim);
    out.partials = allocate_partials(
        workspace, tiles * plan.splits * plan.tile_width * group_of(geometry), geometry.head_dim);
    return out;
}

// A chunk whose blocks leave SMs idle divides each block's pages.
std::int32_t prompt_splits(AttentionHeadGeometry geometry, std::int32_t width,
                           CausalAttentionExecutionEnvelope envelope) {
    const std::int32_t blocks = div_up(width, kPromptRowBlock) * geometry.query_heads;
    const std::int32_t pages =
        div_up(static_cast<std::int32_t>(envelope.max_visible_keys), kPageRows);
    return std::clamp(detail::current_device_multiprocessors(kFallbackMultiprocessors) / blocks, 1,
                      std::min(kPromptMaximumSplits, pages));
}

struct PromptWorkspace {
    PromptPlan plan;
    Queries queries;
    Partials partials;
};

template <class Allocator>
EdgeArea allocate_window(Allocator& workspace, AttentionHeadGeometry geometry, std::int32_t width) {
    EdgeArea area;
    area.pages      = sealed_kv_window_pages(width);
    area.heads      = geometry.kv_heads;
    area.slot_bytes = static_cast<std::int64_t>(sealed_kv_edge_page_bytes(geometry.head_dim)) *
                      area.pages * area.heads;
    area.data = static_cast<std::uint8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(area.slot_bytes)).data);
    return area;
}

template <class Allocator>
PromptWorkspace allocate_prompt(Allocator& workspace, AttentionHeadGeometry geometry,
                                std::int32_t width, CausalAttentionExecutionEnvelope envelope,
                                bool attends) {
    PromptWorkspace out;
    out.plan.key_window   = allocate_window(workspace, geometry, width);
    out.plan.value_window = allocate_window(workspace, geometry, width);
    if (!attends) { return out; }
    out.plan.splits = prompt_splits(geometry, width, envelope);
    out.queries     = allocate_queries(
        workspace, static_cast<std::int64_t>(prompt_row_tiles(width)) * geometry.query_heads,
        geometry.head_dim);
    if (out.plan.splits > 1) {
        out.partials = allocate_partials(
            workspace, static_cast<std::int64_t>(width) * geometry.query_heads * out.plan.splits,
            geometry.head_dim);
    }
    return out;
}

Rows rows_of(const Tensor* tensor) {
    if (tensor == nullptr) { return {}; }
    switch (tensor->dtype) {
    case DType::BF16:
        return {tensor->data, RowType::Bf16};
    case DType::FP16:
        return {tensor->data, RowType::F16};
    case DType::FP32:
        return {tensor->data, RowType::Fp32};
    default:
        throw std::invalid_argument("sealed KV: rows are BF16, F16 or FP32");
    }
}

EdgeArea edge_area(std::uint8_t* data, const SealedKVEdges& edges, std::int32_t kv_heads) {
    if (data == nullptr) { throw std::invalid_argument("sealed KV: the cache has no edge store"); }
    return {.data       = data,
            .pages      = kSealedKVEdgePages,
            .heads      = kv_heads,
            .slot_bytes = edges.slot_bytes};
}

// The kernels that store and seal a cache's rows.
void load_store(std::int32_t head_dim, Format format) {
    load_small_store(head_dim);
    load_prompt_store(head_dim, format);
    load_seal(head_dim, format);
}

} // namespace

bool attention_supported(AttentionHeadGeometry geometry) {
    return (geometry.head_dim == 256 || geometry.head_dim == 128) && geometry.kv_heads > 0 &&
           geometry.query_heads % geometry.kv_heads == 0 && group_of(geometry) <= kTileRows;
}

bool prompt_width(std::int32_t width) { return width > kSealedKVStoreColumns; }

std::size_t attention_workspace_bytes(AttentionHeadGeometry geometry, KvCacheStorage storage,
                                      CausalAttentionExecutionEnvelope envelope, std::int32_t batch,
                                      std::int32_t min_width, std::int32_t max_width) {
    if (!attention_supported(geometry) || !kv_storage_sealed(storage)) {
        throw std::invalid_argument("sealed KV: unsupported attention geometry");
    }
    std::size_t most = 0;
    for (std::int32_t width = min_width; width <= max_width; ++width) {
        WorkspaceLayoutBuilder layout;
        if (prompt_width(width)) {
            (void)allocate_prompt(layout, geometry, width, envelope, true);
        } else {
            (void)allocate_small(layout, geometry, small_plan(geometry, width, batch, envelope),
                                 batch);
        }
        most = std::max(most, layout.peak_bytes(1));
    }
    return most;
}

void attention(const Tensor* q, const Tensor& k, const Tensor& v, const Tensor& positions,
               const Tensor& valid_columns, const Tensor& table_rows,
               AttentionHeadGeometry geometry, float scale, const PagedKVBatchLayerView& cache,
               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor* out,
               const AttentionTerms& terms, cudaStream_t stream) {
    if (!attention_supported(geometry) || !kv_storage_sealed(cache.storage) ||
        cache.page_stride != 1) {
        throw std::invalid_argument("sealed KV: unsupported attention call");
    }
    const std::int32_t width = k.ne[2], batch = k.ne[3];
    Call call;
    call.head_dim      = geometry.head_dim;
    call.kv_heads      = geometry.kv_heads;
    call.q_heads       = geometry.query_heads;
    call.width         = width;
    call.batch         = batch;
    call.format        = format_of(cache.storage);
    call.positions     = static_cast<const std::int32_t*>(positions.data);
    call.valid_columns = static_cast<const std::int32_t*>(valid_columns.data);
    call.key_pages     = static_cast<std::uint8_t*>(cache.k_pages.data);
    call.value_pages   = static_cast<std::uint8_t*>(cache.v_pages.data);
    call.tables        = static_cast<const std::int32_t*>(cache.block_tables.data);
    call.table_rows    = static_cast<const std::int32_t*>(table_rows.data);
    call.table_stride  = cache.block_tables.ne[0];
    call.key_store     = edge_area(cache.edges.keys, cache.edges, geometry.kv_heads);
    call.value_store   = edge_area(cache.edges.values, cache.edges, geometry.kv_heads);
    call.slots         = cache.edges.slots;
    call.slot          = cache.edges.slot;
    call.sinks         = terms.sinks;
    call.sink_stride   = terms.sink_stride;
    call.bias          = terms.bias;
    call.gate          = terms.gate;
    call.stream        = stream;

    const bool attends = out != nullptr;
    const Rows queries = rows_of(attends ? q : nullptr), keys = rows_of(&k), values = rows_of(&v);
    auto scope = workspace.scope();
    if (!prompt_width(width)) {
        const SmallPlan plan = small_plan(geometry, width, batch, envelope);
        if (attends) {
            const SmallWorkspace transient = allocate_small(workspace, geometry, plan, batch);
            launch_small_prepare(call, plan, queries, keys, values, scale, transient.queries);
            launch_small_partial(call, plan, transient.queries, transient.partials);
            launch_small_reduce(call, plan, transient.partials, out->data);
        } else {
            launch_small_prepare(call, plan, queries, keys, values, scale, {});
        }
        for (const SealedKVTap& tap : cache.edges.taps) {
            // The ring holds every page that the tap's window needs.
            if (call.slots != nullptr) {
                throw std::invalid_argument("sealed KV: a tapped call takes a host slot");
            }
            launch_store_copy(call, call.slot, tap.slot);
        }
        return;
    }
    if (batch != 1) { throw std::invalid_argument("sealed KV: a prompt call runs one sequence"); }
    PromptWorkspace transient = allocate_prompt(workspace, geometry, width, envelope, attends);
    transient.plan.transient  = cache.edges.transient;
    launch_prompt_prepare(call, transient.plan, queries, keys, values, scale,
                          attends ? &transient.queries : nullptr);
    launch_prompt_seal(call, transient.plan);
    for (const SealedKVTap& tap : cache.edges.taps) {
        launch_prompt_tap(call, transient.plan, tap.frontier, tap.slot);
    }
    if (!attends) { return; }
    launch_prompt_attention(call, transient.plan, transient.queries, transient.partials, out->data);
    if (transient.plan.splits > 1) {
        launch_prompt_merge(call, transient.plan, transient.partials, out->data);
    }
    if (terms.gate.data != nullptr && terms.gate.type != RowType::Fp32) {
        sigmoid_mul(Tensor(const_cast<void*>(terms.gate.data), DType::BF16,
                           {out->ne[0], out->ne[1], out->ne[2], out->ne[3]}),
                    *out, stream);
    }
}

void store_selected(const Tensor& k, const Tensor& v, const Tensor& positions,
                    const PagedKVLayerView& cache, cudaStream_t stream) {
    if (!kv_storage_sealed(cache.storage) || cache.head_dim != 256 || cache.page_stride != 1 ||
        cache.edges.slots != nullptr || k.ne[2] > cache.block_table.ne[0] * kPageRows) {
        throw std::invalid_argument("sealed KV: unsupported append");
    }
    Call call;
    call.head_dim    = cache.head_dim;
    call.kv_heads    = cache.num_kv_heads;
    call.width       = k.ne[2];
    call.format      = format_of(cache.storage, ValueOrder::Runs);
    call.positions   = static_cast<const std::int32_t*>(positions.data);
    call.key_pages   = static_cast<std::uint8_t*>(cache.k_pages.data);
    call.value_pages = static_cast<std::uint8_t*>(cache.v_pages.data);
    call.tables      = static_cast<const std::int32_t*>(cache.block_table.data);
    call.key_store   = edge_area(cache.edges.keys, cache.edges, cache.num_kv_heads);
    call.value_store = edge_area(cache.edges.values, cache.edges, cache.num_kv_heads);
    call.slot        = cache.edges.slot;
    call.stream      = stream;
    const Rows keys = rows_of(&k), values = rows_of(&v);
    if (!prompt_width(call.width)) {
        launch_small_prepare(call, {}, {}, keys, values, 0.0F, {});
        for (const SealedKVTap& tap : cache.edges.taps) {
            launch_store_copy(call, call.slot, tap.slot);
        }
        return;
    }
    if (cache.edges.key_window == nullptr || cache.edges.value_window == nullptr) {
        throw std::invalid_argument("sealed KV: a prompt append needs its window");
    }
    PromptPlan plan;
    plan.key_window        = {.data       = cache.edges.key_window,
                              .pages      = sealed_kv_window_pages(call.width),
                              .heads      = call.kv_heads,
                              .slot_bytes = 0};
    plan.value_window      = plan.key_window;
    plan.value_window.data = cache.edges.value_window;
    plan.transient         = cache.edges.transient;
    launch_prompt_prepare(call, plan, {}, keys, values, 0.0F, nullptr);
    launch_prompt_seal(call, plan);
    for (const SealedKVTap& tap : cache.edges.taps) {
        launch_prompt_tap(call, plan, tap.frontier, tap.slot);
    }
}

void load_selected(std::int32_t head_dim, KvCacheStorage storage) {
    load_store(head_dim, format_of(storage, ValueOrder::Runs));
}

void load_modules(AttentionHeadGeometry geometry, KvCacheStorage storage, bool biased) {
    if (!attention_supported(geometry) || !kv_storage_sealed(storage)) {
        throw std::invalid_argument("sealed KV: unsupported attention geometry");
    }
    const Format format = format_of(storage);
    load_store(geometry.head_dim, format);
    load_small(geometry.head_dim, format, biased);
    load_prompt(geometry.head_dim, format, biased);
}

std::int32_t prompt_aligned_chunk(AttentionHeadGeometry geometry, std::int32_t requested) {
    const std::int32_t sms = detail::current_device_multiprocessors(0);
    if (requested < 2 * kPromptRowBlock || sms <= 0) { return requested; }
    const auto filled = [&](std::int32_t chunk) {
        const std::int64_t ctas =
            static_cast<std::int64_t>(div_up(chunk, kPromptRowBlock)) * geometry.query_heads;
        return static_cast<double>(ctas) /
               static_cast<double>((ctas + sms - 1) / sms * static_cast<std::int64_t>(sms));
    };
    std::int32_t best = requested;
    double most       = filled(requested);
    for (std::int32_t chunk =
             std::max(kPromptRowBlock, requested / 2 / kPromptRowBlock * kPromptRowBlock);
         chunk <= requested + 2 * kPromptRowBlock; chunk += kPromptRowBlock) {
        const double share = filled(chunk);
        const bool nearer  = std::abs(chunk - requested) < std::abs(best - requested);
        if (share > most + 1e-9 || (share > most - 1e-9 && nearer)) {
            best = chunk;
            most = share;
        }
    }
    return best;
}

} // namespace ninfer::ops::sealed
