#pragma once

// The kernels of attention over a sealed KV cache as the host launcher (sealed_attention.cpp) calls
// them: plain pointers and counts (docs/maintainer/sealed-kv.md).

#include "ops/kv_cache/sealed/format.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sealed {

// A caller's contiguous rows of head_dim values.
enum class RowType : std::uint8_t { Bf16, F16, Fp32 };

struct Rows {
    const void* data = nullptr;
    RowType type     = RowType::Bf16;
};

// One role's edge pages: [page bytes][pages a head][KV heads], a slot's `slot_bytes` after the
// slot's before it.
struct EdgeArea {
    std::uint8_t* data      = nullptr;
    std::int32_t pages      = 0;
    std::int32_t heads      = 0;
    std::int64_t slot_bytes = 0;
};

// A relative-position bias: a score gains r . table[d] at a distance d below `extent`, r the 16
// FP32 features of the row's query head. Head dimension 128 alone.
struct Bias {
    const float* rows   = nullptr; // [16, query heads, width, batch]
    const float* table  = nullptr; // [16, extent]
    std::int32_t extent = 0;       // 0: none
};

// Rows whose sigmoid multiplies the output's: BF16 ones shaped as the output, on its BF16 values,
// or FP32 ones `stride` values from a column to the next, before the output is rounded.
struct Gate {
    const void* data    = nullptr;
    RowType type        = RowType::Bf16;
    std::int64_t stride = 0;
};

// One call: B rows of `width` columns over one layer's cache. Columns hold sequential positions.
struct Call {
    std::int32_t head_dim = 0;
    std::int32_t kv_heads = 0;
    std::int32_t q_heads  = 0;
    std::int32_t width    = 0;
    std::int32_t batch    = 1;
    Format format{};
    const std::int32_t* positions     = nullptr; // [width, batch]
    const std::int32_t* valid_columns = nullptr; // [batch] or null: every column is live
    // The pool: the sealed pages' planes, and each row's line of the block tables.
    std::uint8_t* key_pages        = nullptr;
    std::uint8_t* value_pages      = nullptr;
    const std::int32_t* tables     = nullptr;
    const std::int32_t* table_rows = nullptr; // null: the first line
    std::int32_t table_stride      = 0;
    // The edge store and each row's slot of it: slots[b], or `slot` without the device array.
    EdgeArea key_store{};
    EdgeArea value_store{};
    const std::int32_t* slots = nullptr;
    std::int32_t slot         = 0;
    // Null, or each query head's logit of a softmax entry whose value is zero, `sink_stride` values
    // from a column to the next.
    const float* sinks       = nullptr;
    std::int64_t sink_stride = 0;
    Bias bias{};
    Gate gate{};
    cudaStream_t stream = nullptr;
};

// The call's rotated INT8 queries in 16-row tiles of A fragments, 16 * D bytes a tile, with each
// row's scale (a score's unit in log2) and code sum.
struct Queries {
    std::uint8_t* codes = nullptr;
    float* scales       = nullptr;
    std::int32_t* sums  = nullptr;
};

// ---- Calls of at most kSealedKVStoreColumns columns --------------------------------------------

// Tiles of columns: a launch runs the call's columns in tiles of `tile_width`, each tile's rows
// (columns x query heads a KV head) in `row_tiles` 16-row tiles, one warp each, and its pages in at
// most `splits` runs.
struct SmallPlan {
    std::int32_t tile_width    = 1;
    std::int32_t column_tiles  = 1;
    std::int32_t row_tiles     = 1;
    std::int32_t splits        = 1;
    std::int32_t split_pages   = 1; // the fewest pages of a run, or its exact count
    bool fixed_runs            = false;
    std::int32_t max_positions = 0; // no page at or past it is read
};

struct Partials {
    float* sums   = nullptr; // [D][rows of a column tile][KV heads][splits][column tiles, batch]
    float4* stats = nullptr; // {maximum, mass, offset, 0} of each of those rows
};

// Without `q` the rows enter the store alone.
void launch_small_prepare(const Call& call, const SmallPlan& plan, const Rows& q, const Rows& k,
                          const Rows& v, float scale, const Queries& queries);
void launch_small_partial(const Call& call, const SmallPlan& plan, const Queries& queries,
                          const Partials& partials);
void launch_small_reduce(const Call& call, const SmallPlan& plan, const Partials& partials,
                         void* out);
// Loads the kernels that store a small call's rows, and those of its attention, with a relative
// bias if `biased`, which would otherwise load at their first launch.
void load_small_store(std::int32_t head_dim);
void load_small(std::int32_t head_dim, Format format, bool biased);
// Copies one slot of the layer's edge store over another.
void launch_store_copy(const Call& call, std::int32_t source, std::int32_t destination);

// ---- Wider calls: one sequence's prompt chunk --------------------------------------------------

// The 16-row tiles of sequential positions, aligned to 16, that hold the chunk's columns.
[[nodiscard]] __host__ __device__ constexpr std::int32_t prompt_row_tiles(std::int32_t width) {
    return width / 16 + 2;
}

struct PromptPlan {
    EdgeArea key_window{};
    EdgeArea value_window{};
    std::int32_t splits = 1;
    bool transient      = false; // the store's window keeps the rows it has
};

// Fills the window: the store's pages the chunk's first rows read, then the chunk's own rows, which
// also enter the store (the sink, and the last pages a later call reads). With `queries` the
// chunk's queries as well.
void launch_prompt_prepare(const Call& call, const PromptPlan& plan, const Rows& q, const Rows& k,
                           const Rows& v, float scale, const Queries* queries);
// Seals the pages the chunk completes from the window into the pool.
void launch_prompt_seal(const Call& call, const PromptPlan& plan);
// Copies what a sequence stopped at `frontier` reads from the window and the store's sink into
// `slot` of the store.
void launch_prompt_tap(const Call& call, const PromptPlan& plan, std::int32_t frontier,
                       std::int32_t slot);
// An FP32 gate multiplies in these kernels; a BF16 one is the caller's to apply.
void launch_prompt_attention(const Call& call, const PromptPlan& plan, const Queries& queries,
                             const Partials& partials, void* out);
void launch_prompt_merge(const Call& call, const PromptPlan& plan, const Partials& partials,
                         void* out);
void load_prompt_store(std::int32_t head_dim, Format format);
void load_prompt(std::int32_t head_dim, Format format, bool biased);

} // namespace ninfer::ops::sealed
