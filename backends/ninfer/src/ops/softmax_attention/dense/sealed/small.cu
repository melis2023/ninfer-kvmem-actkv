// ninfer::ops::sealed - attention of at most 64 columns a row over a sealed cache: the rows' entry
// into the edge store, the key-split partials and their reduction
// (docs/maintainer/sealed-kv.md).
#include "ops/softmax_attention/dense/sealed/launch.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/device_limits.h"
#include "ops/common/load_kernel.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/dense/sealed/prepare.cuh"
#include "ops/softmax_attention/dense/sealed/reduce.cuh"
#include "ops/softmax_attention/dense/sealed/row_tile.cuh"

#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sealed {

namespace {

// The pages a column tile's splits divide, and how many splits run: both follow from the tile's
// first position and its physical width, so masked columns move no boundary.
struct Runs {
    int pages;
    int splits;
};

__device__ __forceinline__ Runs tile_runs(const SmallPlan& plan, int first_position) {
    const int end   = min(first_position + plan.tile_width, plan.max_positions);
    const int pages = div_up(max(end, 1), kPageRows);
    return {pages, min(plan.splits, div_up(pages, plan.split_pages))};
}

__device__ __forceinline__ int run_begin(const SmallPlan& plan, Runs runs, int split) {
    if (plan.fixed_runs) { return min(runs.pages, split * plan.split_pages); }
    return static_cast<int>(static_cast<std::int64_t>(runs.pages) * split / runs.splits);
}

template <int D>
__global__ void __launch_bounds__(128)
    small_prepare_kernel(Call call, SmallPlan plan, Rows q, Rows k, Rows v, float scale,
                         Queries queries) {
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int rows      = 2 * call.kv_heads + (q.data == nullptr ? 0 : call.q_heads); // a column's
    const int index     = static_cast<int>(blockIdx.x * 4 + (threadIdx.x >> 5));
    const int column_at = index / rows, item = index - column_at * rows;
    if (column_at >= call.width * call.batch) { return; }
    const int batch = column_at / call.width, column = column_at - batch * call.width;
    if (item >= 2 * call.kv_heads) {
        const int head  = item - 2 * call.kv_heads;
        const int group = call.q_heads / call.kv_heads;
        const int tile  = column / plan.tile_width;
        const int row   = (column - tile * plan.tile_width) * group + head % group;
        const std::int64_t at =
            (static_cast<std::int64_t>(batch * plan.column_tiles + tile) * call.kv_heads +
             head / group) *
                plan.row_tiles +
            (row >> 4);
        store_query_row<D>(q, static_cast<std::int64_t>(column_at) * call.q_heads + head, queries,
                           at, row & 15, scale, lane);
        return;
    }
    if (column >= live_columns(call, batch)) { return; }
    const bool value    = item >= call.kv_heads;
    const int head      = value ? item - call.kv_heads : item;
    const int position  = call.positions[column_at];
    const EdgeArea area = value ? call.value_store : call.key_store;
    store_edge_row<D>(value ? v : k, static_cast<std::int64_t>(column_at) * call.kv_heads + head,
                      value, call.format.order, position & (kPageRows - 1),
                      edge_page(area, D, edge_slot(call, batch), head,
                                sealed_kv_edge_index(position / kPageRows)),
                      nullptr, lane);
}

// A warp of sixteen rows takes 255 registers a lane, so an SM holds eight.
constexpr int small_resident(int tiles) { return std::max(1, 8 / tiles); }

template <int D, int KeyBits, int ValueBits, int Tiles, bool Biased>
__global__ void __launch_bounds__(Tiles * 32,
                                  resident_ctas_bound(Tiles * 32, small_resident(Tiles)))
    small_partial_kernel(Call call, SmallPlan plan, Queries queries, Partials partials) {
    constexpr int Sets = 2;
    using Relay        = RelayedPage<D, KeyBits, ValueBits, Tiles>;
    __shared__ __align__(16) std::uint8_t query_bytes[Tiles * 16 * D];
    __shared__ __align__(16) std::uint8_t relay[Tiles == 1 ? 16 : Relay::RelayBytes];
    using Relative = std::conditional_t<Biased, RelativeBias<float>, NoBias>;
    __shared__ float products[Biased ? Tiles * 16 * RelativeBias<float>::Distances : 1];
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int head  = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z) / plan.column_tiles;
    const int tile  = static_cast<int>(blockIdx.z) - batch * plan.column_tiles;
    const int group = call.q_heads / call.kv_heads;

    const int column = tile * plan.tile_width;
    const int live   = min(plan.tile_width, live_columns(call, batch) - column);
    if (live <= 0) { return; }
    const int base  = call.positions[static_cast<std::int64_t>(batch) * call.width + column];
    const Runs runs = tile_runs(plan, base);
    if (split >= runs.splits) { return; }

    RowTile<D, Sets> rows;
    rows.clear();
    int position[Sets];
    const std::int64_t query_tile =
        (static_cast<std::int64_t>(blockIdx.z) * call.kv_heads + head) * plan.row_tiles + warp;
#pragma unroll
    for (int r = 0; r < Sets; ++r) {
        const int row       = (lane >> 2) + 8 * r;
        const int token     = (warp * 16 + row) / group;
        position[r]         = token < live ? base + token : -1;
        rows.query_scale[r] = queries.scales[query_tile * 16 + row];
        rows.query_sum[r]   = queries.sums[query_tile * 16 + row];
    }
    const GlobalBytes query_source{queries.codes + query_tile * 16 * D};
    std::uint8_t* const own = query_bytes + warp * 16 * D;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        *reinterpret_cast<uint4*>(own + i * 512 + lane * 16) =
            query_source.load<uint4>(i * 512 + lane * 16);
    }
    __syncwarp();
    const QueryTile<D, false> query{SharedBytes{smem_addr(own)}};
    Relative bias;
    if constexpr (Biased) {
        const std::int64_t tile_column = static_cast<std::int64_t>(batch) * call.width + column;
        bias.load(call, base + warp * 16 / group,
                  products + warp * 16 * RelativeBias<float>::Distances, lane, [&](int i) {
                      const int row = warp * 16 + i, token = row / group;
                      return token < live ? call.bias.rows + ((tile_column + token) * call.q_heads +
                                                              head * group + row % group) *
                                                                 RelativeBias<float>::Features
                                          : nullptr;
                  });
    }

    const std::int32_t* table = block_table(call, batch);
    const int slot            = edge_slot(call, batch);
    // The block's warps visit the same pages, whichever of their rows see them.
    const int last         = base + live - 1;
    const int first_window = sealed_kv_window_page(base), last_window = sealed_kv_window_page(last);
    const int begin   = run_begin(plan, runs, split);
    const int end     = run_begin(plan, runs, split + 1);
    using KeyLayout   = SealedPage<KeyBits>;
    using ValueLayout = SealedPage<ValueBits>;
    int turn          = 0;
    for (int page = begin; page < end; ++page) {
        int seen[Sets];
        if (page >= 1 && page < last_window) {
            const std::int64_t at = static_cast<std::int64_t>(table[page]) * call.kv_heads + head;
            const GlobalBytes keys{call.key_pages + at * KeyLayout::bytes(D)};
            const GlobalBytes values{call.value_pages + at * ValueLayout::bytes(D)};
#pragma unroll
            for (int r = 0; r < Sets; ++r) {
                seen[r] =
                    position[r] >= 0 && page < sealed_kv_window_page(position[r]) ? kPageRows : -1;
            }
            const PageMeta<D, true, GlobalBytes> meta{{keys.data + KeyLayout::codes(D)},
                                                      {values.data + ValueLayout::codes(D)}};
            if constexpr (Tiles == 1) {
                const CodedPage<D, KeyBits, ValueBits, GlobalBytes> coded{keys, values};
                rows.visit(coded, query, meta, 8, seen, lane, bias, page, position);
            } else {
                const Relay coded{keys, values, relay, &turn, warp};
                rows.visit(coded, query, meta, 8, seen, lane, bias, page, position);
            }
        }
        if ((page == 0 || page >= first_window) && page * kPageRows <= last) {
            const int at = sealed_kv_edge_index(page);
            const GlobalBytes keys{edge_page(call.key_store, D, slot, head, at)};
            const GlobalBytes values{edge_page(call.value_store, D, slot, head, at)};
            const DecodedPage<D, GlobalBytes, kByteFlip> decoded{keys, values};
#pragma unroll
            for (int r = 0; r < Sets; ++r) {
                const bool reads =
                    position[r] >= 0 && (page == 0 || page >= sealed_kv_window_page(position[r]));
                seen[r] = reads ? position[r] - page * kPageRows : -1;
            }
            const int visible = min(kPageRows, last - page * kPageRows + 1);
            const PageMeta<D, false, GlobalBytes> meta{{keys.data + kPageRows * D},
                                                       {values.data + kPageRows * D}};
            rows.visit(decoded, query, meta, 2 * div_up(visible, kBlockRows), seen, lane, bias,
                       page, position);
        }
    }
    rows.finish();

    const int tile_rows = plan.tile_width * group;
    const std::int64_t base_row =
        ((static_cast<std::int64_t>(blockIdx.z) * plan.splits + split) * call.kv_heads + head) *
            tile_rows +
        warp * 16 + (lane >> 2);
#pragma unroll
    for (int r = 0; r < Sets; ++r) {
        if (position[r] < 0) { continue; }
        float* out = partials.sums + (base_row + 8 * r) * D;
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            *reinterpret_cast<float2*>(out + 8 * n + 2 * (lane & 3)) =
                make_float2(rows.sum[n][0][r], rows.sum[n][1][r]);
        }
        if ((lane & 3) == 0) {
            partials.stats[base_row + 8 * r] =
                make_float4(rows.maximum[r], rows.mass[r], rows.offset[r], 0.0F);
        }
    }
}

template <int D>
__global__ void __launch_bounds__(kReduceWarps * 32)
    small_reduce_kernel(Call call, SmallPlan plan, Partials partials,
                        __nv_bfloat16* __restrict__ out) {
    const int q_head       = static_cast<int>(blockIdx.x);
    const int column_at    = static_cast<int>(blockIdx.y);
    const int batch        = column_at / call.width;
    const int column       = column_at - batch * call.width;
    const int group        = call.q_heads / call.kv_heads;
    const std::int64_t at  = (static_cast<std::int64_t>(column_at) * call.q_heads + q_head) * D;
    const GateRow own_gate = gate_row<D>(call, column_at, q_head);
    if (column >= live_columns(call, batch)) {
        reduce_hidden_row<D>(own_gate, out + at);
        return;
    }
    const int tile = column / plan.tile_width;
    const int base =
        call.positions[static_cast<std::int64_t>(batch) * call.width + tile * plan.tile_width];
    const int tile_rows = plan.tile_width * group;
    const std::int64_t row =
        (static_cast<std::int64_t>(batch * plan.column_tiles + tile) * plan.splits * call.kv_heads +
         q_head / group) *
            tile_rows +
        (column - tile * plan.tile_width) * group + q_head % group;
    reduce_row<D>(partials, row, static_cast<std::int64_t>(call.kv_heads) * tile_rows,
                  tile_runs(plan, base).splits, sink_score(call, column_at, q_head), own_gate,
                  out + at);
}

} // namespace

void launch_small_prepare(const Call& call, const SmallPlan& plan, const Rows& q, const Rows& k,
                          const Rows& v, float scale, const Queries& queries) {
    const int rows =
        (2 * call.kv_heads + (q.data == nullptr ? 0 : call.q_heads)) * call.width * call.batch;
    with_head_dim(call.head_dim, [&]<int D>() {
        small_prepare_kernel<D>
            <<<div_up(rows, 4), 128, 0, call.stream>>>(call, plan, q, k, v, scale, queries);
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_small_partial(const Call& call, const SmallPlan& plan, const Queries& queries,
                          const Partials& partials) {
    const dim3 grid(call.kv_heads, plan.splits, call.batch * plan.column_tiles);
    with_head_dim(call.head_dim, [&]<int D>() {
        with_format(call.format, [&]<int KeyBits, int ValueBits>() {
            const auto run = [&]<int Tiles>() {
                with_bias<D>(call.bias.extent > 0, [&]<bool Biased>() {
                    small_partial_kernel<D, KeyBits, ValueBits, Tiles, Biased>
                        <<<grid, Tiles * 32, 0, call.stream>>>(call, plan, queries, partials);
                });
            };
            switch (plan.row_tiles) {
            case 1:
                return run.template operator()<1>();
            case 2:
                return run.template operator()<2>();
            case 3:
                return run.template operator()<3>();
            case 4:
                return run.template operator()<4>();
            default:
                throw std::invalid_argument("sealed KV: too many rows in a column tile");
            }
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_small_reduce(const Call& call, const SmallPlan& plan, const Partials& partials,
                         void* out) {
    if (plan.splits > kMaximumSplits) { throw std::invalid_argument("sealed KV: too many splits"); }
    with_head_dim(call.head_dim, [&]<int D>() {
        small_reduce_kernel<D>
            <<<dim3(call.q_heads, call.width * call.batch), kReduceWarps * 32, 0, call.stream>>>(
                call, plan, partials, static_cast<__nv_bfloat16*>(out));
    });
    CUDA_CHECK(cudaGetLastError());
}

void load_small_store(std::int32_t head_dim) {
    with_head_dim(head_dim, [&]<int D>() { load_kernel(small_prepare_kernel<D>); });
}

void load_small(std::int32_t head_dim, Format format, bool biased) {
    with_head_dim(head_dim, [&]<int D>() {
        load_kernel(small_reduce_kernel<D>);
        with_format(format, [&]<int KeyBits, int ValueBits>() {
            with_bias<D>(biased, [&]<bool Biased>() {
                load_kernel(small_partial_kernel<D, KeyBits, ValueBits, 1, Biased>);
                load_kernel(small_partial_kernel<D, KeyBits, ValueBits, 2, Biased>);
                load_kernel(small_partial_kernel<D, KeyBits, ValueBits, 3, Biased>);
                load_kernel(small_partial_kernel<D, KeyBits, ValueBits, 4, Biased>);
            });
        });
    });
}

void launch_store_copy(const Call& call, std::int32_t source, std::int32_t destination) {
    const auto bytes = static_cast<std::size_t>(sealed_kv_edge_page_bytes(call.head_dim)) *
                       kSealedKVEdgePages * static_cast<std::size_t>(call.kv_heads);
    for (const EdgeArea& store : {call.key_store, call.value_store}) {
        CUDA_CHECK(cudaMemcpyAsync(store.data + store.slot_bytes * destination,
                                   store.data + store.slot_bytes * source, bytes,
                                   cudaMemcpyDeviceToDevice, call.stream));
    }
}

} // namespace ninfer::ops::sealed
