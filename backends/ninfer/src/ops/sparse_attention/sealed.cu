// ninfer::ops::sealed - the sparse attention of Qwen3.8-Flash-Next and Qwen4 over a sealed KV cache
// (contract in include/ninfer/ops/sparse_attention.h, formats in docs/maintainer/sealed-kv.md).
//
// A query's list, at most 512 selected blocks of four positions and its own incomplete one, passes
// the query heads of one KV head in tiles of sixteen runs, each by one warp: the runs of sealed
// pages first, then those of edge pages, which are the sequence's first page and the one to two
// before the query. A tile is a page to the products of dense attention (row_tile.cuh); the runs'
// code words go from the pool through registers into them. Up to eight queries spread their tiles
// over nine CTAs and a second launch merges the warps' partial softmaxes; in wider calls one CTA of
// four warps takes a query and KV head whole.
//
// Mistral 5 reads up to 2048 single positions a query: its list holds their blocks, each with a mask
// of the rows read, and no own block apart; a tile's rows outside the masks score nothing.
#include "ops/sparse_attention/sealed.h"

#include "core/arena.h"
#include "core/device_launch.h"
#include "core/layout.h"
#include "ops/common/device_limits.h"
#include "ops/common/load_kernel.h"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/dense/sealed/prepare.cuh"
#include "ops/softmax_attention/dense/sealed/reduce.cuh"
#include "ops/softmax_attention/dense/sealed/row_tile.cuh"
#include "ops/sparse_attention/sealed_runs.cuh"

#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::sealed {
namespace {

constexpr int D           = kRunDim;
constexpr int kPageBlocks = kPageRows / 4; // selected blocks a page, the runs of a tile
constexpr int kWarps      = 4;
constexpr int kThreads    = kWarps * 32;
// 513 runs in two kinds of tiles take at most 33, a few more than the warps of the split CTAs; 2048
// take up to 130, four times as many.
constexpr int kSplits = 9;

// The query's list: blocks [0, sink) of the sequence's first page, [sink, window) of sealed pages,
// [window, count) of later edge pages, then its own incomplete block, if `own`.
struct List {
    const int* blocks;
    const std::uint8_t* masks; // null: every row of a block
    int sink;
    int window;
    int count;
    int position;
    bool own;

    __device__ __forceinline__ int own_rows() const { return own ? (position + 1) & 3 : 0; }

    __device__ __forceinline__ int sealed_runs() const { return window - sink; }

    __device__ __forceinline__ int edge_runs() const {
        return sink + count - window + (own_rows() != 0 ? 1 : 0);
    }

    // The entry of the list's edge run `j`; `count` for the own block.
    __device__ __forceinline__ int edge_entry(int j) const {
        const int at = j < sink ? j : window + j - sink;
        return at < count ? at : count;
    }

    // The block of the list's edge run `j`.
    __device__ __forceinline__ int edge_block(int j) const {
        const int at = edge_entry(j);
        return at < count ? blocks[at] : (position + 1) >> 2;
    }

    // The rows of a tile that its runs' masks read, bit 4 r + j for row j of run r: lane r < 16
    // holds entry `entry` of run r (`count` for the own block).
    __device__ __forceinline__ std::uint64_t visible(int entry, int lane) const {
        if (masks == nullptr) { return ~std::uint64_t{0}; }
        const unsigned own_mask = lane < 16 && entry < count ? masks[entry] & 15U : 15U;
        std::uint64_t rows      = 0;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            rows |= static_cast<std::uint64_t>(__shfl_sync(0xffffffffu, own_mask, r)) << (4 * r);
        }
        return rows;
    }
};

// The caches of a split call's queries, or a wider call's one.
template <bool Split>
struct Caches {
    SparseCache of[Split ? kSparseSplitTokens : 1];
};

template <int Sets, int KeyBits, int ValueBits, bool Split>
__global__ void __launch_bounds__(kThreads, resident_ctas_bound(kThreads, 2))
    sparse_runs_kernel(SparseCall call, Caches<Split> caches, Partials partials,
                       __nv_bfloat16* __restrict__ out) {
    constexpr int kRows = 8 * Sets;
    __shared__ __align__(16) std::uint8_t query_bytes[16 * D];
    __shared__ float query_scale[16];
    __shared__ int query_sum[16];
    __shared__ int below[2][kWarps];
    __shared__ SparseCache held;
    __shared__ float merged[Split ? 1 : kRows][Split ? 1 : D];
    __shared__ float stats[Split ? 1 : kWarps][3][16];

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int t          = static_cast<int>(blockIdx.x);
    const int head       = static_cast<int>(blockIdx.y) / call.head_groups;
    const int head_group = static_cast<int>(blockIdx.y) % call.head_groups;
    const int q_heads    = call.kv_heads * call.head_groups * call.group;
    // The call's query row of the CTA's first.
    const int group_row = ((t * call.kv_heads + head) * call.head_groups + head_group) * call.group;

    List list;
    list.position = *caches.of[Split ? t : 0].first + (Split ? caches.of[t].offset : t);
    // A pointer of the query's cache. A split call reads it from shared memory at each tile, so
    // that the registers hold the tile's work; a wider call's is a kernel parameter.
    if (Split && threadIdx.x == 0) { held = caches.of[t]; }
    const auto cache = [&]<class T>(T* SparseCache::* pointer) -> T* {
        if constexpr (Split) {
            return *const_cast<T* const volatile*>(&(held.*pointer));
        } else {
            return caches.of[0].*pointer;
        }
    };
    list.count            = call.counts[t];
    list.blocks           = call.selected + static_cast<std::int64_t>(t) * call.stride;
    list.masks = call.masks ? call.masks + static_cast<std::int64_t>(t) * call.stride : nullptr;
    list.own   = call.own;
    const int window_page = sealed_kv_window_page(list.position);
    {
        int sink = 0, window = 0;
        for (int i = static_cast<int>(threadIdx.x); i < list.count; i += kThreads) {
            const int block = list.blocks[i];
            sink += block < kPageBlocks ? 1 : 0;
            window += block < window_page * kPageBlocks ? 1 : 0;
        }
        sink   = warp_sum(sink);
        window = warp_sum(window);
        if (lane == 0) {
            below[0][warp] = sink;
            below[1][warp] = window;
        }
    }
    for (int row = warp; row < 16; row += kWarps) {
        if (row < call.group) {
            store_query_row<D>(Rows{call.q, RowType::Bf16}, group_row + row,
                               Queries{query_bytes, query_scale, query_sum}, 0, row, call.scale,
                               lane);
        } else if (lane == 0) {
            query_scale[row] = 0.0F;
            query_sum[row]   = 0;
        }
    }
    __syncthreads();
    list.sink   = below[0][0] + below[0][1] + below[0][2] + below[0][3];
    list.window = below[1][0] + below[1][1] + below[1][2] + below[1][3];

    RowTile<D, Sets> rows;
    rows.clear();
    bool used[Sets];
#pragma unroll
    for (int r = 0; r < Sets; ++r) {
        const int row       = (lane >> 2) + 8 * r;
        used[r]             = row < call.group;
        rows.query_scale[r] = query_scale[row];
        rows.query_sum[r]   = query_sum[row];
    }
    const QueryTile<D, false> query{SharedBytes{smem_addr(query_bytes)}};
    const int none[Sets]  = {};
    const int sealed_runs = list.sealed_runs(), edge_runs = list.edge_runs();
    const int sealed_tiles = (sealed_runs + kPageBlocks - 1) / kPageBlocks;
    const int tiles        = sealed_tiles + (edge_runs + kPageBlocks - 1) / kPageBlocks;
    const int step         = Split ? kSplits * kWarps : kWarps;
    for (int i = (Split ? static_cast<int>(blockIdx.z) * kWarps : 0) + warp; i < tiles; i += step) {
        const bool coded = i < sealed_tiles;
        const int first  = (coded ? i : i - sealed_tiles) * kPageBlocks;
        const int runs   = min(kPageBlocks, (coded ? sealed_runs : edge_runs) - first);
        // The last edge run may be the query's own, of fewer rows.
        const bool own = !coded && list.own_rows() != 0 && first + runs == edge_runs;
        const int live = own ? 4 * (runs - 1) + list.own_rows() : 4 * runs;
        int last[Sets];
#pragma unroll
        for (int r = 0; r < Sets; ++r) { last[r] = used[r] ? live - 1 : -1; }
        // Places past the list repeat its last run, whose rows there are hidden.
        int run[kBlocks];
        if (coded) {
            const std::int32_t* const table = cache(&SparseCache::table);
            const std::uint64_t visible =
                list.visible(list.sink + first + min(lane & 15, runs - 1), lane);
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                run[b] = list.blocks[list.sink + first + min(4 * b + (lane & 3), runs - 1)];
            }
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                run[b] = (table[run[b] >> 4] * call.kv_heads + head) * kPageBlocks +
                         (run[b] & (kPageBlocks - 1));
            }
            CodedRuns<KeyBits, ValueBits> page;
            page.key_pages   = cache(&SparseCache::key_pages);
            page.value_pages = cache(&SparseCache::value_pages);
            page.runs.set(run, lane);
            rows.visit(page, query, page, 8, last, lane, NoBias{}, 0, none, visible);
        } else {
            const std::uint64_t visible =
                list.visible(list.edge_entry(first + min(lane & 15, runs - 1)), lane);
            const int window_first = sealed_kv_window_page(*cache(&SparseCache::first));
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                const int block = list.edge_block(first + min(4 * b + (lane & 3), runs - 1));
                const int page  = block >> 4;
                const bool far  = page != 0 && call.key_window != nullptr;
                const int place = far ? head * call.window_pages + page - window_first
                                      : head * kSealedKVEdgePages + sealed_kv_edge_index(page);
                run[b] = place * kPageBlocks + (block & (kPageBlocks - 1)) + (far ? kWindowRun : 0);
            }
            EdgeRuns page{cache(&SparseCache::key_store),
                          cache(&SparseCache::value_store),
                          call.key_window,
                          call.value_window,
                          {}};
            page.runs.set(run, lane);
            rows.visit(page, query, page, 2 * div_up(live, kBlockRows), last, lane, NoBias{}, 0,
                       none, visible);
        }
    }
    rows.finish();

    if constexpr (Split) {
        const std::int64_t base =
            static_cast<std::int64_t>(static_cast<int>(blockIdx.z) * kWarps + warp) * call.tokens *
                q_heads +
            group_row + (lane >> 2);
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            if (!used[r]) { continue; }
            if ((lane & 3) == 0) {
                partials.stats[base + 8 * r] =
                    make_float4(rows.maximum[r], rows.mass[r], rows.offset[r], 0.0F);
            }
            if (rows.mass[r] <= 0.0F) { continue; }
            float* to = partials.sums + (base + 8 * r) * D;
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                *reinterpret_cast<float2*>(to + 8 * n + 2 * (lane & 3)) =
                    make_float2(rows.sum[n][0][r], rows.sum[n][1][r]);
            }
        }
    } else {
        // The warps' sums meet under the row's largest score, one warp after the other.
        if ((lane & 3) == 0) {
#pragma unroll
            for (int r = 0; r < Sets; ++r) {
                stats[warp][0][(lane >> 2) + 8 * r] =
                    rows.mass[r] > 0.0F ? rows.maximum[r] : -CUDART_INF_F;
                stats[warp][1][(lane >> 2) + 8 * r] = rows.mass[r];
                stats[warp][2][(lane >> 2) + 8 * r] = rows.offset[r];
            }
        }
        __syncthreads();
        float share[Sets];
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            const int row = (lane >> 2) + 8 * r;
            float top     = -CUDART_INF_F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { top = fmaxf(top, stats[w][0][row]); }
            float mass = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float own = stats[w][0][row];
                const float x   = own > -CUDART_INF_F ? exp2_approx(own - top) : 0.0F;
                if (w == warp) { share[r] = x; }
                mass += x * stats[w][1][row];
            }
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                rows.sum[n][0][r] = share[r] * (rows.sum[n][0][r] - rows.offset[r]);
                rows.sum[n][1][r] = share[r] * (rows.sum[n][1][r] - rows.offset[r]);
            }
            rows.maximum[r] = top;
            rows.mass[r]    = mass;
            rows.offset[r]  = 0.0F;
        }
        for (int turn = kWarps - 1; turn >= 0; --turn) {
            if (turn == warp) {
#pragma unroll
                for (int r = 0; r < Sets; ++r) {
                    auto* const to = reinterpret_cast<float2*>(merged[(lane >> 2) + 8 * r]);
#pragma unroll
                    for (int n = 0; n < D / 8; ++n) {
                        float2& cell = to[4 * n + (lane & 3)];
                        if (turn != kWarps - 1) {
                            const float2 x = cell;
                            rows.sum[n][0][r] += x.x;
                            rows.sum[n][1][r] += x.y;
                        }
                        if (turn != 0) { cell = make_float2(rows.sum[n][0][r], rows.sum[n][1][r]); }
                    }
                }
            }
            __syncthreads();
        }
        if (warp != 0) { return; }
        float sinks[Sets];
#pragma unroll
        for (int r = 0; r < Sets; ++r) { sinks[r] = -CUDART_INF_F; }
        rows.normalize(lane, sinks);
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            if (!used[r]) { continue; }
            __nv_bfloat16* to = out +
                                static_cast<std::int64_t>(group_row + (lane >> 2) + 8 * r) * D +
                                2 * (lane & 3);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                *reinterpret_cast<__nv_bfloat162*>(to + 8 * n) =
                    __floats2bfloat162_rn(rows.sum[n][0][r], rows.sum[n][1][r]);
            }
        }
    }
}

__global__ void __launch_bounds__(kReduceWarps * 32)
    sparse_merge_kernel(Partials partials, int rows, const __nv_bfloat16* gate,
                        __nv_bfloat16* __restrict__ out) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    reduce_row<D>(partials, row, rows, kSplits * kWarps, -CUDART_INF_F,
                  GateRow{gate == nullptr ? nullptr : gate + row * D, nullptr}, out + row * D);
}

template <class Allocator>
Partials allocate(Allocator& workspace, std::int32_t q_heads, std::int32_t tokens) {
    const auto rows = static_cast<std::size_t>(q_heads) * tokens * kSplits * kWarps;
    Partials partials;
    partials.sums  = static_cast<float*>(workspace.alloc_bytes(rows * D * sizeof(float)).data);
    partials.stats = static_cast<float4*>(workspace.alloc_bytes(rows * sizeof(float4)).data);
    return partials;
}

// Calls body<Sets, KeyBits, ValueBits, Split>(). One row set would do for a group of at most eight
// heads, and does in narrow calls; in wide ones the compiler moves its sums in and out of
// registers, and the kernel of two sets takes half the time (RTX 3090).
template <class Body>
void with_call(Format format, int group, bool split, Body&& body) {
    with_format(format, [&]<int KeyBits, int ValueBits>() {
        if (!split) {
            body.template operator()<2, KeyBits, ValueBits, false>();
        } else if (group <= 8) {
            body.template operator()<1, KeyBits, ValueBits, true>();
        } else {
            body.template operator()<2, KeyBits, ValueBits, true>();
        }
    });
}

} // namespace

std::size_t sparse_attention_workspace_bytes(std::int32_t q_heads, std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate(layout, q_heads, std::min(tokens, kSparseSplitTokens));
    return layout.peak_bytes(1);
}

void sparse_attention(const SparseCall& call, std::span<const SparseCache> caches,
                      WorkspaceArena& workspace, __nv_bfloat16* out, const AttentionGate& gate,
                      cudaStream_t stream) {
    if (call.group < 1 || call.group > 16 || call.head_groups < 1 ||
        (call.head_groups > 1 && call.group != 16) || call.stride < 1 ||
        call.stride > kSparseMostEntries || call.format.order != ValueOrder::Runs) {
        throw std::invalid_argument("sealed KV: unsupported sparse attention call");
    }
    const bool split = call.tokens <= kSparseSplitTokens;
    if (caches.size() != 1 && (!split || std::cmp_not_equal(caches.size(), call.tokens))) {
        throw std::invalid_argument("sealed KV: one cache, or one a query of a narrow call");
    }
    auto scope        = workspace.scope();
    Partials partials = {};
    const int q_heads = call.kv_heads * call.head_groups * call.group;
    if (split) { partials = allocate(workspace, q_heads, call.tokens); }
    with_call(
        call.format, call.group, split, [&]<int Sets, int KeyBits, int ValueBits, bool Split>() {
            Caches<Split> own;
            for (int t = 0; t < (Split ? call.tokens : 1); ++t) {
                own.of[t] = caches[caches.size() == 1 ? 0 : static_cast<std::size_t>(t)];
                if (caches.size() == 1) { own.of[t].offset += t; }
            }
            sparse_runs_kernel<Sets, KeyBits, ValueBits, Split>
                <<<dim3(call.tokens, call.kv_heads * call.head_groups, Split ? kSplits : 1),
                   kThreads, 0, stream>>>(call, own, partials, out);
        });
    CUDA_CHECK(cudaGetLastError());
    if (!split) { return; }
    if (gate.ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, gate.ready)); }
    const int rows = call.tokens * q_heads;
    sparse_merge_kernel<<<rows, kReduceWarps * 32, 0, stream>>>(
        partials, rows, static_cast<const __nv_bfloat16*>(gate.data), out);
    CUDA_CHECK(cudaGetLastError());
}

void load_sparse(KvCacheStorage storage) {
    const Format format = format_of(storage, ValueOrder::Runs);
    load_kernel(sparse_merge_kernel);
    const auto load = [&](int group, bool split) {
        with_call(format, group, split, [&]<int Sets, int KeyBits, int ValueBits, bool Split>() {
            load_kernel(sparse_runs_kernel<Sets, KeyBits, ValueBits, Split>);
        });
    };
    load(8, true);
    load(16, true);
    load(16, false);
}

} // namespace ninfer::ops::sealed
