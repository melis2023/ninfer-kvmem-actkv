// ninfer::ops::sealed - attention of a prompt chunk wider than 64 columns over a sealed cache
// (docs/maintainer/sealed-kv.md): the chunk's edge window, the sealing of the pages it completes,
// and the attention, whose CTA decodes each page once for 128 rows.
#include "ops/softmax_attention/dense/sealed/launch.h"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/device_limits.h"
#include "ops/common/load_kernel.h"
#include "ops/common/math.h"
#include "ops/kv_cache/sealed/seal.cuh"
#include "ops/softmax_attention/dense/sealed/prepare.cuh"
#include "ops/softmax_attention/dense/sealed/reduce.cuh"
#include "ops/softmax_attention/dense/sealed/row_tile.cuh"

#include <math_constants.h>

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::sealed {

namespace {

__device__ __forceinline__ void copy_edge_page(const std::uint8_t* from, std::uint8_t* to,
                                               int bytes) {
    for (int at = static_cast<int>(threadIdx.x) * 16; at < bytes; at += 128 * 16) {
        *reinterpret_cast<uint4*>(to + at) = *reinterpret_cast<const uint4*>(from + at);
    }
}

// The store's pages that the chunk's first rows read or continue: the window's first two.
__global__ void __launch_bounds__(128) prompt_window_kernel(Call call, PromptPlan plan) {
    const bool values = blockIdx.y != 0;
    const int head    = static_cast<int>(blockIdx.x);
    const int first   = call.positions[0];
    const int page    = sealed_kv_window_page(first) + static_cast<int>(blockIdx.z);
    if (live_columns(call, 0) == 0 || page * kPageRows >= first) { return; }
    copy_edge_page(edge_page(values ? call.value_store : call.key_store, call.head_dim,
                             edge_slot(call, 0), head, sealed_kv_edge_index(page)),
                   edge_page(values ? plan.value_window : plan.key_window, call.head_dim, 0, head,
                             static_cast<int>(blockIdx.z)),
                   sealed_kv_edge_page_bytes(call.head_dim));
}

// The pages a sequence that stops at `frontier` reads: the sink and the window of its next row.
__global__ void __launch_bounds__(128)
    prompt_tap_kernel(Call call, PromptPlan plan, std::int32_t frontier, std::int32_t slot) {
    const bool values    = blockIdx.y != 0;
    const int head       = static_cast<int>(blockIdx.x);
    const int first      = call.positions[0];
    const EdgeArea store = values ? call.value_store : call.key_store;
    const int bytes      = sealed_kv_edge_page_bytes(call.head_dim);
    if (blockIdx.z == 0) {
        copy_edge_page(edge_page(store, call.head_dim, edge_slot(call, 0), head, 0),
                       edge_page(store, call.head_dim, slot, head, 0), bytes);
        return;
    }
    const int page = sealed_kv_window_page(frontier) + static_cast<int>(blockIdx.z) - 1;
    const int at   = page - sealed_kv_window_page(first);
    if (page * kPageRows >= frontier || at < 0) { return; }
    copy_edge_page(
        edge_page(values ? plan.value_window : plan.key_window, call.head_dim, 0, head, at),
        edge_page(store, call.head_dim, slot, head, sealed_kv_edge_index(page)), bytes);
}

template <int D, bool WithQueries>
__global__ void __launch_bounds__(128)
    prompt_prepare_kernel(Call call, PromptPlan plan, Rows q, Rows k, Rows v, float scale,
                          Queries queries) {
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int rows   = 2 * call.kv_heads + (WithQueries ? call.q_heads : 0);
    const int index  = static_cast<int>(blockIdx.x * 4 + (threadIdx.x >> 5));
    const int column = index / rows, item = index - column * rows;
    const int live = live_columns(call, 0);
    if (column >= live) { return; }
    const int first    = call.positions[0];
    const int position = first + column;
    if (item >= 2 * call.kv_heads) {
        if constexpr (WithQueries) {
            const int head = item - 2 * call.kv_heads;
            store_query_row<D>(q, static_cast<std::int64_t>(column) * call.q_heads + head, queries,
                               static_cast<std::int64_t>(head) * prompt_row_tiles(call.width) +
                                   (position >> 4) - (first >> 4),
                               position & 15, scale, lane);
        }
        return;
    }
    const bool value      = item >= call.kv_heads;
    const int head        = value ? item - call.kv_heads : item;
    const int page        = position / kPageRows;
    const int last_page   = (first + live - 1) / kPageRows;
    const EdgeArea store  = value ? call.value_store : call.key_store;
    const EdgeArea window = value ? plan.value_window : plan.key_window;
    store_edge_row<D>(
        value ? v : k, static_cast<std::int64_t>(column) * call.kv_heads + head, value,
        call.format.order, position & (kPageRows - 1),
        page >= 1 ? edge_page(window, D, 0, head, page - sealed_kv_window_page(first)) : nullptr,
        page == 0 || (!plan.transient && page > last_page - kSealedKVEdgeRing)
            ? edge_page(store, D, edge_slot(call, 0), head, sealed_kv_edge_index(page))
            : nullptr,
        lane);
}

// The page a seal block works on, or false past the pages the chunk completes.
__device__ __forceinline__ bool prompt_seal_page(const Call& call, const PromptPlan& plan,
                                                 bool values, int index, int head, int sealed_bytes,
                                                 const std::uint8_t*& source, std::uint8_t*& page) {
    const int first = call.positions[0];
    const int at    = max(1, first / kPageRows) + index;
    if ((at + 1) * kPageRows > first + live_columns(call, 0)) { return false; }
    const std::int32_t* table = block_table(call, 0);
    source = edge_page(values ? plan.value_window : plan.key_window, call.head_dim, 0, head,
                       at - sealed_kv_window_page(first));
    page   = (values ? call.value_pages : call.key_pages) +
           (static_cast<std::int64_t>(table[at]) * call.kv_heads + head) * sealed_bytes;
    return true;
}

template <int D, int Bits, bool Values, ValueOrder Order>
__global__ void __launch_bounds__(D) prompt_seal_statistics_kernel(Call call, PromptPlan plan) {
    const std::uint8_t* source;
    std::uint8_t* page;
    if (prompt_seal_page(call, plan, Values, static_cast<int>(blockIdx.y),
                         static_cast<int>(blockIdx.x), SealedPage<Bits>::bytes(D), source, page)) {
        seal_statistics<D, Bits, Values, Order>(source, page);
    }
}

template <int D, int Bits, bool Values, ValueOrder Order>
__global__ void __launch_bounds__(kLanes) prompt_seal_codes_kernel(Call call, PromptPlan plan) {
    const std::uint8_t* source;
    std::uint8_t* page;
    if (prompt_seal_page(call, plan, Values, static_cast<int>(blockIdx.y),
                         static_cast<int>(blockIdx.x), SealedPage<Bits>::bytes(D), source, page)) {
        seal_codes<D, Bits, Values, Order>(source, page, static_cast<int>(blockIdx.z) * kLanes);
    }
}

// ---- The attention -----------------------------------------------------------------------------

inline constexpr int kPromptWarps   = 8;
inline constexpr int kPromptThreads = kPromptWarps * 32;
inline constexpr int kPromptRows    = kPromptWarps * 16;

// Shared memory: a page's code words as read, then `Stages` decoded pages with the bytes past their
// codes. Without stages every warp reads and decodes the pages itself.
template <int D, int KeyBits, int ValueBits, int Stages>
struct PromptArena {
    static constexpr int KeyCodes   = SealedPage<KeyBits>::codes(D);
    static constexpr int ValueCodes = SealedPage<ValueBits>::codes(D);
    static constexpr int KeyMeta    = SealedPage<KeyBits>::meta_bytes(D);
    static constexpr int ValueMeta  = SealedPage<ValueBits>::meta_bytes(D);
    static constexpr int Decoded    = kPageRows * D;
    static constexpr int Raw        = KeyCodes + ValueCodes;
    // A stage: decoded keys, decoded values, the keys' other bytes, the values' other bytes.
    static constexpr int ValuesAt    = Decoded;
    static constexpr int KeyMetaAt   = 2 * Decoded;
    static constexpr int ValueMetaAt = KeyMetaAt + KeyMeta;
    static constexpr int Stage       = ValueMetaAt + ValueMeta;
    static constexpr int Bytes       = Stages == 0 ? 0 : Raw + Stages * Stage;
    // A biased call's products after them, in FP16 beside Turing's 64 KiB.
    using Relative = RelativeBias<std::conditional_t<Stages == 1, __half, float>>;

    static constexpr int bytes(bool biased) {
        return Bytes + (biased ? kPromptWarps * Relative::SharedBytes : 0);
    }
};

template <int Bytes>
__device__ __forceinline__ void stage_bytes(std::uint8_t* to, const std::uint8_t* from) {
#pragma unroll
    for (int base = 0; base < Bytes; base += kPromptThreads * 16) {
        const int at = base + static_cast<int>(threadIdx.x) * 16;
        if (at < Bytes) { cp_async<16, Cache::cg>(to + at, from + at); }
    }
}

// One warp's share of decoding a page's code words into a stage.
template <int D, int KeyBits, int ValueBits>
__device__ __forceinline__ void decode_share(const SharedBytes& raw_keys,
                                             const SharedBytes& raw_values, std::uint8_t* stage,
                                             int warp, int lane) {
    {
        using Code          = code_of<KeyBits>;
        constexpr int Steps = D / 32;
        constexpr int Parts = kPromptWarps / Steps; // warps a chain
        constexpr int Own   = Code::Words / Parts;
        const int chain     = warp % Steps;
        const int begin     = (warp / Steps) * Own;
        unsigned word[Code::Words];
#pragma unroll
        for (int i = 0; i < Code::Words / 4; ++i) {
            unpack(raw_keys.load<uint4>((chain * (Code::Words / 4) + i) * 512 + lane * 16),
                   reinterpret_cast<unsigned (&)[4]>(word[4 * i]));
        }
        unsigned previous = chain_wrap(word[Code::Words - 1]);
        if constexpr (Parts == 2) {
            if (begin != 0) {
                previous = word[Own - 1];
#pragma unroll
                for (int i = 0; i < Own; ++i) { word[i] = word[Own + i]; }
            }
        }
        // Step k of the page lies 256 bytes a step, two steps a 512-byte row of lanes.
        const auto put = [&](int k, unsigned b0, unsigned b1) {
            const int at                          = (k >> 1) * 512 + lane * 16 + (k & 1) * 8;
            *reinterpret_cast<uint2*>(stage + at) = make_uint2(b0, b1);
        };
#pragma unroll
        for (int i = 0; i < Own; ++i) {
            const int w = chain * Code::Words + begin + i;
            if constexpr (Code::Symbol == 1) {
                unsigned b[2];
                decode_word(Code{}, word[i], previous, b);
                put(w, b[0], b[1]);
            } else {
                unsigned b[2][2];
                decode_word(Code{}, word[i], previous, b);
                put(2 * w, b[0][0], b[1][0]);
                put(2 * w + 1, b[0][1], b[1][1]);
            }
            previous = word[i];
        }
    }
    {
        using Code          = code_of<ValueBits>;
        constexpr int Tiles = 8 / Code::Bits;
        constexpr int Rows  = D / 8 / Tiles;
        constexpr int Own   = Rows > kPromptWarps ? Rows / kPromptWarps : 1;
        if (warp * Own >= Rows) { return; }
        const int first = warp * Own;
        const auto row  = [&](int r) { return raw_values.load<uint4>(r * 512 + lane * 16); };
        unsigned previous[4];
        if (first % Code::Words == 0) {
            unpack(row(first + Code::Words - 1), previous);
#pragma unroll
            for (int h = 0; h < 4; ++h) { previous[h] = chain_wrap(previous[h]); }
        } else {
            unpack(row(first - 1), previous);
        }
        std::uint8_t* values = stage + kPageRows * D;
#pragma unroll
        for (int i = 0; i < Own; ++i) {
            unsigned word[4], b[Tiles][4];
            unpack(row(first + i), word);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                if constexpr (Code::Symbol == 1) {
                    unsigned out[2];
                    decode_word(Code{}, word[h], previous[h], out);
                    b[0][h] = out[0];
                    b[1][h] = out[1];
                } else {
                    unsigned out[2][2];
                    decode_word(Code{}, word[h], previous[h], out);
                    b[0][h] = out[0][0];
                    b[1][h] = out[1][0];
                    b[2][h] = out[0][1];
                    b[3][h] = out[1][1];
                }
                previous[h] = word[h];
            }
#pragma unroll
            for (int j = 0; j < Tiles; ++j) {
                *reinterpret_cast<uint4*>(values + ((first + i) * Tiles + j) * 512 + lane * 16) =
                    make_uint4(b[j][0], b[j][1], b[j][2], b[j][3]);
            }
        }
    }
}

// The row's gate if these kernels apply it: an FP32 one.
template <int D>
__device__ __forceinline__ GateRow exact_gate(const Call& call, int column, int q_head) {
    return call.gate.type == RowType::Fp32 ? gate_row<D>(call, column, q_head) : GateRow{};
}

template <int D, int KeyBits, int ValueBits, int Stages, bool Biased>
__global__ void __launch_bounds__(kPromptThreads)
    prompt_attention_kernel(Call call, PromptPlan plan, Queries queries, Partials partials,
                            __nv_bfloat16* __restrict__ out) {
    using Arena       = PromptArena<D, KeyBits, ValueBits, Stages>;
    using KeyLayout   = SealedPage<KeyBits>;
    using ValueLayout = SealedPage<ValueBits>;
    extern __shared__ __align__(16) std::uint8_t arena[];
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int q_head = static_cast<int>(blockIdx.y);
    const int head   = q_head / (call.q_heads / call.kv_heads);
    const int first  = call.positions[0];
    const int live   = live_columns(call, 0);
    const int last   = first + live - 1;

    // 128 consecutive positions, aligned to 128: the rows of one tile share their sealed pages.
    const int block_begin = (first / kPromptRows + static_cast<int>(blockIdx.x)) * kPromptRows;
    const int tile_begin  = block_begin + warp * 16;
    if (block_begin >= first + call.width) { return; }
    int position[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int at = tile_begin + (lane >> 2) + 8 * r;
        position[r]  = at >= first && at <= last ? at : -1;
    }
    const bool active    = tile_begin <= last && tile_begin + 15 >= first;
    const int block_low  = max(first, block_begin);
    const int block_high = min(last, block_begin + kPromptRows - 1);

    RowTile<D, 2> rows;
    rows.clear();
    if (block_high >= block_low) {
        QueryTile<D, true> query;
        const std::int64_t tile = static_cast<std::int64_t>(q_head) * prompt_row_tiles(call.width) +
                                  (active ? (tile_begin >> 4) - (first >> 4) : 0);
        query.load(GlobalBytes{queries.codes + tile * 16 * D}, lane);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rows.query_scale[r] = queries.scales[tile * 16 + (lane >> 2) + 8 * r];
            rows.query_sum[r]   = queries.sums[tile * 16 + (lane >> 2) + 8 * r];
        }

        std::conditional_t<Biased, typename Arena::Relative, NoBias> bias;
        if constexpr (Biased) {
            using Cell = std::remove_pointer_t<decltype(bias.shared)>;
            bias.load(
                call, tile_begin,
                reinterpret_cast<Cell*>(arena + Arena::Bytes + warp * Arena::Relative::SharedBytes),
                lane, [&](int i) {
                    const int at = tile_begin + i;
                    return at >= first && at <= last
                               ? call.bias.rows +
                                     (static_cast<std::int64_t>(at - first) * call.q_heads +
                                      q_head) *
                                         Arena::Relative::Features
                               : nullptr;
                });
        }

        // Visit 0 is the sink, visits 1 .. sealed the sealed pages, and the rest the edge pages.
        const int sealed       = sealed_kv_window_page(block_high) - 1;
        const int first_window = sealed_kv_window_page(block_low);
        const int visits       = 1 + sealed + max(0, block_high / kPageRows - first_window + 1);
        const int split        = static_cast<int>(blockIdx.z);
        const int begin = static_cast<int>(static_cast<std::int64_t>(visits) * split / plan.splits);
        const int end =
            static_cast<int>(static_cast<std::int64_t>(visits) * (split + 1) / plan.splits);
        const std::int32_t* table = block_table(call, 0);
        // This warp's rows span one page, so they read a page in one form.
        const int own_window = sealed_kv_window_page(tile_begin);

        struct Source {
            const std::uint8_t* keys;
            const std::uint8_t* values;
            int page;
            bool coded;
        };

        const auto locate = [&](int visit) {
            Source at;
            at.coded = visit >= 1 && visit <= sealed;
            at.page  = visit <= sealed ? visit : first_window + visit - 1 - sealed;
            if (at.coded) {
                const std::int64_t place =
                    static_cast<std::int64_t>(table[at.page]) * call.kv_heads + head;
                at.keys   = call.key_pages + place * KeyLayout::bytes(D);
                at.values = call.value_pages + place * ValueLayout::bytes(D);
            } else if (at.page == 0) {
                at.keys   = edge_page(call.key_store, D, edge_slot(call, 0), head, 0);
                at.values = edge_page(call.value_store, D, edge_slot(call, 0), head, 0);
            } else {
                const int place = at.page - sealed_kv_window_page(first);
                at.keys         = edge_page(plan.key_window, D, 0, head, place);
                at.values       = edge_page(plan.value_window, D, 0, head, place);
            }
            return at;
        };
        const auto attend = [&](const Source& at, const auto& page, const auto& meta) {
            constexpr bool Means = std::remove_cvref_t<decltype(meta)>::Means;
            const int page_begin = at.page * kPageRows;
            const bool reads =
                active && (at.coded ? at.page < own_window : at.page == 0 || at.page >= own_window);
            const int tile_last = min(last, tile_begin + 15);
            if (!reads || page_begin > tile_last) { return; }
            int seen[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                seen[r] = position[r] < 0 ? -1 : Means ? kPageRows : position[r] - page_begin;
            }
            const int visible = min(kPageRows, tile_last - page_begin + 1);
            rows.visit(page, query, meta, Means ? 8 : 2 * div_up(visible, kBlockRows), seen, lane,
                       bias, at.page, position);
        };

        if constexpr (Stages == 0) {
            for (int visit = begin; visit < end; ++visit) {
                const Source at = locate(visit);
                const GlobalBytes keys{at.keys}, values{at.values};
                if (at.coded) {
                    attend(at, CodedPage<D, KeyBits, ValueBits, GlobalBytes>{keys, values},
                           PageMeta<D, true, GlobalBytes>{{at.keys + KeyLayout::codes(D)},
                                                          {at.values + ValueLayout::codes(D)}});
                } else {
                    attend(at, DecodedPage<D, GlobalBytes, kByteFlip>{keys, values},
                           PageMeta<D, false, GlobalBytes>{{at.keys + kPageRows * D},
                                                           {at.values + kPageRows * D}});
                }
            }
        } else {
            std::uint8_t* const raw = arena;
            const auto stage_of     = [&](int visit) {
                return arena + Arena::Raw + (visit % Stages) * Arena::Stage;
            };
            // Reads a page: code words into `raw` and the rest into the stage, or an edge page
            // whole into the stage.
            const auto issue = [&](const Source& at, std::uint8_t* stage) {
                if (at.coded) {
                    stage_bytes<Arena::KeyCodes>(raw, at.keys);
                    stage_bytes<Arena::ValueCodes>(raw + Arena::KeyCodes, at.values);
                    stage_bytes<Arena::KeyMeta>(stage + Arena::KeyMetaAt,
                                                at.keys + Arena::KeyCodes);
                    stage_bytes<Arena::ValueMeta>(stage + Arena::ValueMetaAt,
                                                  at.values + Arena::ValueCodes);
                } else {
                    stage_bytes<Arena::Decoded>(stage, at.keys);
                    stage_bytes<Arena::Decoded>(stage + Arena::ValuesAt, at.values);
                    stage_bytes<kRowScaleBytes>(stage + Arena::KeyMetaAt, at.keys + Arena::Decoded);
                    stage_bytes<kRowScaleBytes>(stage + Arena::ValueMetaAt,
                                                at.values + Arena::Decoded);
                }
                cp_commit();
            };
            Source at{};
            if (begin < end) {
                at = locate(begin);
                issue(at, stage_of(begin));
            }
            for (int visit = begin; visit < end; ++visit) {
                std::uint8_t* const stage = stage_of(visit);
                cp_wait<0>();
                __syncthreads();
                if (at.coded) {
                    decode_share<D, KeyBits, ValueBits>(
                        SharedBytes{smem_addr(raw)}, SharedBytes{smem_addr(raw + Arena::KeyCodes)},
                        stage, warp, lane);
                    __syncthreads();
                }
                const Source now = at;
                if constexpr (Stages > 1) {
                    // Every warp has left the stage the next page goes to.
                    if (visit + 1 < end) {
                        at = locate(visit + 1);
                        issue(at, stage_of(visit + 1));
                    }
                }
                const SharedBytes keys{smem_addr(stage)};
                const SharedBytes values{smem_addr(stage + Arena::ValuesAt)};
                const SharedBytes key_meta{smem_addr(stage + Arena::KeyMetaAt)};
                const SharedBytes value_meta{smem_addr(stage + Arena::ValueMetaAt)};
                if (now.coded) {
                    attend(now, DecodedPage<D, SharedBytes, 0u>{keys, values},
                           PageMeta<D, true, SharedBytes>{key_meta, value_meta});
                } else {
                    attend(now, DecodedPage<D, SharedBytes, kByteFlip>{keys, values},
                           PageMeta<D, false, SharedBytes>{key_meta, value_meta});
                }
                if constexpr (Stages == 1) {
                    if (visit + 1 < end) {
                        __syncthreads();
                        at = locate(visit + 1);
                        issue(at, stage_of(visit + 1));
                    }
                }
            }
        }
    }
    rows.finish();
    if (plan.splits == 1) {
        float sinks[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sinks[r] =
                position[r] < 0 ? -CUDART_INF_F : sink_score(call, position[r] - first, q_head);
        }
        rows.normalize(lane, sinks);
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int column = tile_begin + (lane >> 2) + 8 * r - first;
        if (column < 0 || column >= call.width) { continue; }
        const std::int64_t row = static_cast<std::int64_t>(column) * call.q_heads + q_head;
        if (plan.splits == 1) {
            const bool seen    = position[r] >= 0;
            const GateRow gate = exact_gate<D>(call, column, q_head);
#pragma unroll
            for (int n = 0; n < D / 8; ++n) {
                const int d = 8 * n + 2 * (lane & 3);
                store_gated(gate, out + row * D, d, seen ? rows.sum[n][0][r] : 0.0F);
                store_gated(gate, out + row * D, d + 1, seen ? rows.sum[n][1][r] : 0.0F);
            }
            continue;
        }
        if (position[r] < 0) { continue; }
        const std::int64_t at =
            static_cast<std::int64_t>(blockIdx.z) * call.width * call.q_heads + row;
#pragma unroll
        for (int n = 0; n < D / 8; ++n) {
            *reinterpret_cast<float2*>(partials.sums + at * D + 8 * n + 2 * (lane & 3)) =
                make_float2(rows.sum[n][0][r], rows.sum[n][1][r]);
        }
        if ((lane & 3) == 0) {
            partials.stats[at] = make_float4(rows.maximum[r], rows.mass[r], rows.offset[r], 0.0F);
        }
    }
}

template <int D>
__global__ void __launch_bounds__(kReduceWarps * 32)
    prompt_merge_kernel(Call call, PromptPlan plan, Partials partials,
                        __nv_bfloat16* __restrict__ out) {
    const int column       = static_cast<int>(blockIdx.y);
    const int q_head       = static_cast<int>(blockIdx.x);
    const std::int64_t row = static_cast<std::int64_t>(column) * call.q_heads + q_head;
    const GateRow gate     = exact_gate<D>(call, column, q_head);
    if (column >= live_columns(call, 0)) {
        reduce_hidden_row<D>(gate, out + row * D);
        return;
    }
    reduce_row<D>(partials, row, static_cast<std::int64_t>(call.width) * call.q_heads, plan.splits,
                  sink_score(call, column, q_head), gate, out + row * D);
}

// Calls body<Stages>() for the device: two decoded pages where a block may hold them, one on
// Turing, none on Pascal.
template <class Body>
void with_stages(Body&& body) {
    const DeviceTier tier = current_device_tier();
    if constexpr (kBuildTuring) {
        if (tier == DeviceTier::Turing) { return body.template operator()<1>(); }
    }
    if constexpr (kBuildPascal) {
        if (tier == DeviceTier::Pascal) { return body.template operator()<0>(); }
    }
    body.template operator()<2>();
}

} // namespace

void launch_prompt_prepare(const Call& call, const PromptPlan& plan, const Rows& q, const Rows& k,
                           const Rows& v, float scale, const Queries* queries) {
    prompt_window_kernel<<<dim3(call.kv_heads, 2, 2), 128, 0, call.stream>>>(call, plan);
    CUDA_CHECK(cudaGetLastError());
    const int rows = (2 * call.kv_heads + (queries != nullptr ? call.q_heads : 0)) * call.width;
    with_head_dim(call.head_dim, [&]<int D>() {
        const auto run = [&]<bool WithQueries>() {
            prompt_prepare_kernel<D, WithQueries><<<div_up(rows, 4), 128, 0, call.stream>>>(
                call, plan, q, k, v, scale, queries != nullptr ? *queries : Queries{});
        };
        if (queries != nullptr) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

void launch_prompt_seal(const Call& call, const PromptPlan& plan) {
    const int pages = call.width / kPageRows + 1;
    for (const bool values : {false, true}) {
        const int bits   = values ? call.format.value_bits : call.format.key_bits;
        const bool known = with_seal_shape(
            call.head_dim, bits, values, call.format.order,
            [&]<int D, int Bits, bool Values, ValueOrder Order>() {
                prompt_seal_statistics_kernel<D, Bits, Values, Order>
                    <<<dim3(call.kv_heads, pages), D, 0, call.stream>>>(call, plan);
                CUDA_CHECK(cudaGetLastError());
                prompt_seal_codes_kernel<D, Bits, Values, Order>
                    <<<dim3(call.kv_heads, pages, D / kLanes), kLanes, 0, call.stream>>>(call,
                                                                                         plan);
                CUDA_CHECK(cudaGetLastError());
            });
        if (!known) { throw std::invalid_argument("sealed KV: unsupported seal shape"); }
    }
}

void launch_prompt_tap(const Call& call, const PromptPlan& plan, std::int32_t frontier,
                       std::int32_t slot) {
    prompt_tap_kernel<<<dim3(call.kv_heads, 2, 3), 128, 0, call.stream>>>(call, plan, frontier,
                                                                          slot);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prompt_attention(const Call& call, const PromptPlan& plan, const Queries& queries,
                             const Partials& partials, void* out) {
    const dim3 grid(call.width / kPromptRows + 2, call.q_heads, plan.splits);
    with_head_dim(call.head_dim, [&]<int D>() {
        with_format(call.format, [&]<int KeyBits, int ValueBits>() {
            with_stages([&]<int Stages>() {
                with_bias<D>(call.bias.extent > 0, [&]<bool Biased>() {
                    constexpr int Bytes = PromptArena<D, KeyBits, ValueBits, Stages>::bytes(Biased);
                    static_assert(Bytes <= (Stages == 0 ? 48 : Stages == 1 ? 64 : 96) * 1024);
                    raise_dynamic_shared_memory(
                        prompt_attention_kernel<D, KeyBits, ValueBits, Stages, Biased>, Bytes);
                    prompt_attention_kernel<D, KeyBits, ValueBits, Stages, Biased>
                        <<<grid, kPromptThreads, Bytes, call.stream>>>(
                            call, plan, queries, partials, static_cast<__nv_bfloat16*>(out));
                });
            });
        });
    });
    CUDA_CHECK(cudaGetLastError());
}

void load_prompt_store(std::int32_t head_dim, Format format) {
    load_kernel(prompt_window_kernel);
    load_kernel(prompt_tap_kernel);
    with_head_dim(head_dim, [&]<int D>() { load_kernel(prompt_prepare_kernel<D, false>); });
    for (const bool values : {false, true}) {
        const bool known =
            with_seal_shape(head_dim, values ? format.value_bits : format.key_bits, values,
                            format.order, [&]<int D, int Bits, bool Values, ValueOrder Order>() {
                                load_kernel(prompt_seal_statistics_kernel<D, Bits, Values, Order>);
                                load_kernel(prompt_seal_codes_kernel<D, Bits, Values, Order>);
                            });
        if (!known) { throw std::invalid_argument("sealed KV: unsupported seal shape"); }
    }
}

void load_prompt(std::int32_t head_dim, Format format, bool biased) {
    with_head_dim(head_dim, [&]<int D>() {
        load_kernel(prompt_prepare_kernel<D, true>);
        load_kernel(prompt_merge_kernel<D>);
        with_format(format, [&]<int KeyBits, int ValueBits>() {
            with_stages([&]<int Stages>() {
                with_bias<D>(biased, [&]<bool Biased>() {
                    load_kernel(prompt_attention_kernel<D, KeyBits, ValueBits, Stages, Biased>);
                });
            });
        });
    });
}

void launch_prompt_merge(const Call& call, const PromptPlan& plan, const Partials& partials,
                         void* out) {
    with_head_dim(call.head_dim, [&]<int D>() {
        prompt_merge_kernel<D>
            <<<dim3(call.q_heads, call.width), kReduceWarps * 32, 0, call.stream>>>(
                call, plan, partials, static_cast<__nv_bfloat16*>(out));
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sealed
