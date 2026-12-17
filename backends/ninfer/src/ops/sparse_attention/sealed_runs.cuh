#pragma once

// Sixteen runs of four positions as a page of a sealed KV cache, for the row tile's products
// (ops/softmax_attention/dense/sealed/row_tile.cuh): run 4 * b + l of the tile stands for rows
// 16 * b + 4 * l + (0..3) of the page, wherever in the sequence it lies. A lane reads the key bytes
// of the runs of its key column, l = lane >> 3, and the value bytes, scales and means of those
// whose weights it holds, l = lane & 3. The value bytes are in ValueOrder::Runs.

#include "ops/kv_cache/sealed/format.h"
#include "ops/softmax_attention/dense/sealed/row_tile.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::sealed {

inline constexpr int kRunDim = 256;

template <class V>
__device__ __forceinline__ V load_run(const std::uint8_t* at) {
    return *reinterpret_cast<const V*>(at);
}

// A run of the pool or of an edge area: sixteen times the page (of one role, KV heads included)
// plus the run's number in it.
struct RunSet {
    int key[kBlocks];   // run (b, lane >> 3)
    int value[kBlocks]; // run (b, lane & 3)

    __device__ __forceinline__ void set(const int (&run)[kBlocks], int lane) {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            value[b] = run[b];
            key[b]   = __shfl_sync(0xffffffffu, run[b], lane >> 3);
        }
    }
};

// The byte of key tile `tile`'s lane row `row` (512 bytes, of `Rows` a tile) that the lane reads,
// when tile 2 * b + (tile & 1) of the page it lies in holds the lane's run.
template <int Rows>
__device__ __forceinline__ int run_key_byte(int run, int tile, int row, int lane) {
    const int block = (run >> 2) & 3, lid = run & 3;
    return ((2 * block + (tile & 1)) * Rows + row) * 512 + lid * 128 + (lane & 7) * 16;
}

__device__ __forceinline__ int run_scale_byte(int run) {
    return (run & 3) * 32 + ((run >> 2) & 3) * 8;
}

template <int KeyBits, int ValueBits>
struct CodedRuns {
    static constexpr int D        = kRunDim;
    static constexpr bool Means   = true;
    static constexpr int KeyGroup = 1, ValueGroup = 8 / ValueBits;
    using KeyLayout   = SealedPage<KeyBits>;
    using ValueLayout = SealedPage<ValueBits>;

    const std::uint8_t* key_pages;
    const std::uint8_t* value_pages;
    RunSet runs;

    __device__ __forceinline__ const std::uint8_t* key_page(int run) const {
        return key_pages + static_cast<std::int64_t>(run >> 4) * KeyLayout::bytes(D);
    }

    __device__ __forceinline__ const std::uint8_t* value_page(int run) const {
        return value_pages + static_cast<std::int64_t>(run >> 4) * ValueLayout::bytes(D);
    }

    template <class Step>
    __device__ __forceinline__ void key_steps(int, int lane, Step&& step) const {
        coded_key_steps<D, KeyBits>(
            [&](int tile, int i) {
                const int run = runs.key[tile >> 1];
                return load_run<uint4>(
                    key_page(run) + run_key_byte<code_of<KeyBits>::Words / 4>(run, tile, i, lane));
            },
            step);
    }

    // A chain's words lie last word first (value_chain_word), in quads of four, each asked for a
    // quad ahead.
    template <class Step>
    __device__ __forceinline__ void value_steps(int lane, Step&& step) const {
        using Code          = code_of<ValueBits>;
        constexpr int Words = Code::Words, Tiles = 8 / Code::Bits, Rows = D / 8 / Tiles;
        unsigned next[4][4]; // [run][word]
        const auto fetch = [&](int quad) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int run = runs.value[h];
                unpack(load_run<uint4>(value_page(run) + (run & 15) * (ValueLayout::codes(D) / 16) +
                                       quad * 128 + (lane >> 2) * 16),
                       next[h]);
            }
        };
        fetch(0);
        unsigned word[4], last[4], previous[4], quad[4][4];
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const int w = row % Words, at = (w + 1) % Words; // the word's place in the chain
            if (w == 0 || at == 4) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { quad[h][i] = next[h][i]; }
                }
                const int ahead = (row / Words) * (Words / 4) + (at >> 2) + 1;
                if (ahead < Rows / 4) { fetch(ahead); }
            }
            if (w == 0) {
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    last[h]     = quad[h][0];
                    previous[h] = chain_wrap(last[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) { word[h] = w == Words - 1 ? last[h] : quad[h][at & 3]; }
            unsigned b[Tiles][4];
            decode_value_words<Code>(word, previous, b);
            step(row * Tiles, b);
        }
    }

    // The parts of PageMeta (row_tile.cuh).
    __device__ __forceinline__ void row_scales(int, unsigned (&key)[8],
                                               unsigned (&value)[8]) const {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int run = runs.value[b];
            const uint2 k =
                load_run<uint2>(key_page(run) + KeyLayout::row_scales_at(D) + run_scale_byte(run));
            const uint2 v    = load_run<uint2>(value_page(run) + ValueLayout::row_scales_at(D) +
                                               run_scale_byte(run));
            key[2 * b]       = k.x;
            key[2 * b + 1]   = k.y;
            value[2 * b]     = v.x;
            value[2 * b + 1] = v.y;
        }
    }

    __device__ __forceinline__ static float mean_scale(const std::uint8_t* scales, int run) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[(run >> 2) & 3]);
    }

    template <class Query, int Sets>
    __device__ __forceinline__ void block_scores(const Query& query, int lane,
                                                 const int (&query_sum)[Sets],
                                                 float (&score)[kBlocks][Sets]) const {
        // Column 2 * l + e of mean tile m holds the means of run (2 * m + e, l), so a lane's scores
        // are those of the runs it weighs.
        unsigned word[2][D / 32];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int run             = runs.key[2 * m + ((lane >> 2) & 1)];
            const std::uint8_t* means = key_page(run) + KeyLayout::means_at(D) +
                                        (((run >> 2) & 3) * 4 + (lane & 3)) * (D / 8);
#pragma unroll
            for (int i = 0; i < D / 128; ++i) {
                unpack(load_run<uint4>(means + i * 16),
                       reinterpret_cast<unsigned (&)[4]>(word[m][4 * i]));
            }
        }
        int c[2][4] = {};
#pragma unroll
        for (int k = 0; k < D / 32; ++k) {
            unsigned a[4];
            query.step(k, lane, a);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                mma_keys(c[m], a, word[m][k] & 0x0f0f0f0fu, (word[m][k] >> 4) & 0x0f0f0f0fu);
            }
        }
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int run     = runs.value[b];
            const float scale = mean_scale(key_page(run) + KeyLayout::mean_scales_at(D), run);
#pragma unroll
            for (int r = 0; r < Sets; ++r) {
                score[b][r] =
                    scale * static_cast<float>(c[b >> 1][2 * r + (b & 1)] - 8 * query_sum[r]);
            }
        }
    }

    __device__ __forceinline__ void value_mean_scales(int, float (&scale)[kBlocks]) const {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int run = runs.value[b];
            scale[b]      = mean_scale(value_page(run) + ValueLayout::mean_scales_at(D), run);
        }
    }

    __device__ __forceinline__ void fetch_means(int n, int lane, unsigned (&stored)[4]) const {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int run = runs.value[b];
            stored[b] =
                load_run<unsigned>(value_page(run) + ValueLayout::means_at(D) +
                                   ((run >> 2) & 3) * (D / 2) + (lane >> 2) * 16 + (n >> 3) * 4);
        }
    }

    // Word b holds run b's bytes in order, and byte b of word j is wanted.
    __device__ __forceinline__ void order_means(const unsigned (&stored)[4],
                                                unsigned (&word)[4]) const {
        const unsigned a = __byte_perm(stored[0], stored[1], 0x5140),
                       b = __byte_perm(stored[2], stored[3], 0x5140),
                       c = __byte_perm(stored[0], stored[1], 0x7362),
                       d = __byte_perm(stored[2], stored[3], 0x7362);
        word[0]          = __byte_perm(a, b, 0x5410);
        word[1]          = __byte_perm(a, b, 0x7632);
        word[2]          = __byte_perm(c, d, 0x5410);
        word[3]          = __byte_perm(c, d, 0x7632);
    }
};

// Runs of edge pages. A run with kWindowRun set lies in the prompt chunk's window.
inline constexpr int kWindowRun = 1 << 30;

struct EdgeRuns {
    static constexpr int D        = kRunDim;
    static constexpr bool Means   = false;
    static constexpr int KeyGroup = 4, ValueGroup = 4;

    const std::uint8_t* key_store;
    const std::uint8_t* value_store;
    const std::uint8_t* key_window;
    const std::uint8_t* value_window;
    RunSet runs;

    __device__ __forceinline__ static const std::uint8_t*
    page(const std::uint8_t* store, const std::uint8_t* window, int run) {
        const bool own = (run & kWindowRun) != 0;
        return (own ? window : store) +
               static_cast<std::int64_t>((run & ~kWindowRun) >> 4) * sealed_kv_edge_page_bytes(D);
    }

    template <class Step>
    __device__ __forceinline__ void key_steps(int tiles, int lane, Step&& step) const {
        decoded_key_steps<D, KeyGroup, kByteFlip>(
            tiles,
            [&](int tile, int i) {
                const int run = runs.key[tile >> 1];
                return load_run<uint4>(page(key_store, key_window, run) +
                                       run_key_byte<D / 64>(run, tile, i, lane));
            },
            step);
    }

    template <class Step>
    __device__ __forceinline__ void value_steps(int lane, Step&& step) const {
        unsigned next[4][4]; // [run][value tile]
        const auto fetch = [&](int n) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int run = runs.value[h];
                unpack(load_run<uint4>(page(value_store, value_window, run) + (run & 15) * 4 * D +
                                       (n >> 2) * 128 + (lane >> 2) * 16),
                       next[h]);
            }
        };
        fetch(0);
#pragma unroll
        for (int n = 0; n < D / 8; n += ValueGroup) {
            unsigned b[ValueGroup][4];
#pragma unroll
            for (int j = 0; j < ValueGroup; ++j) {
#pragma unroll
                for (int h = 0; h < 4; ++h) { b[j][h] = next[h][j] ^ kByteFlip; }
            }
            if (n + ValueGroup < D / 8) { fetch(n + ValueGroup); }
            step(n, b);
        }
    }

    __device__ __forceinline__ void row_scales(int, unsigned (&key)[8],
                                               unsigned (&value)[8]) const {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int run    = runs.value[b];
            const int at     = kPageRows * D + run_scale_byte(run);
            const uint2 k    = load_run<uint2>(page(key_store, key_window, run) + at);
            const uint2 v    = load_run<uint2>(page(value_store, value_window, run) + at);
            key[2 * b]       = k.x;
            key[2 * b + 1]   = k.y;
            value[2 * b]     = v.x;
            value[2 * b + 1] = v.y;
        }
    }
};

} // namespace ninfer::ops::sealed
