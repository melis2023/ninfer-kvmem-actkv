// ninfer::ops - routed-expert products over OrbitQuant's STQ rows (contract in
// ops/moe_experts/stq_rows.h): two kernels on CUDA cores for any card, one on tensor cores for sm_75
// and newer. The decoder of a tile is OrbitQuant's (orbitquant/stq_tile.cuh).
#include "ops/moe_experts/stq_rows.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/clamped_relu2.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/common/pre_sm80.cuh"
#include "ops/linear/stq/narrow_tiles.cuh"
#include "ops/linear/stq/orbit_linear.h"

#include <orbitquant/stq.h>
#include <orbitquant/stq_tile.cuh>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ninfer::ops {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kTile = orbit::kTile, kWarps = 8, kThreads = kWarps * 32;
constexpr int kMmaPairs = 64, kMmaTileList = 2; // MoeRouting's list of 64-pair column tiles
constexpr int kOctets = kMmaPairs / 8, kChunkTiles = 4;

// kBits is a width as the library names it (stq_width), kSeveral for experts of several ones that
// all have a decoder of their own (orbit::has_own_code), or kAny, where every expert's width comes
// with the call and the library's one decoder for all of them reads the tiles.
constexpr int kSeveral = 0, kAny = -1;

// The widths with decoders of their own.
constexpr int kWidths            = 7;
constexpr QType kFormat[kWidths] = {
    QType::STQ1_5_ROW_BF16, QType::STQ1_75_ROW_BF16, QType::STQ2_ROW_BF16, QType::STQ2_5_ROW_BF16,
    QType::STQ3_ROW_BF16,   QType::STQ4_ROW_BF16,    QType::STQ5_ROW_BF16};

// The place in kFormat of a width.
__host__ __device__ constexpr int width_index(int bits) {
    return bits == 24   ? 0
           : bits == 28 ? 1
           : bits == 2  ? 2
           : bits == 40 ? 3
           : bits == 3  ? 4
           : bits == 4  ? 5
                        : 6;
}

// The rows of the pairs of a layer's experts, or, where `tiles` is null, of one matrix, "expert" 0,
// whose pairs are the columns in their order.
struct Call {
    const void* const* tiles;
    const void* const* norms;
    const std::uint32_t* codes; // [columns][k / 4]
    const float* scales;
    const std::int32_t* bounds;
    const std::int32_t* sorted;
    float* out;
    const std::uint8_t* widths; // of each expert, where they differ
    float factors[kWidths];     // of kFormat's formats
    int rows, k, x_div;
    const void* matrix;       // the one matrix's tiles
    const void* matrix_norms; // and norms
    int columns;              // and pairs
    StqRowsOut form;          // of out
    bool offsets;             // whether norms holds the bytes from an expert's tiles to its norms

    __device__ __forceinline__ const std::uint32_t* tiles_of(int e) const {
        return static_cast<const std::uint32_t*>(tiles != nullptr ? tiles[e] : matrix);
    }

    __device__ __forceinline__ const __nv_bfloat16* norms_of(int e) const {
        if (offsets) {
            return reinterpret_cast<const __nv_bfloat16*>(
                static_cast<const char*>(tiles[e]) + reinterpret_cast<std::uintptr_t>(norms[e]));
        }
        return static_cast<const __nv_bfloat16*>(tiles != nullptr ? norms[e] : matrix_norms);
    }

    // Without bounds the active expert of block row y is that of pair y alone.
    __device__ __forceinline__ int begin_of(int e) const {
        return tiles == nullptr ? 0 : bounds != nullptr ? bounds[e] : int(blockIdx.y);
    }

    __device__ __forceinline__ int end_of(int e) const {
        return tiles == nullptr ? columns : bounds != nullptr ? bounds[e + 1] : int(blockIdx.y) + 1;
    }

    __device__ __forceinline__ int pair(int g) const { return sorted != nullptr ? sorted[g] : g; }

    // Row `row` of pair `pair` from its integer sum, as OrbitQuant's own product scales it.
    __device__ __forceinline__ void store(int pair, int row, float norm, int sum,
                                          float factor) const {
        const float scaled = __fmul_rn(__fmul_rn(float(sum), scales[pair / x_div]), norm);
        const float value  = __fmul_rn(scaled, factor);
        const auto at      = std::int64_t(pair) * rows + row;
        if (form == StqRowsOut::Fp32) {
            out[at] = value;
        } else {
            reinterpret_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16_rn(
                form == StqRowsOut::ClampedRelu2 ? clamped_relu2(value) : value);
        }
    }
};

// nvcc unrolls the kernels' loops by another count when the argument is longer: with 332 bytes the
// wide kernel of several widths took 25 to 42 % more time (RTX 4080 SUPER).
static_assert(sizeof(Call) <= 128);

// A call of the kernels for kAny. The experts' widths and decoders are in tables where they differ.
constexpr int kRates = (kStqMaxRate - kStqMinRate) / 2 + 1;

__host__ __device__ constexpr int rate_index(int bits) {
    return (orbit::format(bits).rate() - kStqMinRate) / 2;
}

struct AnyCall : Call {
    const orbit::cuda::AnyWidth* any = nullptr;
    float factor_of[kRates]          = {};
    orbit::cuda::AnyWidth one{2}; // of all experts, without tables
    float factor = 0;

    __device__ __forceinline__ const orbit::cuda::AnyWidth& width_of(int e) const {
        return any != nullptr ? any[e] : one;
    }

    __device__ __forceinline__ float scale_of(int e) const {
        return any != nullptr ? factor_of[rate_index(widths[e])] : factor;
    }
};

template <int kBits>
using CallOf = std::conditional_t<kBits == kAny, AnyCall, Call>;

// Block (16 rows, active slot): the expert's pairs four at a time, each warp every eighth tile of
// the rows. A lane decodes the weights of outputs lane / 4 and lane / 4 + 8 for the inputs
// i, i + 1, i + 8 and i + 9 of a tile, i = 2 (lane % 4).
constexpr int kPairs = 4;
using Partial        = int[kWarps][kPairs][kTile];

// How few_pairs decodes a tile (narrow_tiles.cuh): the halves of the hashes added on tensor cores,
// or every lane on its own. From sm_80 on the lanes are the faster ones except at 4 bits, Turing is
// faster with its tensor cores, and older cards have none and decode by lane either way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int kBits>
using FewPairsWindow = detail::NarrowWindow<kBits, true>;
#else
template <int kBits>
using FewPairsWindow = detail::NarrowWindow<kBits, kBits == 4>;
#endif

// The tiles whose words and inputs a warp of few_pairs has on their way together. More registers
// leave fewer blocks on a multiprocessor: with four tiles, rows of 512 and 768 values took up to
// 48 % more time on a Tesla P40, 32 % on an RTX 4090 and 16 % on an RTX 5090.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int kAhead = 1;
#else
constexpr int kAhead = 2;
#endif

// How the lanes of a warp decode the tiles of expert e of the call: with the code of its width.
template <int kBits, class Window>
struct Decoder {
    static constexpr int kWords = orbit::format(kBits).tile_words();
    const Window window;
    const float factor;

    using Cursor = detail::TileCursor<kBits, Window>;

    __device__ __forceinline__ Decoder(const Call& c, int, int lane)
        : window(lane), factor(c.factors[width_index(kBits)]) {}

    using Words = uint2;

    __device__ __forceinline__ Words words(const std::uint32_t* tile) const {
        return window.words(tile);
    }

    __device__ __forceinline__ uint2 codes(const Words& words) const { return window.codes(words); }
    __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
        return window.codes(tile);
    }
};

// TileCursor of a width that the kernel gets at its launch.
struct AnyCursor {
    const std::uint32_t* tile = nullptr;

    __device__ __forceinline__ AnyCursor(const orbit::cuda::AnyWindow&, const std::uint32_t* tile)
        : tile(tile) {}

    __device__ __forceinline__ uint4 words(const orbit::cuda::AnyWindow& window, int ahead) const {
        return window.words(tile + ahead * window.width.tile_words);
    }

    __device__ __forceinline__ void move(const orbit::cuda::AnyWindow& window, int tiles) {
        tile += std::ptrdiff_t(tiles) * window.width.tile_words;
    }
};

template <class Window>
struct Decoder<kAny, Window> {
    const orbit::cuda::AnyWindow window;
    const int kWords;
    const float factor;

    using Cursor = AnyCursor;

    __device__ __forceinline__ Decoder(const AnyCall& c, int e, int lane)
        : window(lane, c.width_of(e)), kWords(window.width.tile_words), factor(c.scale_of(e)) {}

    using Words = uint4;

    __device__ __forceinline__ Words words(const std::uint32_t* tile) const {
        return window.words(tile);
    }

    __device__ __forceinline__ uint2 codes(const Words& words) const { return window.codes(words); }
    __device__ __forceinline__ uint2 codes(const std::uint32_t* tile) const {
        return window.codes(tile);
    }
};

template <int kBits>
struct RowsWindow {
    using type = orbit::cuda::WarpWindow<kBits>; // the lanes of a warp decode one tile
    using few  = FewPairsWindow<kBits>;
};

template <>
struct RowsWindow<kAny> {
    using type = void;
    using few  = void;
};

template <int kBits>
__device__ __forceinline__ void few_pairs(const CallOf<kBits>& c, int e, Partial& partial) {
    const int begin = c.begin_of(e), end = c.end_of(e);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32, column = lane % 4;
    const int band = int(blockIdx.x), columns = c.k / kTile;
    const Decoder<kBits, typename RowsWindow<kBits>::few> decoder(c, e, lane);
    const auto* tiles          = c.tiles_of(e) + std::int64_t(band) * columns * decoder.kWords;
    const auto* norms          = c.norms_of(e) + band * kTile;
    const std::uint32_t halves = column % 2 ? 0x7632U : 0x5410U;
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
        std::int64_t at[kPairs]; // of a pair's input, in words
        int sums[kPairs][2];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            at[p]      = p < n ? std::int64_t(c.pair(g + p) / c.x_div) * (c.k / 4) + column / 2 : 0;
            sums[p][0] = sums[p][1] = 0;
        }
        using Tiles = Decoder<kBits, typename RowsWindow<kBits>::few>;
        // Where the warp's next tiles and their inputs are.
        typename Tiles::Cursor from(decoder.window, tiles + warp * kAhead * decoder.kWords);
        const std::uint32_t* inputs_at[kPairs];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) { inputs_at[p] = c.codes + at[p] + 4 * warp * kAhead; }
        for (int first = warp * kAhead; first < columns; first += kWarps * kAhead) {
            typename Tiles::Words words[kAhead];
            uint2 x[kPairs][kAhead];
            const bool whole = first + kAhead <= columns; // else the last tile stands in
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                words[i] = from.words(decoder.window, whole ? i : 0);
            }
#pragma unroll
            for (int p = 0; p < kPairs; ++p) {
                if (p >= n) { break; }
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    x[p][i] = i == 0 || whole
                                  ? make_uint2(inputs_at[p][4 * i], inputs_at[p][4 * i + 2])
                                  : make_uint2(0, 0);
                }
                inputs_at[p] += kWarps * kAhead * 4;
            }
            from.move(decoder.window, kWarps * kAhead);
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const uint2 w = decoder.codes(words[i]);
#pragma unroll
                for (int p = 0; p < kPairs; ++p) {
                    if (p >= n) { break; }
                    const int inputs = int(__byte_perm(x[p][i].x, x[p][i].y, halves));
                    sums[p][0]       = orbit::cuda::dot4(inputs, int(w.x), sums[p][0]);
                    sums[p][1]       = orbit::cuda::dot4(inputs, int(w.y), sums[p][1]);
                }
            }
        }
        __syncthreads(); // the previous group's sums have been read
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            if (p >= n) { break; }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int sum = sums[p][half];
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
                if (column == 0) { partial[warp][p][lane / 4 + 8 * half] = sum; }
            }
        }
        __syncthreads();
        for (int i = thread; i < n * kTile; i += kThreads) {
            const int p = i / kTile, row = i % kTile;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += partial[w][p][row]; }
            c.store(c.pair(g + p), band * kTile + row, __bfloat162float(norms[row]), sum,
                    decoder.factor);
        }
    }
}

// Runs BODY for the call's width, or for expert e's own one where they differ.
#define NINFER_STQ_WIDTH(BODY, ...)                                                                \
    if constexpr (kBits != kSeveral) {                                                             \
        BODY<kBits>(__VA_ARGS__);                                                                  \
    } else {                                                                                       \
        switch (c.widths[e]) {                                                                     \
        case 24:                                                                                   \
            BODY<24>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 28:                                                                                   \
            BODY<28>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 40:                                                                                   \
            BODY<40>(__VA_ARGS__);                                                                 \
            break;                                                                                 \
        case 3:                                                                                    \
            BODY<3>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 4:                                                                                    \
            BODY<4>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        case 5:                                                                                    \
            BODY<5>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        default:                                                                                   \
            BODY<2>(__VA_ARGS__);                                                                  \
            break;                                                                                 \
        }                                                                                          \
    }

template <int kBits>
__global__ void __launch_bounds__(kThreads)
    stq_rows_kernel(CallOf<kBits> c, const std::int32_t* __restrict__ active,
                    const std::int32_t* __restrict__ active_count) {
    ninfer::pdl::arch_enter();
    if (active_count != nullptr && int(blockIdx.y) >= *active_count) { return; }
    __shared__ Partial partial;
    const int e = active != nullptr ? active[blockIdx.y] : 0;
    if (e < 0) { return; } // of a call without bounds
    NINFER_STQ_WIDTH(few_pairs, c, e, partial)
}

// The inputs of up to 64 pairs of one expert, sorted[g .. g + n), on their way through shared memory
// 64 values at a time: each thread brings one tile of a chunk for one pair. xs[pair][q] holds the
// inputs i, i + 1, i + 8 and i + 9 of the chunk's four tiles, i = 2 q: what lane % 4 == q reads.
struct ExpertInput {
    const uint4* from = nullptr;
    int row, tile, tiles;

    __device__ __forceinline__ ExpertInput(const Call& c, int g, int n, int thread)
        : row(thread / 4), tile(thread % 4), tiles(c.k / kTile) {
        if (row < n) {
            from = reinterpret_cast<const uint4*>(
                       c.codes + std::int64_t(c.pair(g + row) / c.x_div) * (c.k / 4)) +
                   tile;
        }
    }

    __device__ __forceinline__ uint4 fetch(int chunk) const {
        const int at = chunk * kChunkTiles;
        return from != nullptr && at + tile < tiles ? from[at] : make_uint4(0, 0, 0, 0);
    }

    __device__ __forceinline__ void place(uint4 (&xs)[kMmaPairs][4], const uint4& v) const {
        auto* to = reinterpret_cast<std::uint32_t*>(&xs[row][0]) + tile;
        to[0]    = __byte_perm(v.x, v.z, 0x5410);
        to[4]    = __byte_perm(v.x, v.z, 0x7632);
        to[8]    = __byte_perm(v.y, v.w, 0x5410);
        to[12]   = __byte_perm(v.y, v.w, 0x7632);
    }
};

// Block (128 rows, listed column tile): warp w computes rows [16 w, 16 w + 16) of the block for up
// to 64 pairs of one expert, eight a tensor core product, and decodes the rows' tiles itself.
using Inputs = uint4[2][kMmaPairs][4];

template <int kBits>
__device__ __forceinline__ void tensor_core_rows(const CallOf<kBits>& c, int e, int tile_of_pairs,
                                                 Inputs& xs) {
#if defined(NINFER_SM75_FORMS) // Pascal and Volta run the other kernels
    const int g      = c.begin_of(e) + tile_of_pairs * kMmaPairs;
    const int n      = min(kMmaPairs, c.end_of(e) - g);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int band = int(blockIdx.x) * kWarps + warp, columns = c.k / kTile;
    const int chunks    = (columns + kChunkTiles - 1) / kChunkTiles;
    const bool computes = band * kTile < c.rows;
    const Decoder<kBits, typename RowsWindow<kBits>::type> decoder(c, e, lane);
    const auto* tiles = c.tiles_of(e) + std::int64_t(band) * columns * decoder.kWords;
    const ExpertInput input(c, g, n, thread);
    const int octets = (n + 7) / 8;
    int sums[kOctets][4];
#pragma unroll
    for (int i = 0; i < 4 * kOctets; ++i) { sums[i / 4][i % 4] = 0; }
    // The words of a chunk's tiles are on their way while the chunk before is multiplied.
    typename Decoder<kBits, typename RowsWindow<kBits>::type>::Words words[kChunkTiles];
    const auto read = [&](int chunk) {
#    pragma unroll
        for (int i = 0; i < kChunkTiles; ++i) {
            words[i] =
                decoder.words(tiles + min(chunk * kChunkTiles + i, columns - 1) * decoder.kWords);
        }
    };
    if (computes) { read(0); }
    input.place(xs[0], input.fetch(0));
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const uint4 next = input.fetch(chunk + 1);
        if (computes) {
            uint2 w[kChunkTiles];
#pragma unroll
            for (int i = 0; i < kChunkTiles; ++i) {
                w[i] = decoder.codes(words[i]);
                if (chunk * kChunkTiles + i >= columns) { w[i] = make_uint2(0, 0); }
            }
            if (chunk + 1 < chunks) { read(chunk + 1); }
#pragma unroll
            for (int o = 0; o < kOctets; ++o) {
                if (o >= octets) { break; }
                const uint4 v = xs[chunk % 2][8 * o + lane / 4][lane % 4];
                orbit::cuda::multiply_tiles(sums[o], w[0], w[1], v.x, v.y);
                orbit::cuda::multiply_tiles(sums[o], w[2], w[3], v.z, v.w);
            }
        }
        input.place(xs[(chunk + 1) % 2], next);
        __syncthreads();
    }
    if (!computes) { return; }
    // Value i of an octet: output lane / 4 + 8 (i / 2) for its pair 2 (lane % 4) + i % 2.
    const auto* norms   = c.norms_of(e) + band * kTile + lane / 4;
    const float norm[2] = {__bfloat162float(norms[0]), __bfloat162float(norms[8])};
#pragma unroll
    for (int o = 0; o < kOctets; ++o) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 8 * o + lane % 4 * 2 + i % 2;
            if (p < n) {
                c.store(c.pair(g + p), band * kTile + lane / 4 + i / 2 * 8, norm[i / 2], sums[o][i],
                        decoder.factor);
            }
        }
    }
#endif
}

// Three blocks a multiprocessor: with the registers of two, a call of 27,200 pairs by 4,096 x 768
// experts of 2.5 bits takes 15 % more time (RTX 4090).
template <int kBits>
__global__ void __launch_bounds__(kThreads, 3)
    stq_rows_mma_kernel(CallOf<kBits> c, const std::int32_t* __restrict__ listed,
                        const std::int32_t* __restrict__ listed_count) {
    ninfer::pdl::arch_enter();
    if (listed_count != nullptr && int(blockIdx.y) >= *listed_count) { return; }
    __shared__ Inputs xs;
    const int e    = listed != nullptr ? listed[blockIdx.y] & 0xFFFF : 0;
    const int tile = listed != nullptr ? listed[blockIdx.y] >> 16 : int(blockIdx.y);
    NINFER_STQ_WIDTH(tensor_core_rows, c, e, tile, xs)
}

// Block (32 rows, listed column tile) on CUDA cores: two bands of 16 rows for up to 64 pairs of one
// expert. The eight warps decode the bands' eight tiles of 64 inputs once into shared memory; then
// warp 4 b + q multiplies band b's by the inputs of pairs [16 q, 16 q + 16).
constexpr int kBands = 2;
using BandCodes      = uint2[2][kBands][32][kChunkTiles];

template <int kBits>
__device__ __forceinline__ void shared_rows(const CallOf<kBits>& c, int e, int tile_of_pairs,
                                            Inputs& xs, BandCodes& codes) {
    constexpr int kWarpPairs = kMmaPairs * kBands / kWarps;
    const int g              = c.begin_of(e) + tile_of_pairs * kMmaPairs;
    const int n              = min(kMmaPairs, c.end_of(e) - g);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32;
    const int columns = c.k / kTile, chunks = (columns + kChunkTiles - 1) / kChunkTiles;
    const ExpertInput input(c, g, n, thread);
    const int decoded = int(blockIdx.x) * kBands + warp / kChunkTiles, tile = warp % kChunkTiles;
    const Decoder<kBits, typename RowsWindow<kBits>::type> decoder(c, e, lane);
    const auto* tiles = c.tiles_of(e) + (std::int64_t(decoded) * columns + tile) * decoder.kWords;
    const auto fill = [&](int chunk) {
        if (chunk >= chunks) { return; }
        input.place(xs[chunk % 2], input.fetch(chunk));
        const int t = chunk * kChunkTiles + tile;
        codes[chunk % 2][warp / kChunkTiles][lane][tile] =
            t < columns && decoded * kTile < c.rows
                ? decoder.codes(tiles + chunk * kChunkTiles * decoder.kWords)
                : make_uint2(0, 0);
    };
    const int half = warp / (kWarps / kBands), first = warp % (kWarps / kBands) * kWarpPairs;
    int sums[kWarpPairs][2];
#pragma unroll
    for (int p = 0; p < kWarpPairs; ++p) { sums[p][0] = sums[p][1] = 0; }
    fill(0);
    __syncthreads();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        fill(chunk + 1);
        const auto* w  = reinterpret_cast<const uint4*>(codes[chunk % 2][half][lane]);
        const uint4 w0 = w[0], w1 = w[1];
#pragma unroll
        for (int p = 0; p < kWarpPairs; ++p) {
            if (first + p >= n) { break; }
            const uint4 v = xs[chunk % 2][first + p][lane % 4];
            using orbit::cuda::dot4;
            sums[p][0] = dot4(int(v.x), int(w0.x), dot4(int(v.y), int(w0.z), sums[p][0]));
            sums[p][1] = dot4(int(v.x), int(w0.y), dot4(int(v.y), int(w0.w), sums[p][1]));
            sums[p][0] = dot4(int(v.z), int(w1.x), dot4(int(v.w), int(w1.z), sums[p][0]));
            sums[p][1] = dot4(int(v.z), int(w1.y), dot4(int(v.w), int(w1.w), sums[p][1]));
        }
        __syncthreads();
    }
    const int band = int(blockIdx.x) * kBands + half;
    if (band * kTile >= c.rows) { return; }
    const auto* norms   = c.norms_of(e) + band * kTile + lane / 4;
    const float norm[2] = {__bfloat162float(norms[0]), __bfloat162float(norms[8])};
#pragma unroll
    for (int p = 0; p < kWarpPairs; ++p) {
        if (first + p >= n) { break; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int sum = sums[p][i];
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
            if (lane % 4 == 0) {
                c.store(c.pair(g + first + p), band * kTile + lane / 4 + 8 * i, norm[i], sum,
                        decoder.factor);
            }
        }
    }
}

template <int kBits>
__global__ void __launch_bounds__(kThreads)
    stq_rows_wide_kernel(CallOf<kBits> c, const std::int32_t* __restrict__ listed,
                         const std::int32_t* __restrict__ listed_count) {
    ninfer::pdl::arch_enter();
    if (listed_count != nullptr && int(blockIdx.y) >= *listed_count) { return; }
    __shared__ Inputs xs;
    __shared__ __align__(16) BandCodes codes; // read as uint4
    const int e    = listed != nullptr ? listed[blockIdx.y] & 0xFFFF : 0;
    const int tile = listed != nullptr ? listed[blockIdx.y] >> 16 : int(blockIdx.y);
    NINFER_STQ_WIDTH(shared_rows, c, e, tile, xs, codes)
}
#undef NINFER_STQ_WIDTH

unsigned blocks_for(std::int64_t n, int each) { return static_cast<unsigned>((n + each - 1) / each); }

bool tensor_cores() {
    const DeviceTier tier = current_device_tier();
    return tier == DeviceTier::Turing || tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell;
}

template <int kBits>
void launch(const CallOf<kBits>& c, const gguf::MoeRouting& routing, int max_active, int pairs,
            cudaStream_t stream) {
    const StqRowsRoute route = stq_rows_route(pairs);
    if (route == StqRowsRoute::Simt || routing.bounds == nullptr) {
        pdl::launch_arch(dim3(unsigned(c.rows / kTile), unsigned(max_active)), kThreads, 0, stream,
                         stq_rows_kernel<kBits>, c, routing.active, routing.active_count);
        return;
    }
    const bool mma     = route == StqRowsRoute::Mma;
    const auto* listed = routing.tiles + std::int64_t(kMmaTileList) * routing.tile_capacity;
    const auto* count  = routing.tile_count + kMmaTileList;
    const int most     = std::min(max_active + pairs / kMmaPairs, routing.tile_capacity);
    pdl::launch_arch(dim3(blocks_for(c.rows, (mma ? kWarps : 2) * kTile), unsigned(most)), kThreads,
                     0, stream, mma ? stq_rows_mma_kernel<kBits> : stq_rows_wide_kernel<kBits>, c,
                     listed, count);
}

// run<kBits>() for a width with a decoder of its own or kSeveral.
template <class Run>
void dispatch(int bits, Run&& run) {
    switch (bits) {
    case kSeveral:
        run.template operator()<kSeveral>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    case 4:
        run.template operator()<4>();
        break;
    case 5:
        run.template operator()<5>();
        break;
    case 24:
        run.template operator()<24>();
        break;
    case 28:
        run.template operator()<28>();
        break;
    default:
        run.template operator()<40>();
        break;
    }
}

// The rows of one matrix: every block of 64 columns is full but the last.
template <int kBits>
void launch_matrix(const CallOf<kBits>& c, cudaStream_t stream) {
    if (c.columns <= kStqMatrixSimtColumns) {
        pdl::launch_arch(dim3(unsigned(c.rows / kTile)), kThreads, 0, stream,
                         stq_rows_kernel<kBits>, c, nullptr, nullptr);
        return;
    }
    const bool mma = tensor_cores();
    pdl::launch_arch(
        dim3(blocks_for(c.rows, (mma ? kWarps : 2) * kTile), blocks_for(c.columns, kMmaPairs)),
        kThreads, 0, stream, mma ? stq_rows_mma_kernel<kBits> : stq_rows_wide_kernel<kBits>, c,
        nullptr, nullptr);
}

} // namespace

StqRowsRoute stq_rows_route(int pairs) {
    const bool cores              = tensor_cores();
    const std::string_view routed = device_route_schedule("moe_stq_rows", pairs);
    if (routed == "simt") { return StqRowsRoute::Simt; }
    if (routed == "wide") { return StqRowsRoute::Wide; }
    if (routed == "mma" && cores) { return StqRowsRoute::Mma; }
    if (pairs < (cores ? kStqRowsMmaPairs : kStqRowsWidePairs)) { return StqRowsRoute::Simt; }
    return cores ? StqRowsRoute::Mma : StqRowsRoute::Wide;
}

namespace {

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

} // namespace

float stq_expert_factor(QType format, int k, const RpbhInput& basis) {
    return detail::orbit_factor(format, k, basis.code_scale);
}

std::size_t stq_expert_input_bytes(int columns, int k, const RpbhInput& basis) {
    const auto values = std::size_t(columns) * std::size_t(k);
    return aligned(values) + aligned(std::size_t(columns) * sizeof(float)) +
           (basis.rounds > 1 ? aligned(values * sizeof(__nv_bfloat16)) : 0);
}

StqExpertInput stq_expert_input(const __nv_bfloat16* x, int columns, int k, const RpbhInput& basis,
                                void* workspace, cudaStream_t stream) {
    auto* codes  = static_cast<std::int8_t*>(workspace);
    auto* scales = reinterpret_cast<float*>(codes + aligned(std::size_t(columns) * std::size_t(k)));
    auto* rotated =
        reinterpret_cast<std::byte*>(scales) + aligned(std::size_t(columns) * sizeof(float));
    detail::orbit_quantize(x, basis, k, columns, basis.rounds > 1 ? rotated : nullptr, codes,
                           scales, stream);
    return {codes, scales};
}

StqExpertWidths::StqExpertWidths(std::span<const QType> formats) {
    if (formats.empty() || !std::ranges::all_of(formats, is_stq)) {
        throw std::invalid_argument("STQ experts: every expert needs an STQ format");
    }
    own_code_ = std::ranges::all_of(
        formats, [](QType format) { return orbit::has_own_code(stq_width(format)); });
    if (std::ranges::adjacent_find(formats, std::ranges::not_equal_to{}) == formats.end()) {
        width_ = stq_width(formats.front());
        return;
    }
    std::vector<std::uint8_t> widths;
    std::vector<orbit::cuda::AnyWidth> any;
    for (const QType format : formats) {
        widths.push_back(std::uint8_t(stq_width(format)));
        if (!own_code_) { any.emplace_back(stq_width(format)); }
    }
    table_ = DeviceBuffer(widths.size());
    table_.copy_from_host(widths.data(), widths.size());
    if (!own_code_) {
        any_ = DeviceBuffer(any.size() * sizeof(any.front()));
        any_.copy_from_host(any.data(), any.size() * sizeof(any.front()));
    }
}

void stq_expert_rows(const StqExpertBank& bank, int rows, int k, const RpbhInput& basis,
                     const gguf::MoeRouting& routing, int max_active, int pairs,
                     const StqExpertInput& x, int x_div, void* out, StqRowsOut form,
                     cudaStream_t stream) {
    if (rows <= 0 || rows % kTile != 0 || k <= 0 || k % kTile != 0 || x_div <= 0 ||
        bank.widths == nullptr || x.codes == nullptr || x.scales == nullptr) {
        throw std::invalid_argument("stq_expert_rows: whole 16 x 16 tiles over a quantized input");
    }
    if (max_active <= 0 || pairs <= 0) { return; }
    Call c{};
    c.tiles         = bank.tiles;
    c.norms         = bank.norms;
    c.offsets       = bank.offsets;
    c.codes         = reinterpret_cast<const std::uint32_t*>(x.codes);
    c.scales        = x.scales;
    c.bounds        = routing.bounds;
    c.sorted        = routing.sorted;
    c.out           = static_cast<float*>(out);
    c.widths        = bank.widths->table();
    c.rows          = rows;
    c.k             = k;
    c.x_div         = x_div;
    c.form          = form;
    const int width = bank.widths->width();
    if (bank.widths->own_code()) {
        for (int i = 0; i < kWidths; ++i) {
            c.factors[i] = stq_expert_factor(kFormat[i], k, basis);
        }
        dispatch(width, [&]<int kBits>() { launch<kBits>(c, routing, max_active, pairs, stream); });
    } else {
        AnyCall any{c, bank.widths->any()};
        for (int i = 0; i < kRates; ++i) {
            any.factor_of[i] = stq_expert_factor(stq_format(kStqMinRate + 2 * i), k, basis);
        }
        if (width != 0) {
            any.one    = orbit::cuda::AnyWidth(width);
            any.factor = any.factor_of[rate_index(width)];
        }
        launch<kAny>(any, routing, max_active, pairs, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void stq_matrix_rows(const Weight& w, const StqExpertInput& x, int columns, void* out, bool bf16,
                     cudaStream_t stream) {
    if (!is_stq(w.qtype) || w.n <= 0 || w.n % kTile != 0 || w.k <= 0 || w.k % kTile != 0 ||
        x.codes == nullptr || x.scales == nullptr) {
        throw std::invalid_argument("stq_matrix_rows: whole 16 x 16 tiles over a quantized input");
    }
    if (columns <= 0) { return; }
    Call c{};
    c.codes            = reinterpret_cast<const std::uint32_t*>(x.codes);
    c.scales           = x.scales;
    c.out              = static_cast<float*>(out);
    c.rows             = w.n;
    c.k                = w.k;
    c.x_div            = 1;
    c.matrix           = w.qdata;
    c.matrix_norms     = w.scales;
    c.columns          = columns;
    c.form             = bf16 ? StqRowsOut::Bf16 : StqRowsOut::Fp32;
    const int bits     = stq_width(w.qtype);
    const float factor = stq_expert_factor(w.qtype, w.k, w.rpbh);
    if (orbit::has_own_code(bits)) {
        c.factors[width_index(bits)] = factor;
        dispatch(bits, [&]<int kBits>() { launch_matrix<kBits>(c, stream); });
    } else {
        AnyCall any{c};
        any.one    = orbit::cuda::AnyWidth(bits);
        any.factor = factor;
        launch_matrix<kAny>(any, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
