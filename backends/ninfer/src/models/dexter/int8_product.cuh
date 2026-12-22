#pragma once

// Products of INT8 codes: out[token][m] = sum_k weight[m][k] * x[token][k], where every kGroup
// inputs of a matrix row and of an activation row carry one scale.
//
// GeForce cards multiply INT8 at several times the rate at which they accumulate BF16 products in
// FP32, and a code is half the bytes. A group's integer sum is exact; its FP32 value times the two
// scales joins the row's sum.

#include "core/device_launch.h"
#include "models/dexter/kernels.h"
#include "ops/common/device_route_lookup.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ninfer::models::dexter::kernels {

// 1.5 * 2^23: an integer n below 2^22 in magnitude added to its bits is the float 1.5 * 2^23 + n,
// so both conversions are one addition, at the full rate.
inline constexpr int kIntegerBits   = 0x4b400000;
inline constexpr float kIntegerBase = 12582912.0f;
static_assert(kGroup * 127 * 127 < (1 << 22));

// The codes of neighbouring values, a byte each: `value` times `steps`, rounded.
template <int N>
__device__ __forceinline__ std::uint32_t to_codes(const float (&value)[N], float steps) {
    static_assert(N == 2 || N == 4);
    unsigned bits[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        bits[i] = __float_as_uint(__fmaf_rn(value[i], steps, kIntegerBase));
    }
    if constexpr (N == 2) {
        return __byte_perm(bits[0], bits[1], 0x40) & 0xffffu;
    } else {
        return __byte_perm(__byte_perm(bits[0], bits[1], 0x40), __byte_perm(bits[2], bits[3], 0x40),
                           0x5410);
    }
}

// What rounding `value` to whole steps left, in 1 / kFineSteps of a step.
template <int N>
__device__ __forceinline__ std::uint32_t to_fine_codes(const float (&value)[N], float steps) {
    float rest[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float whole = __fmaf_rn(value[i], steps, kIntegerBase) - kIntegerBase;
        rest[i]           = __fmaf_rn(value[i], steps, -whole);
    }
    return to_codes(rest, float(kFineSteps));
}

// Writes four neighbouring values of row `row` at column `at`, a group's 64 in the sixteen lanes
// that share lane >> 4. `stride` is a row's width, `rows` the rows of the scales.
__device__ __forceinline__ void encode_group(const Int8Rows& out, int stride, int rows, int row,
                                             int at, const float (&value)[4], int lane) {
    static_assert(kGroup == 64);
    float peak =
        fmaxf(fmaxf(fabsf(value[0]), fabsf(value[1])), fmaxf(fabsf(value[2]), fabsf(value[3])));
#pragma unroll
    for (int step = 8; step > 0; step >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    }
    const float steps = peak > 0 ? 127.0f / peak : 0.0f;
    ops::store_vec(out.code + std::size_t(row) * stride + at, to_codes(value, steps));
    if (row >= out.fine_from) {
        ops::store_vec(out.fine + std::size_t(row - out.fine_from) * stride + at,
                       row >= out.fine_first ? to_fine_codes(value, steps) : 0u);
    }
    if ((lane & 15) == 0) {
        out.scale[std::size_t(at / kGroup) * rows + row] = peak * (1.0f / 127.0f);
    }
}

// How a block reads its operands: Stages stages in flight, each of Groups groups of inputs.
template <int Stages, int Groups>
struct Int8Ring {
    static constexpr int kStages = Stages, kGroups = Groups;
    static_assert(Groups == 1 || Groups == 2);
};

// What a block makes, Rows outputs of Tokens tokens, and what a warp of it makes. Blocks of rows
// with fine codes have a ring of their own; FineRing is void for rows without them. The scales come
// to shared memory with the codes, or just the tokens' do: then registers hold the matrix's, read a
// stage ahead.
enum class Staged { None, Tokens, Both };

template <int Rows, int Tokens, int WarpRows, int WarpTokens, int Blocks, Staged Scales, class Ring,
          class FineRing = void>
struct Int8Tile {
    using PlainRingType        = Ring;
    using FineRingType         = FineRing;
    static constexpr int kRows = Rows, kTokens = Tokens, kWarpRows = WarpRows,
                         kWarpTokens = WarpTokens, kBlocks = Blocks;
    static constexpr int kThreads    = Rows / WarpRows * (Tokens / WarpTokens) * 32;
    static constexpr bool kRowScales = Scales == Staged::Both, kFine = !std::is_void_v<FineRing>;
    static constexpr bool kTokenScales = Scales != Staged::None;

    // The codes of a stage: the matrix's, the tokens', and what rounding left of the tokens'.
    template <class R, bool Fine>
    static constexpr int kCodes = (Rows + (Fine ? 2 : 1) * Tokens) * R::kGroups * kGroup;
    template <class R, bool Fine>
    static constexpr int kRing =
        R::kStages * (kCodes<R, Fine> +
                      ((kTokenScales ? Tokens * 4 : 0) + (kRowScales ? Rows * 2 : 0)) * R::kGroups);

    [[nodiscard]] static constexpr int shared_bytes() {
        int bytes = Rows * Tokens * int(sizeof(float)); // the outputs
        if (kRing<Ring, false> > bytes) { bytes = kRing<Ring, false>; }
        if constexpr (kFine) {
            if (kRing<FineRing, true> > bytes) { bytes = kRing<FineRing, true>; }
        }
        return bytes;
    }

    static constexpr int kShared = shared_bytes();
    static_assert(Rows % WarpRows == 0 && Tokens % WarpTokens == 0 && kTile % Tokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0 && kShared <= 50 * 1024);
};

// A block runs over a ring of stages. Then the threads transpose the block through the shared
// memory, and `output` takes each token's outputs four at a time, all of one token's in
// neighbouring lanes:
//   output(row, first, token, chunk, lane): `row` points at the token's kRows values in shared
//   memory, the first of which is output `first`; the lane takes values [4 * chunk, 4 * chunk + 4)
//   of those it makes of them, one per Output::kOutputsPerValue.
//   output.finish<blocks, tokens, threads>(shared, first token, thread), if there is one: runs
//   last; `blocks` blocks make the outputs of the tokens.
// Fine rows add the sum of the fine codes after that of the codes.
template <int M, int K, class Tile, class Ring, bool fine, class Output>
__device__ __forceinline__ void int8_product_block(const Int8Rows& x, const Int8Matrix& weight,
                                                   const Output& output, int tokens, int m0,
                                                   int n0) {
    constexpr int Groups = Ring::kGroups, Stages = Ring::kStages;
    constexpr int BM = Tile::kRows, BN = Tile::kTokens, BK = Groups * kGroup;
    constexpr int WM = Tile::kWarpRows, WN = Tile::kWarpTokens, MT = WM / 16, NT = WN / 8;
    constexpr int Chunks = BK / 16, Steps = kGroup / 32, tiles = K / BK, Threads = Tile::kThreads;
    static_assert(M % BM == 0 && K % BK == 0);
    extern __shared__ __align__(16) std::uint8_t shared[];
    std::uint8_t* const a_s = shared;
    std::uint8_t* const b_s = a_s + Stages * BM * BK;
    std::uint8_t* const f_s = b_s + Stages * BN * BK;
    float* const b_scales =
        reinterpret_cast<float*>(shared + Stages * Tile::template kCodes<Ring, fine>);
    __half* const a_scales = reinterpret_cast<__half*>(b_scales + Stages * BN * Groups);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int wm = warp / (BN / WN) * WM, wn = warp % (BN / WN) * WN;
    // Eight neighbouring rows lie in different banks of a chunk: rows of 128 or of 64 bytes.
    const auto swizzled = [](int row, int chunk) {
        return (chunk ^ (Groups == 2 ? row & 7 : (row >> 1) & 3)) * 16;
    };
    const auto stage_tokens = [&](std::uint8_t* to, const std::int8_t* codes) {
#pragma unroll 1
        for (int i = tid; i < BN * Chunks; i += Threads) {
            const int row = i / Chunks, chunk = i - row * Chunks;
            ops::cp_async<16, ops::Cache::cg>(to + row * BK + swizzled(row, chunk),
                                              codes + std::size_t(row) * K + chunk * 16);
        }
    };
    const auto stage = [&](int slot, int tile) {
#pragma unroll 1
        for (int i = tid; i < BM * Chunks; i += Threads) {
            const int row = i / Chunks, chunk = i - row * Chunks;
            ops::cp_async<16, ops::Cache::cg>(a_s + (slot * BM + row) * BK + swizzled(row, chunk),
                                              weight.code + std::size_t(m0 + row) * K + tile * BK +
                                                  chunk * 16);
        }
        stage_tokens(b_s + slot * BN * BK, x.code + std::size_t(n0) * K + tile * BK);
        if constexpr (fine) {
            stage_tokens(f_s + slot * BN * BK,
                         x.fine + std::size_t(n0 - x.fine_from) * K + tile * BK);
        }
        if constexpr (Tile::kRowScales) {
#pragma unroll 1
            for (int row = tid; row < BM; row += Threads) {
                const __half* const from =
                    weight.scale + std::size_t(m0 + row) * (K / kGroup) + tile * Groups;
                __half* const to = a_scales + (slot * BM + row) * Groups;
                if constexpr (Groups == 2) {
                    ops::cp_async<4, ops::Cache::ca>(to, from);
                } else {
                    *to = *from;
                }
            }
        }
        if constexpr (Tile::kTokenScales) {
#pragma unroll 1
            for (int i = tid; i < BN / 4 * Groups; i += Threads) {
                const int g = i / (BN / 4), at = i % (BN / 4) * 4;
                ops::cp_async<16, ops::Cache::cg>(
                    b_scales + (slot * Groups + g) * BN + at,
                    x.scale + std::size_t(tile * Groups + g) * tokens + n0 + at);
            }
        }
    };
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        stage(slot, slot);
        ops::cp_commit();
    }

    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_chunk = lane >> 4;
    const int b_row = lane & 7, b_chunk = (lane >> 3) & 1;

    struct RowScales {
        __half at[Groups][MT][2];
    };

    const auto row_scales = [&](int slot, int tile) {
        RowScales out;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
            for (int i = 0; i < MT * 2; ++i) {
                const int row = wm + i * 8 + gid;
                out.at[g][i / 2][i % 2] =
                    Tile::kRowScales
                        ? a_scales[(slot * BM + row) * Groups + g]
                        : weight.scale[std::size_t(m0 + row) * (K / kGroup) + tile * Groups + g];
            }
        }
        return out;
    };
    RowScales next;
    if constexpr (!Tile::kRowScales) { next = row_scales(0, 0); }
    float sum[MT][NT][4] = {};
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot    = tile % Stages;
        const auto arrive = [&] {
            if (tile + Stages <= tiles) {
                ops::cp_wait<Stages - 1>();
            } else {
                ops::cp_wait<0>();
            }
            __syncthreads();
        };
        RowScales a_scale;
        if constexpr (!Tile::kRowScales) {
            a_scale = next;
            if (tile + 1 < tiles) { next = row_scales(0, tile + 1); }
        }
        arrive();
        if constexpr (Tile::kRowScales) { a_scale = row_scales(slot, tile); }
        float2 b_scale[Groups][NT];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int row = wn + j * 8 + 2 * lid;
                b_scale[g][j] = ops::load_vec<float2>(
                    Tile::kTokenScales
                        ? b_scales + (slot * Groups + g) * BN + row
                        : x.scale + std::size_t(tile * Groups + g) * tokens + n0 + row);
            }
        }
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            int part[MT][NT][4];
            const auto each = [&](auto&& what) {
#pragma unroll
                for (int i = 0; i < MT; ++i) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) { what(i, j, c); }
                    }
                }
            };
            const auto accumulate = [&](const std::uint8_t* tokens_s) {
#pragma unroll
                for (int step = g * Steps; step < (g + 1) * Steps; ++step) {
                    unsigned a[MT][4], b[NT][2];
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int row = wm + i * 16 + a_row;
                        ops::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                                         ops::smem_addr(a_s + (slot * BM + row) * BK +
                                                        swizzled(row, step * 2 + a_chunk)));
                    }
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int row = wn + j * 8 + b_row;
                        ops::ldmatrix_x2(b[j][0], b[j][1],
                                         ops::smem_addr(tokens_s + (slot * BN + row) * BK +
                                                        swizzled(row, step * 2 + b_chunk)));
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
#pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            ops::mma_s8(part[i][j][0], part[i][j][1], part[i][j][2], part[i][j][3],
                                        a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                        }
                    }
                }
            };
            const auto add = [&](const std::uint8_t* tokens_s, float steps) {
                each([&](int i, int j, int c) { part[i][j][c] = kIntegerBits; });
                accumulate(tokens_s);
                each([&](int i, int j, int c) {
                    const float scale = __half2float(a_scale.at[g][i][c >> 1]) *
                                        (c & 1 ? b_scale[g][j].y : b_scale[g][j].x);
                    sum[i][j][c] = __fmaf_rn((__int_as_float(part[i][j][c]) - kIntegerBase) * steps,
                                             scale, sum[i][j][c]);
                });
            };
            add(b_s, 1.0f);
            if constexpr (fine) { add(f_s, 1.0f / float(kFineSteps)); }
        }
        __syncthreads();
        if (tile + Stages < tiles) {
            stage(slot, tile + Stages);
            ops::cp_commit();
        }
    }

    float* const turned = reinterpret_cast<float*>(shared);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                turned[(wn + j * 8 + 2 * lid + (c & 1)) * BM + wm + i * 16 + (c >> 1) * 8 + gid] =
                    sum[i][j][c];
            }
        }
    }
    __syncthreads();
    constexpr int chunks = BM / Output::kOutputsPerValue / 4;
#pragma unroll
    for (int i = tid; i < BN * chunks; i += Threads) {
        const int token = i / chunks;
        output(turned + token * BM, m0, n0 + token, i - token * chunks, lane);
    }
    if constexpr (requires { output.template finish<M / BM, BN, Threads>(turned, n0, tid); }) {
        output.template finish<M / BM, BN, Threads>(turned, n0, tid);
    }
}

// The streaming multiprocessors of the current device.
inline int multiprocessors() {
    static std::array<std::atomic<int>, 16> known{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    const auto slot = std::size_t(device) < known.size() ? &known[std::size_t(device)] : nullptr;
    int count       = slot != nullptr ? slot->load(std::memory_order_relaxed) : 0;
    if (count == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        if (slot != nullptr) { slot->store(count, std::memory_order_relaxed); }
    }
    return count;
}

template <int M, int K, class Tile, class Output, bool Banded>
__global__ void __launch_bounds__(Tile::kThreads, Tile::kBlocks)
    int8_product_kernel(Int8Rows x, Int8Matrix weight, Output output, int tokens) {
    constexpr int columns = M / Tile::kRows;
    const int block = int(blockIdx.x);
    int column, tile;
    if constexpr (Banded) {
        // Visit the token tiles of one weight tile together. Limit each band to 16 tiles
        // and 1 MiB of activation codes. The last band can have fewer tiles.
        constexpr int capacity = (1024 * 1024) / (Tile::kTokens * K);
        static_assert(capacity > 0);
        constexpr int width = capacity < 16 ? capacity : 16;
        const int band      = block / (columns * width);
        const int first     = band * width;
        const int length    = min(width, tokens / Tile::kTokens - first);
        const int offset    = block - first * columns;
        column              = offset / length;
        tile                = first + offset % length;
    } else {
        // Launch all blocks for the last tokens first. Their fine codes take longer.
        column = blockIdx.x % columns;
        tile   = block / columns;
    }
    const int m0 = column * Tile::kRows;
    const int n0 = tokens - (tile + 1) * Tile::kTokens;
    if constexpr (Tile::kFine) {
        if (n0 >= x.fine_from) {
            int8_product_block<M, K, Tile, typename Tile::FineRingType, true>(x, weight, output,
                                                                              tokens, m0, n0);
            return;
        }
    }
    int8_product_block<M, K, Tile, typename Tile::PlainRingType, false>(x, weight, output, tokens,
                                                                        m0, n0);
}

template <int M, int K, class Tile, class Output>
void int8_product_over(const Int8Rows& x, const Int8Matrix& weight, const Output& output, int count,
                       cudaStream_t stream) {
    auto kernel = int8_product_kernel<M, K, Tile, Output, false>;
    if constexpr (M * K > 2 * 1024 * 1024) {
        // Keep short passes on the original kernel, including a cached cursor step.
        if (count > 4 * kTile &&
            ops::device_route_schedule("dexter_int8_product", count) == "banded") {
            kernel = int8_product_kernel<M, K, Tile, Output, true>;
        }
    }
    constexpr int shared  = Tile::kShared;
    if constexpr (shared > 48 * 1024) { ninfer::raise_dynamic_shared_memory(kernel, shared); }
    kernel<<<M / Tile::kRows*(count / Tile::kTokens), Tile::kThreads, shared, stream>>>(
        x, weight, output, count);
}

// Launches the product over the tile that suits its size on this card. Wide tiles read the operands
// the fewest times. The few blocks they make of a matrix of few rows would leave processors idle
// and wait for the slowest one. Fine says the rows have fine codes.
template <int M, int K, bool Fine, class Output>
void int8_product(const Int8Rows& x, const Int8Matrix& weight, const Output& output, int rows,
                  cudaStream_t stream) {
    const int count = tiled(rows);
    if constexpr (M == geometry::kHidden) {
        using Small           = Int8Tile<64, 32, 16, 16, 2, Staged::Both, Int8Ring<2, 2>,
                                         std::conditional_t<Fine, Int8Ring<2, 2>, void>>;
        using Half            = Int8Tile<64, 64, 32, 32, 4, Staged::None, Int8Ring<2, 2>>;
        const int half_blocks = M / Half::kRows * (count / Half::kTokens);
        if (Fine || half_blocks * 2 <= multiprocessors() * 3) {
            int8_product_over<M, K, Small>(x, weight, output, count, stream);
        } else {
            int8_product_over<M, K, Half>(x, weight, output, count, stream);
        }
    } else {
        using Wide = Int8Tile<128, 64, 32, 32, 2, Staged::Tokens, Int8Ring<2, 2>,
                              std::conditional_t<Fine, Int8Ring<2, 1>, void>>;
        int8_product_over<M, K, Wide>(x, weight, output, count, stream);
    }
}

} // namespace ninfer::models::dexter::kernels
