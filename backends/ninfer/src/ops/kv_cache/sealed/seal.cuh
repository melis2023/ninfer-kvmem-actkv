#pragma once

// Sealing: an edge page's 64 INT8 rows of one role and KV head to the bytes of a sealed page
// (format.h), in two kernels' bodies. Every number follows from the stored INT8 rows alone, in one
// order of operations, so sealing a page again writes the same bytes.

#include "ops/common/warp.cuh"
#include "ops/kv_cache/sealed/format.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

namespace ninfer::ops::sealed {

// A page's value before sealing: the edge code times its row's stored scale.
template <int D, bool Values, ValueOrder Order>
__device__ __forceinline__ float edge_value(const std::uint8_t* source, int row, int dimension) {
    const int at =
        Values ? decoded_value_byte(Order, D, row, dimension) : decoded_key_byte(D, row, dimension);
    const auto* scale = reinterpret_cast<const __nv_bfloat16*>(source + kPageRows * D);
    return static_cast<float>(static_cast<int>(source[at]) - kByteBias) *
           __bfloat162float(scale[row_scale_index(row)]);
}

// The block means and the scales: a CTA of D threads, one a dimension.
template <int D, int Bits, bool Values, ValueOrder Order>
__device__ __forceinline__ void seal_statistics(const std::uint8_t* __restrict__ source,
                                                std::uint8_t* __restrict__ page) {
    using Layout         = SealedPage<Bits>;
    constexpr int W      = D / 32;
    const int d          = static_cast<int>(threadIdx.x);
    const int lane       = d & 31;
    const int warp       = d >> 5;
    constexpr float Step = Bits == 4 ? Code4::Step : Code2::Step;
    __shared__ float partial[W][kPageRows];
    __shared__ float block_scale[kBlocks];

    float mean[kBlocks];
#pragma unroll
    for (int block = 0; block < kBlocks; ++block) {
        float total = 0.0F;
#pragma unroll 4
        for (int i = 0; i < kBlockRows; ++i) {
            total += edge_value<D, Values, Order>(source, block * kBlockRows + i, d);
        }
        mean[block]        = total * (1.0F / kBlockRows);
        const float widest = warp_max(fabsf(mean[block]));
        if (lane == 0) { partial[warp][block] = widest; }
    }
    __syncthreads();
    auto* mean_scale = reinterpret_cast<__nv_bfloat16*>(page + Layout::mean_scales_at(D));
    if (d < kBlocks) {
        float widest = 0.0F;
#pragma unroll
        for (int w = 0; w < W; ++w) { widest = fmaxf(widest, partial[w][d]); }
        const __nv_bfloat16 stored = __float2bfloat16_rn(widest / 7.0F);
        mean_scale[d]              = stored;
        block_scale[d]             = __bfloat162float(stored);
    }
    __syncthreads();

    // The two nibbles of a byte belong to dimensions 16 (keys) or 8 (values) apart.
    constexpr int Pair = Values ? 8 : 16;
    float taken[kBlocks];
#pragma unroll
    for (int block = 0; block < kBlocks; ++block) {
        const float scale = block_scale[block];
        const int code =
            scale > 0.0F ? max(0, min(15, __float2int_rn(mean[block] / scale) + 8)) : 8;
        taken[block]    = scale * static_cast<float>(code - 8);
        const int other = __shfl_xor_sync(kFullWarpMask, code, Pair);
        const int nibble =
            Values ? value_mean_nibble(Order, D, block, d) : key_mean_nibble(D, block, d);
        if ((nibble & 1) == 0) {
            page[Layout::means_at(D) + (nibble >> 1)] =
                static_cast<std::uint8_t>(code | (other << 4));
        }
    }
#pragma unroll 4
    for (int row = 0; row < kPageRows; ++row) {
        const float residual =
            edge_value<D, Values, Order>(source, row, d) - taken[row / kBlockRows];
        const float squares = warp_sum(residual * residual);
        if (lane == 0) { partial[warp][row] = squares; }
    }
    __syncthreads();
    if (d < kPageRows) {
        float squares = 0.0F;
#pragma unroll
        for (int w = 0; w < W; ++w) { squares += partial[w][d]; }
        auto* row_scale = reinterpret_cast<__nv_bfloat16*>(page + Layout::row_scales_at(D));
        row_scale[row_scale_index(d)] =
            __float2bfloat16_rn(sqrtf(squares * (1.0F / static_cast<float>(D))) * Step);
    }
}

namespace detail {

// The cheapest symbol P before symbol X, over P in order; ties keep the first.
template <class Code, int X, int P>
__device__ __forceinline__ void trellis_branch(const float (&cost)[kTrellisStates],
                                               const float (&z)[Code::Symbol], float& best,
                                               unsigned& from) {
    constexpr float first = static_cast<float>(code_value<Code>(X, P, 0));
    float total           = __fmaf_rn(z[0] - first, z[0] - first, cost[P]);
    if constexpr (Code::Symbol == 2) {
        constexpr float second = static_cast<float>(code_value<Code>(X, P, 1));
        total                  = __fmaf_rn(z[1] - second, z[1] - second, total);
    }
    if (P == 0 || total < best) {
        best = total;
        from = P;
    }
}

template <class Code, int X, int... P>
__device__ __forceinline__ void trellis_state(const float (&cost)[kTrellisStates],
                                              const float (&z)[Code::Symbol], float& best,
                                              unsigned& from, std::integer_sequence<int, P...>) {
    (trellis_branch<Code, X, P>(cost, z, best, from), ...);
}

// One symbol: `cost` moves on, and the result holds each state's best predecessor, four bits each.
template <class Code, int... X>
__device__ __forceinline__ std::uint64_t trellis_symbol(float (&cost)[kTrellisStates],
                                                        const float (&z)[Code::Symbol],
                                                        std::integer_sequence<int, X...>) {
    float next[kTrellisStates];
    unsigned from[kTrellisStates];
    (trellis_state<Code, X>(cost, z, next[X], from[X],
                            std::make_integer_sequence<int, kTrellisStates>{}),
     ...);
    unsigned low = 0, high = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        low |= from[i] << (4 * i);
        high |= from[8 + i] << (4 * i);
    }
#pragma unroll
    for (int i = 0; i < kTrellisStates; ++i) { cost[i] = next[i]; }
    return (static_cast<std::uint64_t>(high) << 32) | low;
}

} // namespace detail

// The codes of 32 chains, one a thread, once seal_statistics has written the page's scales. The
// trellis is tail-biting: a free pass over the symbols around the chain's ends picks the symbol
// that stands before the first one, and a pass that starts and ends there codes the chain.
template <int D, int Bits, bool Values, ValueOrder Order>
__device__ __forceinline__ void seal_codes(const std::uint8_t* __restrict__ source,
                                           std::uint8_t* __restrict__ page, int first_chain) {
    using Code            = std::conditional_t<Bits == 4, Code4, Code2>;
    using Layout          = SealedPage<Bits>;
    constexpr int Symbols = kChainValues / Code::Symbol;
    constexpr int Free    = 8;
    const int lane        = static_cast<int>(threadIdx.x);
    const int chain       = first_chain + lane;
    __shared__ float value[kChainValues][kLanes];
    __shared__ std::uint64_t from[Symbols][kLanes];

    const auto* mean_scale =
        reinterpret_cast<const __nv_bfloat16*>(page + Layout::mean_scales_at(D));
    const auto* row_scale = reinterpret_cast<const __nv_bfloat16*>(page + Layout::row_scales_at(D));
    for (int symbol = 0; symbol < Symbols; ++symbol) {
#pragma unroll
        for (int e = 0; e < Code::Symbol; ++e) {
            const ChainValue at = Values ? value_chain_value<Code>(chain, symbol, e)
                                         : key_chain_value<Code>(D, chain, symbol, e);
            const int block     = at.row / kBlockRows;
            const int nibble    = Values ? value_mean_nibble(Order, D, block, at.dimension)
                                         : key_mean_nibble(D, block, at.dimension);
            const int pair      = page[Layout::means_at(D) + (nibble >> 1)];
            const int code      = (nibble & 1) == 0 ? pair & 15 : pair >> 4;
            const float taken = __bfloat162float(mean_scale[block]) * static_cast<float>(code - 8);
            const float scale = __bfloat162float(row_scale[row_scale_index(at.row)]);
            const float residual =
                edge_value<D, Values, Order>(source, at.row, at.dimension) - taken;
            value[symbol * Code::Symbol + e][lane] = scale > 0.0F ? residual / scale : 0.0F;
        }
    }
    const auto states = std::make_integer_sequence<int, kTrellisStates>{};
    const auto load   = [&](int symbol, float (&z)[Code::Symbol]) {
#pragma unroll
        for (int e = 0; e < Code::Symbol; ++e) { z[e] = value[symbol * Code::Symbol + e][lane]; }
    };

    float cost[kTrellisStates] = {};
#pragma unroll 1
    for (int i = 0; i < 2 * Free; ++i) {
        float z[Code::Symbol];
        load((Symbols - Free + i) % Symbols, z);
        from[i][lane] = detail::trellis_symbol<Code>(cost, z, states);
    }
    unsigned state = 0;
    float least    = cost[0];
#pragma unroll
    for (int i = 1; i < kTrellisStates; ++i) {
        if (cost[i] < least) {
            least = cost[i];
            state = static_cast<unsigned>(i);
        }
    }
#pragma unroll 1
    for (int i = 2 * Free - 1; i >= Free; --i) {
        state = static_cast<unsigned>(from[i][lane] >> (4 * state)) & 15u;
    }

#pragma unroll
    for (int i = 0; i < kTrellisStates; ++i) {
        cost[i] = static_cast<unsigned>(i) == state ? 0.0F : 1e30F;
    }
#pragma unroll 1
    for (int symbol = 0; symbol < Symbols; ++symbol) {
        float z[Code::Symbol];
        load(symbol, z);
        from[symbol][lane] = detail::trellis_symbol<Code>(cost, z, states);
    }
    unsigned word[Code::Words] = {};
#pragma unroll
    for (int nibble = 7; nibble >= 0; --nibble) {
#pragma unroll
        for (int step = Code::Words - 1; step >= 0; --step) {
            word[step] |= state << (4 * nibble);
            state =
                static_cast<unsigned>(from[nibble * Code::Words + step][lane] >> (4 * state)) & 15u;
        }
    }
    auto* codes = reinterpret_cast<std::uint32_t*>(page);
#pragma unroll
    for (int step = 0; step < Code::Words; ++step) {
        codes[Values ? value_chain_word<Code>(Order, D, chain, step)
                     : key_chain_word<Code>(chain, step)] = word[step];
    }
}

// The bodies over a run-time shape: body<D, Bits, Values, Order>() for the kernels that exist. The
// Runs order is that of sparse attention's values, of head dimension 256.
template <class Body>
__host__ bool with_seal_shape(int head_dim, int bits, bool values, ValueOrder order, Body&& body) {
    const bool runs = values && order == ValueOrder::Runs;
    const auto role = [&]<int D, int Bits>() {
        if (!values) {
            body.template operator()<D, Bits, false, ValueOrder::Fragments>();
        } else if constexpr (D == 256) {
            if (runs) {
                body.template operator()<D, Bits, true, ValueOrder::Runs>();
            } else {
                body.template operator()<D, Bits, true, ValueOrder::Fragments>();
            }
        } else {
            body.template operator()<D, Bits, true, ValueOrder::Fragments>();
        }
    };
    const auto code = [&]<int D>() {
        if (bits == 4) {
            role.template operator()<D, 4>();
        } else {
            role.template operator()<D, 2>();
        }
    };
    if (bits != 4 && bits != 2) { return false; }
    if (head_dim == 256) {
        code.template operator()<256>();
    } else if (head_dim == 128 && !runs) {
        code.template operator()<128>();
    } else {
        return false;
    }
    return true;
}

} // namespace ninfer::ops::sealed
