// ninfer::ops - decoded rows of OrbitQuant's STQ matrices (contract in orbit_rows.h).
#include "ops/linear/stq/orbit_rows.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ops/linear/stq/orbit_hadamard.cuh"

#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kThreads       = 256;
constexpr int kTwoCopyWidth  = 6144;  // two FP32 copies of a row in 48 KiB
constexpr int kMaxTableWidth = 12288; // one, beside the output's
constexpr int kMaxHalfWidth  = 8192;  // one and the low halves of another

// The width is an argument of the kernels, so one of each reads the tiles of every width.
struct Rows {
    const std::uint32_t* tiles; // [N / 16][K / 16][tile words]
    const __nv_bfloat16* norms; // [N]
    orbit::Format format;
    orbit::Codebook codebook;
    int k;
    float factor; // of a codebook value times its row's norm
};

// The codebook value of slot `slot` of a tile: orbit::decode_window of orbit::read_window.
__device__ __forceinline__ float decode_slot(const std::uint32_t* tile, const Rows& w, int slot) {
    const int second = slot & (w.format.values_per_window - 1); // the window's second value
    const int step   = slot >> (w.format.values_per_window - 1);
    const int words  = w.format.tile_words();
    int start        = w.format.end(step) - 16;
    if (start < 0) { start += 32 * words; }
    const int word = start >> 5, next = word + 1 == words ? 0 : word + 1;
    const std::uint32_t bits   = __funnelshift_l(tile[next], tile[word], start & 31);
    const std::uint32_t window = (bits >> 16) & ((1U << w.format.window_bits) - 1U);
    const std::uint32_t hash   = window * w.codebook.multiplier;
    return second
               ? orbit::half_sum(__funnelshift_l(hash, hash, w.codebook.turn) & w.codebook.masks[1])
               : orbit::half_sum(hash & w.codebook.masks[0]);
}

// Weights [row][input .. input + 3], `input` a multiple of four.
__device__ __forceinline__ float4 decode_four(const Rows& w, int row, int input) {
    const std::uint32_t* tile =
        w.tiles + (std::int64_t(row / orbit::kTile) * (w.k / orbit::kTile) + input / orbit::kTile) *
                      w.format.tile_words();
    const float scale = w.factor * __bfloat162float(w.norms[row]);
    const auto value  = [&](int i) {
        return scale *
               decode_slot(tile, w,
                           orbit::weight_slot(row % orbit::kTile, input % orbit::kTile + i));
    };
    return make_float4(value(0), value(1), value(2), value(3));
}

__global__ void decode_rows_kernel(Rows w, int group, int first, int count, std::int64_t fours,
                                   __nv_bfloat16* out) {
    const std::int64_t at = std::int64_t(blockIdx.x) * kThreads + threadIdx.x;
    if (at >= fours) { return; }
    const int row = int(at / (w.k / 4)), input = int(at % (w.k / 4)) * 4;
    const float4 v = decode_four(w, row / count * group + first + row % count, input);
    out += 4 * at;
    out[0] = __float2bfloat16(v.x);
    out[1] = __float2bfloat16(v.y);
    out[2] = __float2bfloat16(v.z);
    out[3] = __float2bfloat16(v.w);
}

// Shared memory holds a row's values and, up to kTwoCopyWidth values, those that a round scatters.
// A wider row scatters into its place in `out` and is read back for the next round: BF16 words hold
// the high halves of the FP32 values, whose low halves lie in shared memory.
template <class Out>
__global__ void table_rows_kernel(Rows w, RpbhInput basis, const std::int32_t* ids, Out* out,
                                  std::int64_t stride) {
    extern __shared__ float shared[];
    constexpr bool floats = std::is_same_v<Out, float>;
    const bool wide       = w.k > kTwoCopyWidth;
    out += std::int64_t(blockIdx.x) * stride;
    float* values = shared;
    float* turned = shared + w.k;
    const int row = ids[blockIdx.x];
    for (int i = 4 * int(threadIdx.x); i < w.k; i += 4 * kThreads) {
        const float4 v = decode_four(w, row, i);
        values[i]      = v.x;
        values[i + 1]  = v.y;
        values[i + 2]  = v.z;
        values[i + 3]  = v.w;
    }
    const float unit = rsqrtf(float(basis.block));
    // A round takes value j of its result from value permutation[j]; the last round is undone
    // first.
    for (int round = basis.rounds - 1; round >= 0; --round) {
        hadamard_blocks(values, w.k, basis.block);
        const std::int32_t* permutation = basis.permutation + std::int64_t(round) * w.k;
        const std::int8_t* signs        = basis.signs + std::int64_t(round) * w.k;
        if (wide && round == 0) {
            for (int j = int(threadIdx.x); j < w.k; j += kThreads) {
                const __nv_bfloat16 value =
                    __float2bfloat16(values[j] * unit * float(signs[j]));
                if constexpr (floats) {
                    out[permutation[j]] = __bfloat162float(value);
                } else {
                    out[permutation[j]] = value;
                }
            }
            return;
        }
        if (wide) {
            auto* const low = reinterpret_cast<unsigned short*>(turned);
            for (int j = int(threadIdx.x); j < w.k; j += kThreads) {
                const float value = values[j] * unit * float(signs[j]);
                const int to      = permutation[j];
                if constexpr (floats) {
                    out[to] = value;
                } else {
                    const std::uint32_t bits = __float_as_uint(value);
                    out[to]                  = __ushort_as_bfloat16((unsigned short)(bits >> 16));
                    low[to]                  = (unsigned short)bits;
                }
            }
            __syncthreads();
            for (int i = int(threadIdx.x); i < w.k; i += kThreads) {
                if constexpr (floats) {
                    values[i] = out[i];
                } else {
                    values[i] = __uint_as_float(
                        std::uint32_t(__bfloat16_as_ushort(out[i])) << 16 | low[i]);
                }
            }
            __syncthreads();
            continue;
        }
        for (int j = int(threadIdx.x); j < w.k; j += kThreads) {
            turned[permutation[j]] = values[j] * unit * float(signs[j]);
        }
        __syncthreads();
        float* const last = values;
        values            = turned;
        turned            = last;
    }
    for (int i = int(threadIdx.x); i < w.k; i += kThreads) {
        const __nv_bfloat16 value = __float2bfloat16(values[i]);
        if constexpr (floats) {
            out[i] = __bfloat162float(value);
        } else {
            out[i] = value;
        }
    }
}

Rows rows_of(const Weight& w) {
    if (!is_stq(w.qtype) || w.layout != QuantLayout::TrellisTiles || w.qdata == nullptr ||
        w.scales == nullptr || w.n <= 0 || w.k <= 0 || w.n % kTrellisTileRows != 0 ||
        w.k % kTrellisTileRows != 0) {
        throw std::invalid_argument("STQ rows: not a resident matrix of whole trellis tiles");
    }
    const int bits = stq_width(w.qtype);
    return {static_cast<const std::uint32_t*>(w.qdata),
            static_cast<const __nv_bfloat16*>(w.scales),
            orbit::format(bits),
            orbit::codebook_constants(bits),
            w.k,
            static_cast<float>(orbit::unit_scale(bits) / std::sqrt(double(w.k)) *
                               double(w.rpbh.code_scale))};
}

template <class Out>
void table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, Out* out,
                std::int64_t stride, cudaStream_t stream) {
    require_orbit_table(table);
    if (n <= 0) { return; }
    const bool halves = !std::is_same_v<Out, float> && table.rpbh.rounds > 1;
    if (ids == nullptr || out == nullptr || stride < table.k ||
        (halves && table.k > kMaxHalfWidth)) {
        throw std::invalid_argument("STQ rows: invalid output");
    }
    const std::size_t bytes = table.k <= kTwoCopyWidth ? 8 : halves ? 6 : 4; // of a value
    table_rows_kernel<Out><<<unsigned(n), kThreads, bytes * std::size_t(table.k), stream>>>(
        rows_of(table), table.rpbh, ids, out, stride);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void orbit_decode_rows(const Weight& w, std::int32_t group, std::int32_t first, std::int32_t count,
                       __nv_bfloat16* out, cudaStream_t stream) {
    const Rows rows = rows_of(w);
    if (group <= 0 || count <= 0 || first < 0 || first + count > group || w.n % group != 0 ||
        out == nullptr) {
        throw std::invalid_argument("STQ rows: invalid rows");
    }
    const std::int64_t fours = std::int64_t(w.n / group) * count * (w.k / 4);
    decode_rows_kernel<<<unsigned((fours + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        rows, group, first, count, fours, out);
    CUDA_CHECK(cudaGetLastError());
}

void require_orbit_table(const Weight& table) {
    (void)rows_of(table);
    const RpbhInput& basis = table.rpbh;
    if (basis.permutation == nullptr || basis.signs == nullptr || basis.rounds <= 0 ||
        basis.block <= 0 || table.k % basis.block != 0 || table.k > kMaxTableWidth) {
        throw std::invalid_argument(
            "STQ rows: a token table needs the RPBH basis of its rows, of at "
            "most 12288 values");
    }
}

void orbit_table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, float* out,
                      std::int64_t stride, cudaStream_t stream) {
    table_rows(table, ids, n, out, stride, stream);
}

void orbit_table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n,
                      __nv_bfloat16* out, std::int64_t stride, cudaStream_t stream) {
    table_rows(table, ids, n, out, stride, stream);
}

} // namespace ninfer::ops::detail
