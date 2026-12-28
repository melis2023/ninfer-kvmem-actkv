// ninfer::ops - the decode form of the MoE over OrbitQuant's STQ experts (contract in
// ops/moe_experts/stq_decode.h). The decoder of a tile and the transform of the rotation are
// OrbitQuant's (orbitquant/stq_tile.cuh, orbitquant/rpbh_cells.cuh).
#include "ops/moe_experts/stq_decode.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "core/qtype.h"
#include "core/weight.h"
#include "ops/common/device_tier.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/math.cuh"
#include "ops/common/silu.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/moe_experts/stq_rows.h"

#include <orbitquant/rpbh_cells.cuh>
#include <orbitquant/stq.h>
#include <orbitquant/stq_tile.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kTile  = orbit::kTile;
constexpr int kGroup = 4; // tiles whose words a lane has in flight together

constexpr int kWidths            = 7;
constexpr QType kFormat[kWidths] = {
    QType::STQ1_5_ROW_BF16, QType::STQ1_75_ROW_BF16, QType::STQ2_ROW_BF16, QType::STQ2_5_ROW_BF16,
    QType::STQ3_ROW_BF16,   QType::STQ4_ROW_BF16,    QType::STQ5_ROW_BF16};

// The place in kFormat of a width as the library names it (stq_width).
__host__ __device__ constexpr int width_index(int bits) {
    return bits == 24   ? 0
           : bits == 28 ? 1
           : bits == 2  ? 2
           : bits == 40 ? 3
           : bits == 3  ? 4
           : bits == 4  ? 5
                        : 6;
}

// Calls BODY with a width as a constant: every width that has a decoder of its own.
#define NINFER_STQ_SWITCH(BITS, BODY)                                                              \
    switch (BITS) {                                                                                \
    case 24:                                                                                       \
        BODY(24);                                                                                  \
        break;                                                                                     \
    case 28:                                                                                       \
        BODY(28);                                                                                  \
        break;                                                                                     \
    case 40:                                                                                       \
        BODY(40);                                                                                  \
        break;                                                                                     \
    case 3:                                                                                        \
        BODY(3);                                                                                   \
        break;                                                                                     \
    case 4:                                                                                        \
        BODY(4);                                                                                   \
        break;                                                                                     \
    case 5:                                                                                        \
        BODY(5);                                                                                   \
        break;                                                                                     \
    default:                                                                                       \
        BODY(2);                                                                                   \
        break;                                                                                     \
    }

// The decoders of stq_rows.cu's few_pairs: a lane decodes on its own from sm_80 on except at 4
// bits.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <int kBits>
using Window = orbit::cuda::WarpWindow<kBits>;
#else
template <int kBits>
using Window =
    std::conditional_t<kBits == 4, orbit::cuda::WarpWindow<kBits>, orbit::cuda::LaneWindow<kBits>>;
#endif

// One matrix, or one expert's.
struct Matrix {
    const std::uint32_t* tiles = nullptr;
    const __nv_bfloat16* norms = nullptr;
    float factor               = 0;
    int bits                   = 0;
};

// The matrices of a layer's experts: a table entry points at the tiles, their norms lie `norms`
// bytes behind them.
struct Bank {
    const void* const* tiles   = nullptr;
    const void* const* norms   = nullptr;
    const std::uint8_t* widths = nullptr; // of each expert, where they differ
    float factors[kWidths]     = {};
    int width                  = 0;

    __device__ __forceinline__ Matrix of(int e) const {
        Matrix m;
        m.tiles = static_cast<const std::uint32_t*>(tiles[e]);
        m.norms = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const char*>(m.tiles) + reinterpret_cast<std::uintptr_t>(norms[e]));
        m.bits   = widths != nullptr ? widths[e] : width;
        m.factor = factors[width_index(m.bits)];
        return m;
    }
};

// What an up block of a slot leaves for the down blocks: the expert's down rows and its pairs. The
// slots of a call are its pairs, an expert's first one listing them all, and then the shared
// expert.
struct alignas(16) Record {
    Matrix down;
    int n = 0;
    int pairs[kStqDecodeTokens];
    int padding = 0;
};

static_assert(sizeof(Record) == 64);

struct Input {
    const std::uint32_t* codes = nullptr; // [columns][k / 4]
    const float* scales        = nullptr;
};

struct UpCall {
    Bank gate_up, down;
    Matrix shared[3]; // gate, up, down
    const std::int32_t* ids = nullptr;
    Input input, shared_input;
    float* out      = nullptr; // [pairs + tokens][2 * rows]
    Record* records = nullptr;
    int rows = 0, k = 0, top = 0, pairs = 0;
    bool missing = false;
};

constexpr int kUpWarps = 8;
constexpr int kColumns = 4; // that share a decoded tile

// The tiles of a group of up_rows, and whether the next group is on its way while one is
// multiplied. Pascal takes 211 us instead of 254 for a call of one token with fewer registers
// (Tesla P40).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
template <int kC>
inline constexpr int kUpGroup = kC == 1 ? 2 : kGroup;
template <int kC>
inline constexpr bool kUpAhead = false;
#else
template <int kC>
inline constexpr int kUpGroup = kGroup;
template <int kC>
inline constexpr bool kUpAhead = kC == 1;
#endif

// The words of a group of tiles in kB bands and a lane's halves of their inputs for kC columns.
template <int kC, int kB>
struct Group {
    uint2 words[kB][kUpGroup<kC>];
    uint2 x[kC][kUpGroup<kC>];
};

// kB bands of sixteen rows of one matrix for the columns inputs[0 .. n) of x: out[at[j]][r]. Eight
// warps share the tiles.
template <int kBits, int kC, int kB>
__device__ __forceinline__ void
up_rows(const Matrix& m, int band, int k, const Input& input, const int* inputs, const int* pairs,
        int n, float* out, int out_rows, int first_row, int (&partial)[kUpWarps][kColumns][kTile]) {
    constexpr int kWords = orbit::format(kBits).tile_words(), kEach = kUpGroup<kC>;
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32, column = lane % 4;
    const int tiles = k / kTile, last = tiles - 1, groups = (tiles + kEach - 1) / kEach;
    const Window<kBits> window(lane);
    const auto* own            = m.tiles + std::int64_t(band) * tiles * kWords;
    const std::uint32_t halves = column % 2 ? 0x7632U : 0x5410U;
    // The norm a thread needs at the end, on its way meanwhile.
    const float norm = __bfloat162float(m.norms[band * kTile + thread % (kB * kTile)]);
    for (int first = 0; first < n; first += kC) {
        const int some = min(kC, n - first);
        const std::uint32_t* at[kC];
#pragma unroll
        for (int j = 0; j < kC; ++j) {
            at[j] =
                input.codes + std::int64_t(inputs[first + min(j, some - 1)]) * (k / 4) + column / 2;
        }
        const auto load = [&](Group<kC, kB>& g, int group) {
#pragma unroll
            for (int b = 0; b < kB; ++b) {
#pragma unroll
                for (int i = 0; i < kEach; ++i) {
                    const int t   = min(group * kEach + i, last);
                    g.words[b][i] = window.words(own + (b * tiles + t) * kWords);
                }
            }
#pragma unroll
            for (int j = 0; j < kC; ++j) {
#pragma unroll
                for (int i = 0; i < kEach; ++i) {
                    const int t = min(group * kEach + i, last);
                    g.x[j][i]   = make_uint2(at[j][4 * t], at[j][4 * t + 2]);
                    if (group * kEach + i > last) { g.x[j][i] = make_uint2(0, 0); }
                }
            }
        };
        int sums[kB * kC][2];
#pragma unroll
        for (int j = 0; j < kB * kC; ++j) { sums[j][0] = sums[j][1] = 0; }
        constexpr bool kAhead = kUpAhead<kC>;
        Group<kC, kB> now, next;
        if constexpr (kAhead) { load(next, min(warp, groups - 1)); }
        for (int g = warp; g < groups; g += kUpWarps) {
            if constexpr (kAhead) {
                now = next;
                load(next, min(g + kUpWarps, groups - 1));
            } else {
                load(now, g);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
#pragma unroll
                for (int i = 0; i < kEach; ++i) {
                    const uint2 w = window.codes(now.words[b][i]);
#pragma unroll
                    for (int j = 0; j < kC; ++j) {
                        int (&sum)[2] = sums[b * kC + j];
                        const int x   = int(__byte_perm(now.x[j][i].x, now.x[j][i].y, halves));
                        sum[0]        = orbit::cuda::dot4(x, int(w.x), sum[0]);
                        sum[1]        = orbit::cuda::dot4(x, int(w.y), sum[1]);
                    }
                }
            }
        }
        if (first > 0) { __syncthreads(); } // the previous columns' sums have been read
#pragma unroll
        for (int j = 0; j < kB * kC; ++j) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int sum = sums[j][half];
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
                sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 2);
                if (column == 0) { partial[warp][j][lane / 4 + 8 * half] = sum; }
            }
        }
        __syncthreads();
        if (thread < some * kB * kTile) {
            const int j = thread / (kB * kTile), at_row = thread % (kB * kTile);
            const int b = at_row / kTile, row = at_row % kTile;
            int sum = 0;
#pragma unroll
            for (int w = 0; w < kUpWarps; ++w) { sum += partial[w][b * kC + j][row]; }
            const float scaled =
                __fmul_rn(__fmul_rn(float(sum), input.scales[inputs[first + j]]), norm);
            out[std::int64_t(pairs[first + j]) * out_rows + first_row + at_row] =
                __fmul_rn(scaled, m.factor);
        }
    }
}

// Block (x, y): rows [16 x, 16 x + 16) of the [gate; up] matrix of slot y's expert. The slots after
// the pairs are the shared expert's, whose gate and up are matrices of their own. kC: 1 in a call
// of one token, whose blocks take kOneBands bands, three of them on a multiprocessor (RTX
// 4090: 14.6 us where one band and four blocks took 16.0).
constexpr int kOneBands = 2;

template <int kC>
__global__ void __launch_bounds__(kUpWarps * 32, kC == 1 ? 3 : 2) stq_decode_up_kernel(UpCall c) {
    ninfer::pdl::arch_enter();
    __shared__ int partial[kUpWarps][kColumns][kTile];
    __shared__ int pairs[kStqDecodeTokens], inputs[kStqDecodeTokens], count;
    const int slot = int(blockIdx.y), lane = int(threadIdx.x) % 32;
    const bool shared = slot >= c.pairs;
    const int e       = shared ? 0 : c.ids[slot];
    int n             = 0;
    if constexpr (kC == 1) {
        n = shared || e >= 0 ? 1 : 0;
        if (threadIdx.x == 0) {
            pairs[0]  = slot;
            inputs[0] = 0;
        }
    } else if (threadIdx.x < 32) {
        if (shared) {
            n = c.pairs / c.top;
            if (lane < n) {
                pairs[lane]  = c.pairs + lane;
                inputs[lane] = lane;
            }
        } else if (e >= 0) {
            bool listed = false; // by an earlier slot
            for (int base = 0; base < slot; base += 32) {
                const int q = base + lane;
                listed |= __any_sync(0xFFFFFFFFU, q < slot && c.ids[q] == e) != 0;
            }
            for (int base = slot; base < c.pairs && !listed; base += 32) {
                const int q          = base + lane;
                const bool mine      = q < c.pairs && c.ids[q] == e;
                const unsigned found = __ballot_sync(0xFFFFFFFFU, mine);
                const int at         = n + __popc(found & ((1U << lane) - 1U));
                if (mine && at < kStqDecodeTokens) {
                    pairs[at]  = q;
                    inputs[at] = q / c.top;
                }
                n += __popc(found);
            }
        }
        if (lane == 0) { count = min(n, kStqDecodeTokens); }
    }
    __syncthreads();
    if constexpr (kC != 1) { n = count; }
    if (blockIdx.x == 0 && threadIdx.x < 32 && (n > 0 || !c.missing)) {
        Record& record = c.records[slot];
        if (lane < n) { record.pairs[lane] = pairs[lane]; }
        if (lane == 0) {
            record.n = n;
            if (n > 0) { record.down = shared ? c.shared[2] : c.down.of(e); }
        }
    }
    if (n == 0) { return; }
    constexpr int kB = kC == 1 ? kOneBands : 1;
    const int band = int(blockIdx.x) * kB, half = c.rows / kTile;
    const Matrix m      = shared ? c.shared[band / half] : c.gate_up.of(e);
    const int own       = shared ? band % half : band;
    const Input& input  = shared ? c.shared_input : c.input;
    const int first_row = band * kTile;
#define NINFER_STQ_UP(kBits)                                                                       \
    if (kC == 1 || n == 1) {                                                                       \
        up_rows<kBits, 1, kB>(m, own, c.k, input, inputs, pairs, 1, c.out, 2 * c.rows, first_row,  \
                              partial);                                                            \
    } else if constexpr (kC != 1) {                                                                \
        up_rows<kBits, kC, 1>(m, own, c.k, input, inputs, pairs, n, c.out, 2 * c.rows, first_row,  \
                              partial);                                                            \
    }
    NINFER_STQ_SWITCH(m.bits, NINFER_STQ_UP)
#undef NINFER_STQ_UP
}

// A basis (RpbhInput) without an activation codebook over the middles.
struct Basis {
    const std::int32_t* permutation = nullptr; // [rounds][width]
    const std::int8_t* signs        = nullptr;
    int rounds                      = 0;
    int stages                      = 0;
    float normalization             = 0;
};

struct MiddleCall {
    const float* plane              = nullptr; // [pairs + tokens][2 * width]
    const std::int32_t* ids         = nullptr;
    const std::int32_t* missing_ids = nullptr;
    std::uint32_t* codes            = nullptr; // [pairs + tokens][width / 4]
    float* scales                   = nullptr;
    Basis basis, shared_basis;
    int width = 0, pairs = 0;
};

// a / b with the bits of __fdiv_rn for the finite numbers below, `inverse` being 1 / b rounded, as
// OrbitQuant's own quantization divides (orbitquant/rpbh.cuh).
__device__ __forceinline__ float divide(float a, float b, float inverse) {
    float quotient = a * inverse;
    if (inverse > 0.0F) {
        quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
        quotient = __fmaf_rn(__fmaf_rn(-quotient, b, a), inverse, quotient);
    }
    return quotient;
}

// Block p: pair p's middle BF16(silu(gate) * up), rotated and quantized to INT8 with one scale, as
// swiglu and OrbitQuant's register_quantize_kernel do it one after the other. A thread holds eight
// values.
__global__ void stq_decode_middle_kernel(MiddleCall c) {
    ninfer::pdl::arch_enter();
    constexpr int kCell = 1, kValues = kCell << orbit::cuda::kCellBits;
    extern __shared__ __align__(16) float shared[];
    const int p = int(blockIdx.x), thread = int(threadIdx.x), lane = thread % 32;
    if (p < c.pairs && c.ids[p] < 0 && (c.missing_ids == nullptr || c.missing_ids[p] < 0)) {
        return;
    }
    const Basis& basis = p < c.pairs ? c.basis : c.shared_basis;
    float* scratch     = shared + blockDim.x * kValues;
    const int first    = thread * kValues;
    const bool own     = first < c.width;
    const int shift = orbit::cuda::last_cell_shift(basis.stages - orbit::cuda::cell_stages(kCell));
    float4 gate[2] = {}, up[2] = {};
    if (own) {
        const float* at = c.plane + std::int64_t(p) * 2 * c.width + first;
        gate[0]         = *reinterpret_cast<const float4*>(at);
        gate[1]         = *reinterpret_cast<const float4*>(at + 4);
        up[0]           = *reinterpret_cast<const float4*>(at + c.width);
        up[1]           = *reinterpret_cast<const float4*>(at + c.width + 4);
    }
    int4 from[2]      = {};
    uint2 signs       = {};
    const auto tables = [&](int round) {
        const std::int64_t at = std::int64_t(round) * c.width + first;
        if (own) {
            from[0] = *reinterpret_cast<const int4*>(basis.permutation + at);
            from[1] = *reinterpret_cast<const int4*>(basis.permutation + at + 4);
            signs   = *reinterpret_cast<const uint2*>(basis.signs + at);
        }
    };
    tables(0);
    if (thread == 0) { scratch[0] = 0.0F; }
    if (own) {
        // The routed experts' SiLU and that of silu_mul, which the shared expert's projections
        // take.
        const auto value = [&](float g, float u) {
            return __bfloat162float(
                __float2bfloat16((p < c.pairs ? portable_silu(g) : silu(g)) * u));
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            reinterpret_cast<float4*>(shared + first)[i] =
                make_float4(value(gate[i].x, up[i].x), value(gate[i].y, up[i].y),
                            value(gate[i].z, up[i].z), value(gate[i].w, up[i].w));
        }
    }
    float v[kValues];
    for (int round = 0;;) {
        __syncthreads();
        const int places[kValues] = {from[0].x, from[0].y, from[0].z, from[0].w,
                                     from[1].x, from[1].y, from[1].z, from[1].w};
#pragma unroll
        for (int i = 0; i < kValues; ++i) {
            const std::uint32_t four = i < 4 ? signs.x : signs.y;
            const std::uint32_t sign = (four << (24 - i % 4 * 8)) & 0x80000000U;
            v[i] = own ? __uint_as_float(__float_as_uint(shared[places[i]]) ^ sign) : 0.0F;
        }
        __syncthreads();
        orbit::cuda::register_transform<kCell>(v, shared, basis.stages);
        if (++round == basis.rounds) { break; }
        // The next round reads this one's values as BF16.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kValues; ++i) {
            const int at = orbit::cuda::cell_index(i, shift);
            if (at < c.width) {
                shared[at] = __bfloat162float(__float2bfloat16(v[i] * basis.normalization));
            }
        }
        tables(round);
    }
    float peak = 0.0F;
#pragma unroll
    for (int i = 0; i < kValues; ++i) { peak = fmaxf(peak, fabsf(v[i])); }
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, step));
    }
    // Positive floats have the order of their bits.
    if (lane == 0) { atomicMax(reinterpret_cast<unsigned*>(scratch), __float_as_uint(peak)); }
    __syncthreads();
    peak              = fmaxf(scratch[0] * basis.normalization, 1e-12F);
    const bool finite = peak < __uint_as_float(0x7F800000U);
    const float scale = finite ? divide(peak, 127.0F, 1.0F / 127.0F) : peak;
    if (thread == 0) { c.scales[p] = scale; }
    const float inverse = __frcp_rn(scale);
    int code[kValues];
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
        const float at = fmaxf(divide(v[i] * basis.normalization, scale, inverse), -127.0F);
        code[i]        = __float_as_int(at + 12582912.0F);
    }
    std::uint32_t* const row = c.codes + std::int64_t(p) * (c.width / 4);
    orbit::cuda::store_codes<kCell>(code, shift, [&](int at, std::uint32_t word) {
        if (at < c.width) { row[at / 4] = word; }
    });
}

struct DownCall {
    const Record* records = nullptr;
    Input input; // the middles, by pair and then the shared expert's
    const float* weights              = nullptr;
    const float* shared               = nullptr; // [tokens], or no shared expert
    const float* products             = nullptr;
    const std::int32_t* product_pairs = nullptr;
    const std::int32_t* product_count = nullptr;
    float* y                          = nullptr;
    unsigned long long* fixed         = nullptr;
    int rows = 0, k = 0, top = 0, pairs = 0, tokens = 0;
};

constexpr int kDownWarps = 16;

// Block x: rows [16 x, 16 x + 16) of the sum of every token. The warps share out the groups of
// tiles of all experts; a group's sums join those of its pair in shared memory. A block has a
// multiprocessor's registers to itself: beside a read-ahead lane two of them took 21.2 us, one
// 14.8 (RTX 4090).
template <int kTokens>
__global__ void __launch_bounds__(kDownWarps * 32) stq_decode_down_kernel(DownCall c) {
    ninfer::pdl::arch_enter();
    constexpr int kSlots = kTokens * kStqDecodeTop + 1, kPairs = kTokens * (kStqDecodeTop + 1);
    __shared__ __align__(16) uint4 raw[kSlots * 4];
    __shared__ int total[kPairs][kTile];
    __shared__ unsigned long long sums[kTokens][kTile];
    __shared__ float shared_rows[kTokens][kTile];
    __shared__ short active[kSlots], slot_of[kPairs];
    __shared__ int count;
    const auto* records = reinterpret_cast<const Record*>(raw);
    const int thread = int(threadIdx.x), lane = thread % 32, warp = thread / 32, column = lane % 4;
    const int band = int(blockIdx.x), slots = c.pairs + (c.shared != nullptr ? 1 : 0);
    const int all = c.pairs + (c.shared != nullptr ? c.tokens : 0); // pairs and the shared expert's
    for (int i = thread; i < slots * 4; i += kDownWarps * 32) {
        raw[i] = __ldcg(reinterpret_cast<const uint4*>(c.records) + i);
    }
    for (int i = thread; i < all * kTile; i += kDownWarps * 32) { total[i / kTile][i % kTile] = 0; }
    if (thread < all) { slot_of[thread] = -1; }
    if (thread < c.tokens * kTile) { sums[thread / kTile][thread % kTile] = 0; }
    __syncthreads();
    if (warp == 0) {
        int n = 0;
        for (int base = 0; base < slots; base += 32) {
            const int slot       = base + lane;
            const bool mine      = slot < slots && records[slot].n > 0;
            const unsigned found = __ballot_sync(0xFFFFFFFFU, mine);
            if (mine) { active[n + __popc(found & ((1U << lane) - 1U))] = short(slot); }
            n += __popc(found);
        }
        if (lane == 0) { count = n; }
    } else if (thread - 32 < slots) {
        const int slot = thread - 32;
        for (int j = 0; j < records[slot].n; ++j) { slot_of[records[slot].pairs[j]] = short(slot); }
    }
    __syncthreads();
    const int tiles = c.k / kTile, last = tiles - 1, groups = (tiles + kGroup - 1) / kGroup;
    const int items            = count * groups;
    const std::uint32_t halves = column % 2 ? 0x7632U : 0x5410U;
    const auto inputs_of       = [&](int pair, int group, uint2(&x)[kGroup]) {
        const std::uint32_t* at = c.input.codes + std::int64_t(pair) * (c.k / 4) + column / 2;
#pragma unroll
        for (int i = 0; i < kGroup; ++i) {
            const int t = min(group * kGroup + i, last);
            x[i]        = make_uint2(at[4 * t], at[4 * t + 2]);
            if (group * kGroup + i > last) { x[i] = make_uint2(0, 0); }
        }
    };
    const auto load = [&](int item, uint2(&words)[kGroup], uint2(&x)[kGroup]) {
        const Record& r = records[active[item / groups]];
        const int group = item % groups;
#define NINFER_STQ_WORDS(kBits)                                                                    \
    {                                                                                              \
        constexpr int kWords = orbit::format(kBits).tile_words();                                  \
        const Window<kBits> window(lane);                                                          \
        const auto* own = r.down.tiles + std::int64_t(band) * tiles * kWords;                      \
        _Pragma("unroll") for (int i = 0; i < kGroup; ++i) {                                       \
            words[i] = window.words(own + min(group * kGroup + i, last) * kWords);                 \
        }                                                                                          \
    }
        NINFER_STQ_SWITCH(r.down.bits, NINFER_STQ_WORDS)
#undef NINFER_STQ_WORDS
        inputs_of(r.pairs[0], group, x);
    };
    uint2 words[kGroup], next_words[kGroup], x[kGroup], next_x[kGroup];
    if (warp < items) { load(warp, next_words, next_x); }
    for (int item = warp; item < items; item += kDownWarps) {
#pragma unroll
        for (int i = 0; i < kGroup; ++i) {
            words[i] = next_words[i];
            x[i]     = next_x[i];
        }
        if (item + kDownWarps < items) { load(item + kDownWarps, next_words, next_x); }
        const Record& r = records[active[item / groups]];
        uint2 codes[kGroup];
#define NINFER_STQ_CODES(kBits)                                                                    \
    {                                                                                              \
        const Window<kBits> window(lane);                                                          \
        _Pragma("unroll") for (int i = 0; i < kGroup; ++i) { codes[i] = window.codes(words[i]); }  \
    }
        NINFER_STQ_SWITCH(r.down.bits, NINFER_STQ_CODES)
#undef NINFER_STQ_CODES
        for (int j = 0; j < r.n; ++j) {
            if (j > 0) { inputs_of(r.pairs[j], item % groups, x); }
            int low = 0, high = 0;
#pragma unroll
            for (int i = 0; i < kGroup; ++i) {
                const int four = int(__byte_perm(x[i].x, x[i].y, halves));
                low            = orbit::cuda::dot4(four, int(codes[i].x), low);
                high           = orbit::cuda::dot4(four, int(codes[i].y), high);
            }
            low += __shfl_xor_sync(0xFFFFFFFFU, low, 1);
            low += __shfl_xor_sync(0xFFFFFFFFU, low, 2);
            high += __shfl_xor_sync(0xFFFFFFFFU, high, 1);
            high += __shfl_xor_sync(0xFFFFFFFFU, high, 2);
            if (column == 0) {
                atomicAdd(&total[r.pairs[j]][lane / 4], low);
                atomicAdd(&total[r.pairs[j]][lane / 4 + 8], high);
            }
        }
    }
    __syncthreads();
    for (int i = thread; i < all * kTile; i += kDownWarps * 32) {
        const int pair = i / kTile, row = i % kTile, slot = slot_of[pair];
        if (slot < 0) { continue; }
        const Matrix& m  = records[slot].down;
        const float norm = __bfloat162float(m.norms[band * kTile + row]);
        const float scaled =
            __fmul_rn(__fmul_rn(float(total[pair][row]), c.input.scales[pair]), norm);
        const float value = __fmul_rn(scaled, m.factor);
        if (pair < c.pairs) {
            atomicAdd(&sums[pair / c.top][row],
                      static_cast<unsigned long long>(fixed_product(value, c.weights[pair])));
        } else {
            shared_rows[pair - c.pairs][row] = value;
        }
    }
    if (c.products != nullptr && thread < c.tokens * kTile) {
        const int token = thread / kTile, row = thread % kTile, n = *c.product_count;
        unsigned long long sum = 0;
        for (int i = 0; i < n; ++i) {
            const int pair = c.product_pairs[i];
            if (pair / c.top != token) { continue; }
            sum += static_cast<unsigned long long>(fixed_product(
                c.products[std::int64_t(i) * c.rows + band * kTile + row], c.weights[pair]));
        }
        atomicAdd(&sums[token][row], sum);
    }
    __syncthreads();
    if (thread < c.tokens * kTile) {
        const int token = thread / kTile, row = thread % kTile;
        const auto at                = std::int64_t(token) * c.rows + band * kTile + row;
        const unsigned long long sum = sums[token][row];
        if (c.y == nullptr) {
            c.fixed[at] = sum;
            return;
        }
        // The routed sum as store_fixed_kernel stores it, the shared expert as add_scaled_kernel
        // adds it.
        float value = static_cast<float>(static_cast<double>(static_cast<long long>(sum)) *
                                         (1.0 / 4294967296.0));
        if (c.shared != nullptr) { value = fmaf(c.shared[token], shared_rows[token][row], value); }
        c.y[at] = value;
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("STQ decode form: ") + message); }
}

int stages_of(std::int32_t block) {
    int stages = 0;
    while ((1 << stages) < block) { ++stages; }
    return stages;
}

bool aligned(const void* data, std::uintptr_t bytes) {
    return data != nullptr && reinterpret_cast<std::uintptr_t>(data) % bytes == 0;
}

// Whether the middle kernel takes the basis over `width` values.
bool basis_supported(const RpbhInput& basis, std::int32_t width) {
    return basis.rounds > 0 && basis.levels == 0 && basis.block > 0 && width % 8 == 0 &&
           width % basis.block == 0 && (basis.block & (basis.block - 1)) == 0 &&
           stages_of(basis.block) <= orbit::cuda::kRegisterStages &&
           aligned(basis.permutation, 16) && aligned(basis.signs, 8) &&
           orbit::cuda::register_threads(width, 1) <= orbit::cuda::max_register_threads(1);
}

Basis basis_of(const RpbhInput& input) {
    return {input.permutation, input.signs, input.rounds, stages_of(input.block),
            float(1.0 / std::sqrt(double(input.block)))};
}

bool matrix_supported(const Weight* w, std::int32_t rows, std::int32_t k) {
    return w != nullptr && is_stq(w->qtype) && w->layout == QuantLayout::TrellisTiles &&
           w->n == rows && w->k == k && w->qdata != nullptr && w->scales != nullptr &&
           orbit::has_own_code(stq_width(w->qtype));
}

Matrix matrix_of(const Weight& w) {
    return {static_cast<const std::uint32_t*>(w.qdata), static_cast<const __nv_bfloat16*>(w.scales),
            stq_expert_factor(w.qtype, w.k, w.rpbh), stq_width(w.qtype)};
}

Bank bank_of(const GgufExpertTable& table, const void* const* norms, const StqExpertWidths& widths,
             std::int32_t k, const RpbhInput& basis) {
    Bank out;
    out.tiles  = table.experts;
    out.norms  = norms;
    out.widths = widths.table();
    out.width  = widths.width();
    for (int i = 0; i < kWidths; ++i) { out.factors[i] = stq_expert_factor(kFormat[i], k, basis); }
    return out;
}

// The state of a call in its block of memory.
struct State {
    std::int8_t *codes, *shared_codes, *middle_codes;
    float *scales, *shared_scales, *plane, *middle_scales;
    void* rotated;
    Record* records;
};

template <class Allocate>
State layout(Allocate&& bytes, std::int32_t hidden, std::int32_t width, std::int32_t tokens,
             std::int32_t top) {
    const std::size_t t = std::size_t(tokens), pairs = t * std::size_t(top) + t;
    State s;
    s.codes         = static_cast<std::int8_t*>(bytes(t * hidden));
    s.shared_codes  = static_cast<std::int8_t*>(bytes(t * hidden));
    s.scales        = static_cast<float*>(bytes(t * sizeof(float)));
    s.shared_scales = static_cast<float*>(bytes(t * sizeof(float)));
    s.rotated       = bytes(t * hidden * sizeof(__nv_bfloat16));
    s.plane         = static_cast<float*>(bytes(pairs * 2 * width * sizeof(float)));
    s.middle_codes  = static_cast<std::int8_t*>(bytes(pairs * width));
    s.middle_scales = static_cast<float*>(bytes(pairs * sizeof(float)));
    s.records       = static_cast<Record*>(bytes(pairs * sizeof(Record)));
    return s;
}

State state_at(void* base, std::int32_t hidden, std::int32_t width, std::int32_t tokens,
               std::int32_t top) {
    std::size_t used = 0;
    return layout(
        [&](std::size_t bytes) -> void* {
            void* const at = static_cast<std::byte*>(base) + used;
            used += (bytes + 255) / 256 * 256;
            return at;
        },
        hidden, width, tokens, top);
}

State state_of(const GgufMoeDecode& state) {
    require(state.stq != nullptr, "the call has not been opened");
    return state_at(state.stq, state.hidden, state.width, state.tokens, state.top);
}

// The widest call that the decode form takes. A Tesla P40 decoded Qwen4-35B-A3B at 3 bits 7 %
// faster with it in calls of one token, 2 % in calls of two and 2.5 % slower in calls of eight.
std::int32_t stq_decode_tokens() {
    return current_device_tier() == DeviceTier::Pascal ? 3 : kStqDecodeTokens;
}
} // namespace

bool stq_decode_supported(const GgufMoeWeights& banks, std::int32_t width, std::int32_t tokens) {
    const StqMoeWeights* stq = banks.stq;
    return stq != nullptr && tokens > 0 && tokens <= stq_decode_tokens() && banks.top >= 0 &&
           banks.top <= kStqDecodeTop && stq->gate_up != nullptr && stq->down != nullptr &&
           stq->gate_up->own_code() && stq->down->own_code() && basis_supported(stq->middle, width);
}

bool stq_decode_shared_supported(const GgufMoeWeights& banks, std::int32_t width) {
    const StqMoeWeights* stq = banks.stq;
    return stq != nullptr && matrix_supported(stq->shared_gate, width, banks.hidden) &&
           matrix_supported(stq->shared_up, width, banks.hidden) &&
           matrix_supported(stq->shared_down, banks.hidden, width) &&
           stq->shared_gate->rpbh == stq->shared_up->rpbh &&
           basis_supported(stq->shared_down->rpbh, width);
}

std::size_t stq_decode_state_bytes(std::int32_t hidden, std::int32_t width, std::int32_t tokens,
                                   std::int32_t top) {
    std::size_t used = 0;
    (void)layout(
        [&](std::size_t bytes) -> void* {
            used += (bytes + 255) / 256 * 256;
            return nullptr;
        },
        hidden, width, tokens, top);
    return used;
}

void stq_decode_open(GgufMoeDecode& state, const Tensor& m, const GgufMoeWeights& banks,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    const StqMoeWeights& stq = *banks.stq;
    state.stq =
        workspace
            .alloc_bytes(stq_decode_state_bytes(state.hidden, state.width, state.tokens, state.top))
            .data;
    const State s = state_of(state);
    orbit_quantize(m.data, stq.input, state.hidden, state.tokens, s.rotated, s.codes, s.scales,
                   stream);
    if (stq_decode_shared_supported(banks, state.width) && stq.shared_gate->rpbh != stq.input) {
        orbit_quantize(m.data, stq.shared_gate->rpbh, state.hidden, state.tokens, s.rotated,
                       s.shared_codes, s.shared_scales, stream);
    }
}

void stq_decode_up(const GgufMoeDecode& state, const std::int32_t* ids, const GgufMoeWeights& banks,
                   bool shared, bool missing, cudaStream_t stream) {
    const StqMoeWeights& stq = *banks.stq;
    const State s            = state_of(state);
    UpCall c;
    c.gate_up = bank_of(banks.gate, stq.gate_up_norms, *stq.gate_up, state.hidden, stq.input);
    c.down    = bank_of(banks.down, stq.down_norms, *stq.down, state.width, stq.middle);
    c.ids     = ids;
    c.input   = {reinterpret_cast<const std::uint32_t*>(s.codes), s.scales};
    if (shared) {
        c.shared[0] = matrix_of(*stq.shared_gate);
        c.shared[1] = matrix_of(*stq.shared_up);
        c.shared[2] = matrix_of(*stq.shared_down);
        c.shared_input =
            stq.shared_gate->rpbh == stq.input
                ? c.input
                : Input{reinterpret_cast<const std::uint32_t*>(s.shared_codes), s.shared_scales};
    }
    c.out     = s.plane;
    c.records = s.records;
    c.rows    = state.width;
    c.k       = state.hidden;
    c.top     = state.top;
    c.pairs   = state.tokens * state.top;
    c.missing = missing;
    const dim3 blocks(unsigned(2 * state.width / kTile / (state.tokens == 1 ? kOneBands : 1)),
                      unsigned(c.pairs + (shared ? 1 : 0)));
    pdl::launch_arch(blocks, kUpWarps * 32, 0, stream,
                     state.tokens == 1 ? stq_decode_up_kernel<1> : stq_decode_up_kernel<kColumns>,
                     c);
    CUDA_CHECK(cudaGetLastError());
}

void stq_decode_down(const GgufMoeDecode& state, const GgufMoeWeights& banks,
                     const StqDecodeSum& sum, cudaStream_t stream) {
    const StqMoeWeights& stq = *banks.stq;
    const State s            = state_of(state);
    require((sum.y == nullptr) != (sum.fixed == nullptr) &&
                (sum.shared == nullptr || sum.y != nullptr) && sum.weights != nullptr &&
                sum.ids != nullptr,
            "invalid sum");
    const std::int32_t pairs = state.tokens * state.top;
    MiddleCall middle;
    middle.plane       = s.plane;
    middle.ids         = sum.ids;
    middle.missing_ids = sum.missing_ids;
    middle.codes       = reinterpret_cast<std::uint32_t*>(s.middle_codes);
    middle.scales      = s.middle_scales;
    middle.basis       = basis_of(stq.middle);
    if (sum.shared != nullptr) { middle.shared_basis = basis_of(stq.shared_down->rpbh); }
    middle.width       = state.width;
    middle.pairs       = pairs;
    const auto threads = unsigned(orbit::cuda::register_threads(state.width, 1));
    pdl::launch_arch(dim3(unsigned(pairs + (sum.shared != nullptr ? state.tokens : 0))), threads,
                     (std::size_t(threads) * 8 + 1) * sizeof(float), stream,
                     stq_decode_middle_kernel, middle);
    CUDA_CHECK(cudaGetLastError());
    DownCall down;
    down.records       = s.records;
    down.input         = {reinterpret_cast<const std::uint32_t*>(s.middle_codes), s.middle_scales};
    down.weights       = sum.weights;
    down.shared        = sum.shared;
    down.products      = sum.products;
    down.product_pairs = sum.product_pairs;
    down.product_count = sum.product_count;
    down.y             = sum.y;
    down.fixed         = sum.fixed;
    down.rows          = state.hidden;
    down.k             = state.width;
    down.top           = state.top;
    down.pairs         = pairs;
    down.tokens        = state.tokens;
    pdl::launch_arch(dim3(unsigned(state.hidden / kTile)), kDownWarps * 32, 0, stream,
                     state.tokens == 1 ? stq_decode_down_kernel<1>
                                       : stq_decode_down_kernel<kStqDecodeTokens>,
                     down);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
