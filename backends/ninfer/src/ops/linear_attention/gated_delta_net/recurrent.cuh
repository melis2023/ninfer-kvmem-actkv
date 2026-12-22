#pragma once

#include "core/pdl.cuh"
#include "core/pdl_arch.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/grid_constant.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {

inline constexpr int kDvPerWarp = 4;
inline constexpr int kNumWarps  = 4;
inline constexpr int kBlockDv   = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane = kStateDim / kWarpSize;

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateDim % kBlockDv == 0);

__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const float* base,
                                             std::uint32_t dqk_base) {
    store_vec(reg, load_vec<float4>(base + dqk_base));
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], float* base,
                                              std::uint32_t dqk_base) {
    store_vec(base + dqk_base, load_vec<float4>(reg));
}

// FP16 state storage: four halves per lane, widened to FP32 for the recurrence and rounded back
// after every token (round_state_tile).
__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const __half* base,
                                             std::uint32_t dqk_base) {
    const uint2 bits = load_vec<uint2>(base + dqk_base);
    const float2 lo  = __half22float2(*reinterpret_cast<const __half2*>(&bits.x));
    const float2 hi  = __half22float2(*reinterpret_cast<const __half2*>(&bits.y));
    reg[0]           = lo.x;
    reg[1]           = lo.y;
    reg[2]           = hi.x;
    reg[3]           = hi.y;
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], __half* base,
                                              std::uint32_t dqk_base) {
    const __half2 lo = __floats2half2_rn(reg[0], reg[1]);
    const __half2 hi = __floats2half2_rn(reg[2], reg[3]);
    store_vec(base + dqk_base, make_uint2(*reinterpret_cast<const unsigned*>(&lo),
                                          *reinterpret_cast<const unsigned*>(&hi)));
}

inline constexpr float kQkL2NormEps = 1.0e-6f;

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

struct RawValueLane {
    __nv_bfloat16 bits;
    float value;
};

struct RawGatePair {
    uint2 bits;
    float g;
    float beta;
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    RawQkLane out;
    out.bits        = load_vec<Bf16x4Pack>(base + dqk_base);
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_lane(float (&value)[kQkPerLane], int lane) {
    if constexpr (Normalize) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { sum += value[i] * value[i]; }
        sum       = warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
        inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { value[i] *= inv; }
    }
}

__device__ __forceinline__ RawValueLane load_value_lane(const __nv_bfloat16* base, int lane,
                                                        std::uint32_t dv_base) {
    RawValueLane out{__float2bfloat16(0.0f), 0.0f};
    if (lane < kDvPerWarp) {
        out.bits  = base[dv_base + lane];
        out.value = __bfloat162float(out.bits);
    }
    return out;
}

__device__ __forceinline__ RawGatePair load_source_gate(const float* g, const float* beta,
                                                        std::int64_t offset) {
    const float g_value    = g[offset];
    const float beta_value = beta[offset];
    return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
}

__device__ __forceinline__ RawGatePair load_record_gate(const uint2* gate, std::int64_t offset) {
    const uint2 bits = load_vec<uint2>(gate + offset);
    return {bits, __uint_as_float(bits.x), __uint_as_float(bits.y)};
}

// The state tile's products with one key or query: the four rows' sums over the warp, row r's in
// lanes 8r to 8r + 7. The additions are warp_sum's tree for each row (offsets 16, 8, 4, 2, 1); a
// lane hands over the rows it does not keep, so the four sums take six shuffles instead of twenty.
__device__ __forceinline__ float state_row_sums(const float (&state)[kDvPerWarp][kQkPerLane],
                                                const float (&with)[kQkPerLane], int lane) {
    static_assert(kDvPerWarp == 4 && kWarpSize == 32);
    float partial[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial[r] += state[r][c] * with[c]; }
    }
    const bool high = (lane & 16) != 0;
    const float p0  = (high ? partial[2] : partial[0]) +
                      __shfl_xor_sync(kFullWarpMask, high ? partial[0] : partial[2], 16);
    const float p1  = (high ? partial[3] : partial[1]) +
                      __shfl_xor_sync(kFullWarpMask, high ? partial[1] : partial[3], 16);
    const bool odd  = (lane & 8) != 0;
    const float sum = (odd ? p1 : p0) + __shfl_xor_sync(kFullWarpMask, odd ? p0 : p1, 8);
    return warp_sum<8>(sum);
}

// v_local: the value of state row `lane`, for the first kDvPerWarp lanes.
__device__ __forceinline__ void apply_gdn_transition(float (&state)[kDvPerWarp][kQkPerLane],
                                                     const float (&key)[kQkPerLane], float v_local,
                                                     float alpha, float beta, int lane) {
    const float partial = state_row_sums(state, key, lane);
    const float v_r     = __shfl_sync(kFullWarpMask, v_local, lane >> 3, kWarpSize);
    const float owned   = beta * (v_r - alpha * partial);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, owned, r * 8, kWarpSize);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = alpha * state[r][c] + delta * key[c]; }
    }
}

// The readout of one normalized query: each row's value from the first lane that holds its sum.
__device__ __forceinline__ void publish_readout(const float (&state)[kDvPerWarp][kQkPerLane],
                                                const float (&query)[kQkPerLane],
                                                __nv_bfloat16* output, std::uint32_t dv_base,
                                                int lane, float scale) {
    const float value = state_row_sums(state, query, lane);
    if ((lane & 7) == 0) { output[dv_base + (lane >> 3)] = __float2bfloat16(value * scale); }
}

template <bool Normalize>
__device__ __forceinline__ void readout_and_store(float (&state)[kDvPerWarp][kQkPerLane],
                                                  const __nv_bfloat16* query, __nv_bfloat16* output,
                                                  std::uint32_t dqk_base, std::uint32_t dv_base,
                                                  int lane, float scale) {
    RawQkLane q = load_raw_qk_lane(query, dqk_base);
    normalize_qk_lane<Normalize>(q.value, lane);
    publish_readout(state, q.value, output, dv_base, lane, scale);
}

struct RecurrentCoordinates {
    int lane;
    int warp;
    std::int32_t batch;
    std::int32_t layer;
    std::int32_t state_tile;
    std::uint32_t value_head;
    std::uint32_t qk_head;
    std::uint32_t dv_base;
    std::uint32_t dqk_base;
};

__device__ __forceinline__ RecurrentCoordinates make_coordinates(std::int32_t batch,
                                                                 std::int32_t layer,
                                                                 std::int32_t state_tile,
                                                                 head_map heads) {
    const int lane                 = threadIdx.x;
    const int warp                 = threadIdx.y;
    const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t qk_head =
        static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(value_head)));
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
    return {lane,    warp,       batch,
            layer,   state_tile, value_head,
            qk_head, dv_base,    static_cast<std::uint32_t>(lane * kQkPerLane)};
}

struct OutputEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        readout_and_store<NormalizeInputs>(state, access.query_ptr(coord, token),
                                           access.output_ptr(coord, token), coord.dqk_base,
                                           coord.dv_base, coord.lane, access.scale);
    }
};

struct FoldEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&)[kDvPerWarp][kQkPerLane], const Access&, const RecurrentCoordinates&,
                   std::int32_t) {}
};

template <class StateT = float>
struct DirectAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const StateT* state_read;
    StateT* state_write;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(0, 0, static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)coord;
        return token;
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        return state_read + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ StateT* state_write_base(const RecurrentCoordinates& coord) const {
        return state_write + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

template <class StateT = float>
struct BatchUpdateAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const StateT* states_read;
    StateT* states_write;
    const std::int32_t* source_state_slots;
    const std::int32_t* destination_state_slots;
    __nv_bfloat16* out;
    head_map heads;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)token;
        return coord.batch;
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states_read +
               static_cast<std::int64_t>(source_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ StateT* state_write_base(const RecurrentCoordinates& coord) const {
        return states_write +
               static_cast<std::int64_t>(destination_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

template <bool Masked, class StateT = float>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const StateT* states;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + static_cast<std::int64_t>(initial_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    // The records of `count` staged tokens from `base` on, shared by the CTA's threads. One CTA
    // writes a key head's rows and a value head's gates; each writes its own value rows.
    __device__ __forceinline__ void store_keys(const RecurrentCoordinates& coord, std::int32_t base,
                                               std::int32_t count, int tid, int threads,
                                               const __nv_bfloat16 (&keys)[][kStateDim]) const {
        if (coord.state_tile != 0 || static_cast<int>(coord.value_head) % heads.group_size() != 0) {
            return;
        }
        constexpr int kChunks = kStateDim / 8;
        for (int i = tid; i < count * kChunks; i += threads) {
            const int token = i / kChunks;
            const int chunk = (i - token * kChunks) * 8;
            store_vec(key_record +
                          (column(coord, base + token) * heads.H_qk + coord.qk_head) * kStateDim +
                          chunk,
                      load_vec<uint4>(&keys[token][chunk]));
        }
    }

    __device__ __forceinline__ void store_values(const RecurrentCoordinates& coord,
                                                 std::int32_t base, std::int32_t count, int tid,
                                                 int threads,
                                                 const __nv_bfloat16 (&values)[][kBlockDv]) const {
        constexpr int kChunks = kBlockDv / 8;
        for (int i = tid; i < count * kChunks; i += threads) {
            const int token = i / kChunks;
            const int chunk = (i - token * kChunks) * 8;
            store_vec(value_record +
                          (column(coord, base + token) * heads.H_v + coord.value_head) * kStateDim +
                          coord.state_tile * kBlockDv + chunk,
                      load_vec<uint4>(&values[token][chunk]));
        }
    }

    __device__ __forceinline__ void store_gates(const RecurrentCoordinates& coord,
                                                std::int32_t base, std::int32_t count, int tid,
                                                const uint2* gates) const {
        if (coord.state_tile == 0 && tid < count) {
            gate_record[column(coord, base + tid) * heads.H_v + coord.value_head] = gates[tid];
        }
    }
};

// The per-layer shape of a fold. The number of layers is not part of it: each layer folds
// independently, so the launch grid takes the count from the records. That is what lets a model split
// into pipeline stages fold each stage's layers with the same kernel.
template <int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr bool kDynamic     = false;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(ValueHeads % QkHeads == 0);
    static_assert(ConvChannels % 128 == 0);
};

using FoldGeometry16x48 = FoldGeometry<16, 48, 10240>;
using FoldGeometry16x32 = FoldGeometry<16, 32, 8192>;
// Any other shape, such as a tensor-parallel rank's share of a layer: FoldAccess carries the heads
// and channels.
struct FoldGeometryDynamic {
    static constexpr bool kDynamic = true;
};

template <class Geometry, class StateT = float>
struct FoldAccess {
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    const __nv_bfloat16* conv_record;
    StateT* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t layer_stride_columns;
    GdnReplayFoldKernelRows rows;
    // FoldGeometryDynamic's shape; the fixed geometries ignore them.
    std::int32_t dynamic_qk_heads      = 0;
    std::int32_t dynamic_value_heads   = 0;
    std::int32_t dynamic_conv_channels = 0;

    __device__ __forceinline__ std::int32_t qk_heads() const {
        if constexpr (Geometry::kDynamic) {
            return dynamic_qk_heads;
        } else {
            return Geometry::kQkHeads;
        }
    }
    __device__ __forceinline__ std::int32_t value_heads() const {
        if constexpr (Geometry::kDynamic) {
            return dynamic_value_heads;
        } else {
            return Geometry::kValueHeads;
        }
    }
    __device__ __forceinline__ std::int32_t conv_channels() const {
        if constexpr (Geometry::kDynamic) {
            return dynamic_conv_channels;
        } else {
            return Geometry::kConvChannels;
        }
    }

    // Item `item` of a fold's tiles: value heads, then rows, then layers of eight state tiles.
    __device__ __forceinline__ RecurrentCoordinates coordinates(std::int32_t item,
                                                                std::int32_t active_rows) const {
        const std::int32_t heads       = value_heads();
        const std::int32_t rest        = item / heads;
        const std::int32_t batch       = rest % active_rows;
        const std::int32_t layer_tile  = rest / active_rows;
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::int32_t state_tile  = layer_tile & 7;
        const std::uint32_t value_head = static_cast<std::uint32_t>(item % heads);
        const auto group            = static_cast<std::uint32_t>(value_heads() / qk_heads());
        const std::uint32_t qk_head = value_head / group;
        const std::uint32_t dv_base =
            static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
        return {lane,
                warp,
                batch,
                layer_tile >> 3,
                state_tile,
                value_head,
                qk_head,
                dv_base,
                static_cast<std::uint32_t>(lane * kQkPerLane)};
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        return rows.row[coord.batch].commit_columns;
    }

    __device__ __forceinline__ std::int64_t record_column(const RecurrentCoordinates& coord,
                                                          std::int32_t token) const {
        return static_cast<std::int64_t>(coord.layer) * layer_stride_columns +
               rows.row[coord.batch].first_column + token;
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(value_heads()) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) * slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ StateT* state_write_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(value_heads()) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                   slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        const std::int64_t column = record_column(coord, token);
        return key_record + (column * qk_heads() + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        const std::int64_t column = record_column(coord, token);
        return value_record + (column * value_heads() + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        const std::int64_t column = record_column(coord, token);
        return load_record_gate(gate_record, column * value_heads() + coord.value_head);
    }

    __device__ __forceinline__ void
    store_final_state(const RecurrentCoordinates& coord,
                      const float (&state)[kDvPerWarp][kQkPerLane]) const {
        StateT* destination = state_write_base(coord);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            store_qk_lane(state[r],
                          destination + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                          coord.dqk_base);
        }
    }

    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        const std::int32_t tile_block =
            static_cast<std::int32_t>(coord.value_head) * 8 + coord.state_tile;
        if (tile_block >= conv_channels() / 128) { return; }

        const std::int32_t tid     = coord.warp * kWarpSize + coord.lane;
        const std::int32_t channel = tile_block * 128 + tid;
        const __nv_bfloat16* source_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) *
                (3LL * conv_channels()) +
            channel;
        __nv_bfloat16* destination_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                (3LL * conv_channels()) +
            channel;
        const __nv_bfloat16* record =
            conv_record + record_column(coord, 0) * conv_channels() + channel;

        __nv_bfloat16 h0;
        __nv_bfloat16 h1;
        __nv_bfloat16 h2;
        if (commit == 1) {
            h0 = source_history[conv_channels()];
            h1 = source_history[2LL * conv_channels()];
            h2 = record[0];
        } else if (commit == 2) {
            h0 = source_history[2LL * conv_channels()];
            h1 = record[0];
            h2 = record[conv_channels()];
        } else {
            h0 = record[static_cast<std::int64_t>(commit - 3) * conv_channels()];
            h1 = record[static_cast<std::int64_t>(commit - 2) * conv_channels()];
            h2 = record[static_cast<std::int64_t>(commit - 1) * conv_channels()];
        }
        destination_history[0]                             = h0;
        destination_history[conv_channels()]       = h1;
        destination_history[2LL * conv_channels()] = h2;
    }
};

template <class StateT>
__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const StateT* base,
                                                const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_qk_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                     coord.dqk_base);
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 StateT* base, const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_qk_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                      coord.dqk_base);
    }
}

// A state stored in FP16 is rounded after every token of a call, not only where it is stored: a
// call of several tokens, the record of a verification and the fold of its accepted tokens then
// give what the same tokens give one call each, whatever the drafts were.
template <class StateT>
__device__ __forceinline__ void round_state_tile(float (&state)[kDvPerWarp][kQkPerLane]) {
    if constexpr (std::is_same_v<StateT, __half>) {
        static_assert(kQkPerLane == 4);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            const float2 lo = __half22float2(__floats2half2_rn(state[r][0], state[r][1]));
            const float2 hi = __half22float2(__floats2half2_rn(state[r][2], state[r][3]));
            state[r][0]     = lo.x;
            state[r][1]     = lo.y;
            state[r][2]     = hi.x;
            state[r][3]     = hi.y;
        }
    }
}

template <bool NormalizeInputs, class Effects, class StateT, class Access>
__device__ __forceinline__ void
run_recurrent_sequence(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                       const RecurrentCoordinates& coord, std::int32_t valid) {
    RawQkLane key = load_raw_qk_lane(access.key_ptr(coord, 0), coord.dqk_base);
    Effects::observe_key(access, coord, 0, key);
    normalize_qk_lane<NormalizeInputs>(key.value, coord.lane);

    for (std::int32_t token = 0; token < valid; ++token) {
        const RawGatePair gate = access.load_gate(coord, token);
        const RawValueLane value =
            load_value_lane(access.value_ptr(coord, token), coord.lane, coord.dv_base);
        Effects::observe_value_gate(access, coord, token, value, gate);

        apply_gdn_transition(state, key.value, value.value, expf(gate.g), gate.beta, coord.lane);

        if (token + 1 < valid) {
            key = load_raw_qk_lane(access.key_ptr(coord, token + 1), coord.dqk_base);
            Effects::observe_key(access, coord, token + 1, key);
            normalize_qk_lane<NormalizeInputs>(key.value, coord.lane);
        }

        Effects::template publish_output<NormalizeInputs>(state, access, coord, token);
        // The last token's rounding is the store's.
        if (token + 1 < valid) { round_state_tile<StateT>(state); }
    }
}

template <class Access>
__device__ __forceinline__ void zero_output_suffix(const Access& access,
                                                   const RecurrentCoordinates& coord,
                                                   std::int32_t valid, std::int32_t width) {
    if (coord.lane < kDvPerWarp) {
        for (std::int32_t token = valid; token < width; ++token) {
            access.output_ptr(coord, token)[coord.dv_base + coord.lane] = __float2bfloat16(0.0f);
        }
    }
}

template <bool NormalizeInputs, class StateT>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_bf16_direct_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 const StateT* __restrict__ state_read,
                                 StateT* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                 std::int32_t width, head_map heads, float scale) {
    ninfer::pdl::arch_release_wait();
    const DirectAccess<StateT> access{q,     k,          v,   g,     beta, state_read,
                                      state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<NormalizeInputs, OutputEffects, StateT>(state, access, coord, width);
    store_state_tile(state, access.state_write_base(coord), coord);
}

template <bool NormalizeInputs, class StateT>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_batch_update_kernel(BatchUpdateAccess<StateT> access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<NormalizeInputs, OutputEffects, StateT>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
}

// A record window's keys, queries, this CTA's value rows and gates, staged before the recurrence,
// with each token's normalization factors and decay, which the CTA's warps form once for all.
inline constexpr int kRecordMaxTokens = 16;

struct RecordStage {
    __align__(16) __nv_bfloat16 key[kRecordMaxTokens][kStateDim];
    __align__(16) __nv_bfloat16 query[kRecordMaxTokens][kStateDim];
    __align__(16) __nv_bfloat16 value[kRecordMaxTokens][kBlockDv];
    uint2 gate[kRecordMaxTokens];
    float key_factor[kRecordMaxTokens];
    float query_factor[kRecordMaxTokens];
    float alpha[kRecordMaxTokens];
};

// normalize_qk_lane's factor of a staged key or query, in lane 0.
__device__ __forceinline__ float staged_qk_factor(const __nv_bfloat16 (&row)[kStateDim],
                                                  const RecurrentCoordinates& coord) {
    const RawQkLane raw = load_raw_qk_lane(row, coord.dqk_base);
    float sum           = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { sum += raw.value[i] * raw.value[i]; }
    sum = warp_reduce_sum(sum);
    return coord.lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
}

template <bool Masked, class StateT>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_record_kernel(RecordAccess<Masked, StateT> access) {
    __shared__ RecordStage stage;
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // Verification leaves the persistent state unchanged: it was last written by the preceding
    // round's fold, which completes before this round's graph starts, and its slot comes from the
    // round's ingress. The tile therefore loads before waiting on the projection that feeds q/k/v.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::enter_streaming();
    pdl::arch_release_wait();
    access.q                   = pdl::arch_coherent(access.q);
    access.k                   = pdl::arch_coherent(access.k);
    access.v                   = pdl::arch_coherent(access.v);
    const std::int32_t valid   = access.active_columns(coord);
    const int tid              = coord.warp * kWarpSize + coord.lane;
    constexpr int kThreads     = kWarpSize * kNumWarps;
    constexpr int kRowChunks   = kStateDim * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
    constexpr int kValueChunks = kBlockDv * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
    // The stage holds kRecordMaxTokens columns; a wider single-row copy round runs its columns
    // window by window over the state kept in registers.
    for (std::int32_t base = 0; base < valid; base += kRecordMaxTokens) {
        const std::int32_t count = min(kRecordMaxTokens, valid - base);
        if (base != 0) { __syncthreads(); }
        for (int i = tid; i < count * kRowChunks; i += kThreads) {
            const int token = i / kRowChunks;
            const int chunk = (i - token * kRowChunks) * 8;
            cp_async<16>(&stage.key[token][chunk], access.key_ptr(coord, base + token) + chunk);
            cp_async<16>(&stage.query[token][chunk], access.query_ptr(coord, base + token) + chunk);
        }
        for (int i = tid; i < count * kValueChunks; i += kThreads) {
            const int token = i / kValueChunks;
            const int chunk = (i - token * kValueChunks) * 8;
            cp_async<16>(&stage.value[token][chunk], access.value_ptr(coord, base + token) +
                                                         coord.state_tile * kBlockDv + chunk);
        }
        if (tid < count) { stage.gate[tid] = access.load_gate(coord, base + tid).bits; }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        for (int token = coord.warp; token < count; token += kNumWarps) {
            const float key_factor   = staged_qk_factor(stage.key[token], coord);
            const float query_factor = staged_qk_factor(stage.query[token], coord);
            if (coord.lane == 0) {
                stage.key_factor[token]   = key_factor;
                stage.query_factor[token] = query_factor;
                stage.alpha[token]        = expf(__uint_as_float(stage.gate[token].x));
            }
        }
        access.store_keys(coord, base, count, tid, kThreads, stage.key);
        access.store_values(coord, base, count, tid, kThreads, stage.value);
        access.store_gates(coord, base, count, tid, stage.gate);
        __syncthreads();

        // run_recurrent_sequence<true, OutputEffects> over the staged inputs, operation for
        // operation.
#pragma unroll 1
        for (std::int32_t token = 0; token < count; ++token) {
            RawQkLane key          = load_raw_qk_lane(stage.key[token], coord.dqk_base);
            const float key_factor = stage.key_factor[token];
#pragma unroll
            for (int i = 0; i < kQkPerLane; ++i) { key.value[i] *= key_factor; }
            float value = 0.0f;
            if (coord.lane < kDvPerWarp) {
                value = __bfloat162float(stage.value[token][coord.warp * kDvPerWarp + coord.lane]);
            }
            apply_gdn_transition(state, key.value, value, stage.alpha[token],
                                 __uint_as_float(stage.gate[token].y), coord.lane);

            RawQkLane query          = load_raw_qk_lane(stage.query[token], coord.dqk_base);
            const float query_factor = stage.query_factor[token];
#pragma unroll
            for (int i = 0; i < kQkPerLane; ++i) { query.value[i] *= query_factor; }
            publish_readout(state, query.value, access.output_ptr(coord, base + token),
                            coord.dv_base, coord.lane, access.scale);
            round_state_tile<StateT>(state);
        }
    }
    zero_output_suffix(access, coord, valid, access.width);
}

// Blocks of the fold a multiprocessor. Each takes every gridDim.x-th tile, so that a fold of tens
// of megabytes holds these blocks until it ends instead of queueing thousands: the kernels of other
// streams (the drafter's of a chained round) start beside it.
constexpr int kFoldBlocks = 4;

template <class Geometry, class StateT>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_fold_kernel(const NINFER_GRID_CONSTANT FoldAccess<Geometry, StateT> access,
                          std::int32_t active_rows, std::int32_t items) {
    for (std::int32_t item = blockIdx.x; item < items;
         item += static_cast<std::int32_t>(gridDim.x)) {
        const RecurrentCoordinates coord = access.coordinates(item, active_rows);
        const std::int32_t valid         = access.active_columns(coord);
        if (valid == 0) { continue; }
        __align__(16) float state[kDvPerWarp][kQkPerLane];
        load_state_tile(state, access.state_read_base(coord), coord);
        run_recurrent_sequence<true, FoldEffects, StateT>(state, access, coord, valid);
        access.store_final_state(coord, state);
        access.publish_final_conv_history(coord, valid);
    }
}

} // namespace ninfer::ops::detail::gated_delta_net
