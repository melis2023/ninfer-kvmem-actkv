#pragma once

// Split-KV causal small-T attention partial kernels on sm_60 and sm_61 (Pascal): pure FP32 SIMT
// covering all nine supported D256 KV cache storages (BF16, the INT8 family, FP8, NVFP4, K8V4),
// with the exact same grids, active-split policies, fused appends, key partitions and unnormalized
// partial outputs as the other tiers, so every existing split reducer is shared unchanged.

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/e8_root_codec.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/small_t.cuh"
#include "ops/softmax_attention/dense/causal_cache/sm60/kv_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm60_attention {

enum class SplitFamily : int { Bf16, Int8, Quantized };

// Compile-time descriptor of a KV cache storage for Pascal's small-T kernel.
template <SplitFamily FamilyVal, Coding KeyCodingVal, Coding ValueCodingVal, bool RotatedKeysVal,
          KvKeyCoding I8KeyVal = KvKeyCoding::Int8, bool I8PackedVal = false>
struct SmallTProfile {
    static constexpr SplitFamily kFamily     = FamilyVal;
    static constexpr Coding kKey             = KeyCodingVal;
    static constexpr Coding kValue           = ValueCodingVal;
    static constexpr bool kRotatedKeys       = RotatedKeysVal;
    static constexpr KvKeyCoding kI8Key      = I8KeyVal;
    static constexpr bool kI8PackedValues    = I8PackedVal;
    static constexpr bool kKeyFp8            = (KeyCodingVal == Coding::Fp8);
    static constexpr bool kValueFp8          = (ValueCodingVal == Coding::Fp8);
    static constexpr bool kNvfp4Append       = (FamilyVal == SplitFamily::Quantized) && (!kKeyFp8 || !kValueFp8);
};

template <typename Geometry, typename Profile, int RowsPerWarp, typename CacheInput>
__launch_bounds__(256) __global__
    void causal_attention_small_t_sm60_kernel(
        const __nv_bfloat16* __restrict__ q, CacheInput input,
        const std::int32_t* __restrict__ pos, void* __restrict__ cache_k,
        void* __restrict__ cache_v, void* __restrict__ cache_k_scale,
        void* __restrict__ cache_v_scale, const std::int32_t* __restrict__ block_tables,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ table_rows,
        std::int32_t table_stride, std::int32_t tokens, std::int32_t full_width,
        std::int32_t column_begin, std::int32_t logical_capacity, std::int32_t wave_splits,
        float scale, float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l, CausalKeyPartition partition) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    constexpr int D            = kHeadDim;
    constexpr int Bc           = kTile;
    constexpr int Warps        = 8;
    constexpr int Threads      = Warps * 32;
    constexpr int TileRows     = Warps * RowsPerWarp; // 8 (T=1) or 16 (T>1)
    constexpr int PageIds      = 64;
    constexpr float kLog2E     = 1.4426950408889634074f;
    constexpr unsigned FullMsk = 0xffffffffu;

    // Union reuses the attention staging for fused append scratch (<= 8 KiB) before Q loads.
    // RowsPerWarp=1: 17.1 KiB + 0.25 KiB = 17.4 KiB; RowsPerWarp=2: 26.1 KiB + 0.25 KiB = 26.4 KiB.
    __shared__ std::int32_t physical_pages_s[PageIds];
    __shared__ union alignas(16) {
        struct {
            float q_s[TileRows][D];
            float kv_s[Bc][kKvStride];
            float p_s[TileRows][Bc];
        } attn;
        float scratch[Warps * D]; // 8 KiB: holds up to 8 tokens of H64 or 8 warps of NVFP4 rows
    } shared;

    const int kv_head     = static_cast<int>(blockIdx.x);
    const int kv_heads    = static_cast<int>(gridDim.x);
    const int q_heads     = kv_heads * Geometry::GroupSize;
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = static_cast<int>(blockIdx.z);
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int row_count   = tokens * Geometry::GroupSize;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }

    const std::int64_t column_base =
        static_cast<std::int64_t>(column_begin) + static_cast<std::int64_t>(batch) * full_width;
    q += static_cast<std::int64_t>(D) * q_heads * column_base;
    pos += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(D) * kv_heads * column_base;
        input.v += static_cast<std::int64_t>(D) * kv_heads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if (batch > 0) {
        partial_acc += static_cast<std::int64_t>(batch) * D * q_heads * tokens * split_count;
        partial_m += static_cast<std::int64_t>(batch) * q_heads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * q_heads * tokens * split_count;
    }

    const auto write_neutral = [&]() {
        for (int row = tid; row < row_count; row += Threads) {
            int q_head = 0;
            int token  = 0;
            causal_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (causal_valid_q_head<Geometry>(kv_head, q_head, kv_heads)) {
                partial_m[causal_partial_stat_index(q_head, token, split, tokens, q_heads)] =
                    -CUDART_INF_F;
                partial_l[causal_partial_stat_index(q_head, token, split, tokens, q_heads)] = 0.0f;
            }
        }
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D;
            const int d   = idx - row * D;
            int q_head    = 0;
            int token     = 0;
            causal_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (causal_valid_q_head<Geometry>(kv_head, q_head, kv_heads)) {
                partial_acc[causal_partial_acc_index(q_head, d, token, split, tokens, q_heads)] =
                    0.0f;
            }
        }
    };

    if (kv_head < 0 || kv_head >= kv_heads || tokens < 1 || split_count <= 0) { return; }
    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const int live_end = last_pos + 1;
    const int window   = causal_small_t_tile_window(first_pos, tokens, logical_capacity);
    int default_active = 0;
    if constexpr (Profile::kFamily == SplitFamily::Bf16) {
        default_active = causal_small_t_active_splits<Geometry, false>(window, split_count, tokens);
    } else if constexpr (Profile::kFamily == SplitFamily::Int8) {
        default_active =
            causal_small_t_active_splits<Geometry, true>(window, split_count, tokens, wave_splits);
    } else {
        default_active = causal_small_t_quantized_active_splits<Geometry>(window, split_count, tokens);
    }
    const int active_split_count =
        causal_small_t_partition_active(partition, window, default_active, split_count);
    if (split >= active_split_count) { return; }

    int split_start = 0;
    int split_end   = 0;
    if (partition.segmented() || partition.strided()) {
        causal_small_t_partition_range(partition, window, split, active_split_count, split_start,
                                       split_end);
    } else if constexpr (Profile::kFamily == SplitFamily::Quantized) {
        const int logical_tiles = div_up(window, Bc);
        const bool tile_split   = logical_tiles >= active_split_count;
        if (tokens == 1) {
            const int first_owned_tile = split * logical_tiles / active_split_count;
            const int end_owned_tile   = (split + 1) * logical_tiles / active_split_count;
            split_start                = first_owned_tile * Bc;
            split_end                  = min(end_owned_tile * Bc, window);
        } else {
            const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count)
                                                   : div_up(window, active_split_count);
            split_start               = split * units_per_split * (tile_split ? Bc : 1);
            split_end                 = min(split_start + units_per_split * (tile_split ? Bc : 1), window);
        }
    } else {
        const int logical_tiles   = div_up(window, Bc);
        const bool tile_split     = logical_tiles >= active_split_count;
        const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count)
                                               : div_up(window, active_split_count);
        split_start               = split * units_per_split * (tile_split ? Bc : 1);
        const int split_limit     = split_start + units_per_split * (tile_split ? Bc : 1);
        split_end                 = (split_limit < window) ? split_limit : window;
    }
    if (split_start >= split_end) {
        write_neutral();
        return;
    }

    const int load_end      = split_end < live_end ? split_end : live_end;
    const int first_tile    = (split_start / Bc) * Bc;
    const int key_blocks    = div_up(split_end - first_tile, Bc);
    const int first_page    = first_tile >> kPagedKVPageShift;
    const int page_count    = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    const bool staged_pages = page_count <= PageIds;
    if (staged_pages) {
        for (int page = tid; page < page_count; page += Threads) {
            physical_pages_s[page] = block_table[first_page + page];
        }
    }
    __syncthreads();
    if (partition.strided() && staged_pages) {
        causal_small_t_localize_pages(physical_pages_s, page_count, partition);
    }
    const auto page_at = [&](int key) -> int {
        if (staged_pages) { return physical_pages_s[(key >> kPagedKVPageShift) - first_page]; }
        const int physical = block_table[key >> kPagedKVPageShift];
        return partition.strided() ? causal_strided_page(physical, partition) : physical;
    };

    // Fused append: the owning split writes any newly appended rows falling in [split_start, split_end).
    if constexpr (CacheInput::writes_cache) {
        if constexpr (Profile::kFamily == SplitFamily::Bf16) {
            auto* k_plane = static_cast<__nv_bfloat16*>(cache_k);
            auto* v_plane = static_cast<__nv_bfloat16*>(cache_v);
            for (int chunk = tid; chunk < valid_tokens * (D / 8); chunk += Threads) {
                const int token = chunk / (D / 8);
                const int d     = (chunk - token * (D / 8)) * 8;
                const int p_tok = pos[token];
                if (p_tok >= split_start && p_tok < split_end && p_tok >= 0 &&
                    p_tok < logical_capacity) {
                    const int page = page_at(p_tok);
                    if (page < 0) { continue; }
                    const std::int64_t new_off = kv_cache_int8_new_index(kv_head, d, token, kv_heads);
                    const std::int64_t cache_off =
                        causal_cache_index(page, kv_head, d, p_tok & kPagedKVPageMask, kv_heads);
                    store_vec(&k_plane[cache_off], load_vec<int4>(&input.k[new_off]));
                    store_vec(&v_plane[cache_off], load_vec<int4>(&input.v[new_off]));
                }
            }
            __syncthreads();
        } else if constexpr (Profile::kFamily == SplitFamily::Int8) {
            auto* k_i8      = static_cast<std::int8_t*>(cache_k);
            auto* v_i8      = static_cast<std::int8_t*>(cache_v);
            auto* k_scale   = static_cast<__half*>(cache_k_scale);
            auto* v_scale   = static_cast<__half*>(cache_v_scale);
            float* k_h64_s  = shared.scratch;
            constexpr int KeyGroups = kKVCacheInt8Groups;
            for (int pair = warp; pair < valid_tokens * KeyGroups; pair += Warps) {
                const int token    = pair / KeyGroups;
                const int grp      = pair - token * KeyGroups;
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int d0            = grp * kKVCacheInt8Group + lane;
                const int d1            = d0 + 32;
                const std::int64_t src0 = kv_cache_int8_new_index(kv_head, d0, token, kv_heads);
                const std::int64_t src1 = kv_cache_int8_new_index(kv_head, d1, token, kv_heads);
                float k_h64[2] = {__bfloat162float(input.k[src0]), __bfloat162float(input.k[src1])};
                hadamard_d64_fragment_inplace(k_h64, lane);
                k_h64_s[token * D + d0] = k_h64[0];
                k_h64_s[token * D + d1] = k_h64[1];
            }
            __syncthreads();
            for (int pair = warp; pair < valid_tokens * KeyGroups; pair += Warps) {
                const int token    = pair / KeyGroups;
                const int grp      = pair - token * KeyGroups;
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int physical_page = page_at(position);
                if (physical_page < 0) { continue; }
                const int page_offset   = position & kPagedKVPageMask;
                const int d0            = grp * kKVCacheInt8Group + lane;
                const int d1            = d0 + 32;
                const std::int64_t src0 = kv_cache_int8_new_index(kv_head, d0, token, kv_heads);
                const std::int64_t src1 = kv_cache_int8_new_index(kv_head, d1, token, kv_heads);
                float k_out[2];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int dh   = lane + half * 32;
                    const float x0 = k_h64_s[token * D + dh];
                    const float x1 = k_h64_s[token * D + kKVCacheInt8Group + dh];
                    const float x2 = k_h64_s[token * D + 2 * kKVCacheInt8Group + dh];
                    const float x3 = k_h64_s[token * D + 3 * kKVCacheInt8Group + dh];
                    k_out[half] = normalized_hadamard_d256_group_value_from_h64(x0, x1, x2, x3, grp);
                }
                kv_cache_i8_family_store_key_group<Profile::kI8Key>(
                    k_i8, k_scale, physical_page, kv_head, grp, page_offset, lane, k_out[0],
                    k_out[1], kv_heads);
                const float vv0      = __bfloat162float(input.v[src0]);
                const float vv1      = __bfloat162float(input.v[src1]);
                const float vamax_lo = warp_max(fabsf(vv0), FullMsk);
                const float vamax_hi = warp_max(fabsf(vv1), FullMsk);
                const auto v_quant   = Profile::kI8PackedValues
                                           ? kv_cache_int4_quant_params(vamax_lo)
                                           : kv_cache_int8_quant_params(fmaxf(vamax_lo, vamax_hi));
                const auto v_quant_hi =
                    Profile::kI8PackedValues ? kv_cache_int4_quant_params(vamax_hi) : v_quant;
                if constexpr (Profile::kI8PackedValues) {
                    const std::int8_t c0 = kv_cache_int4_quant_code(vv0, v_quant.inverse_scale);
                    const std::int8_t c1 = kv_cache_int4_quant_code(vv1, v_quant_hi.inverse_scale);
                    const int partner0   = __shfl_xor_sync(FullMsk, static_cast<int>(c0), 1);
                    const int partner1   = __shfl_xor_sync(FullMsk, static_cast<int>(c1), 1);
                    if ((lane & 1) == 0) {
                        auto* packed_v                 = reinterpret_cast<std::uint8_t*>(v_i8);
                        const std::int64_t packed_base = kv_cache_int4_value_code_index(
                            physical_page, kv_head, grp * (kKVCacheInt8Group / 2), page_offset,
                            kv_heads);
                        packed_v[packed_base + (lane >> 1)] =
                            kv_cache_int4_pack(c0, static_cast<std::int8_t>(partner0));
                        packed_v[packed_base + (lane >> 1) + 16] =
                            kv_cache_int4_pack(c1, static_cast<std::int8_t>(partner1));
                    }
                } else {
                    v_i8[kv_cache_int8_quant_code_index(physical_page, kv_head, d0, page_offset,
                                                        kv_heads)] =
                        kv_cache_int8_quant_code(vv0, v_quant.inverse_scale);
                    v_i8[kv_cache_int8_quant_code_index(physical_page, kv_head, d1, page_offset,
                                                        kv_heads)] =
                        kv_cache_int8_quant_code(vv1, v_quant.inverse_scale);
                }
                if (lane == 0) {
                    if constexpr (Profile::kI8PackedValues) {
                        v_scale[kv_cache_int4_value_scale_index(
                            physical_page, kv_head, 2 * grp, page_offset, kv_heads)] = v_quant.scale;
                        v_scale[kv_cache_int4_value_scale_index(
                            physical_page, kv_head, 2 * grp + 1, page_offset, kv_heads)] =
                            v_quant_hi.scale;
                    } else {
                        v_scale[kv_cache_int8_quant_scale_index(
                            physical_page, kv_head, grp, page_offset, kv_heads)] = v_quant.scale;
                    }
                }
            }
            __syncthreads();
        } else {
            // Quantized (FP8, NVFP4, K8V4) fused append.
            auto* k_u8     = static_cast<std::uint8_t*>(cache_k);
            auto* v_u8     = static_cast<std::uint8_t*>(cache_v);
            float* row_s   = Profile::kNvfp4Append ? shared.scratch + warp * D : nullptr;
            for (int token = warp; token < valid_tokens; token += Warps) {
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int physical_page = page_at(position);
                if (physical_page < 0) { continue; }
                const int page_offset = position & kPagedKVPageMask;
                const auto store_fp8  = [&](std::uint8_t* plane, __half* scales,
                                           const float (&values)[8]) {
                    float local_absmax = 0.0f;
#pragma unroll
                    for (float value : values) { local_absmax = fmaxf(local_absmax, fabsf(value)); }
                    const auto quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMsk));
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        plane[kv_cache_fp8_code_index(physical_page, kv_head, lane + 32 * r,
                                                      page_offset, kv_heads)] =
                            kv_cache_fp8_quant_code(values[r], quant.inverse_scale);
                    }
                    if (lane == 0) {
                        scales[kv_cache_fp8_scale_index(physical_page, kv_head, page_offset,
                                                        kv_heads)] = quant.scale;
                    }
                };
                const auto store_nvfp4 = [&](std::uint8_t* plane, std::uint8_t* scales,
                                             const float (&values)[8]) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) { row_s[lane + 32 * r] = values[r]; }
                    __syncwarp();
                    if (lane < kKVCacheNvfp4Groups) {
                        const auto quantized =
                            kv_cache_nvfp4_quantize_group16(row_s + lane * kKVCacheNvfp4Group);
                        const std::int64_t code_offset = kv_cache_nvfp4_code_index(
                            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset,
                            kv_heads);
                        store_vec(plane + code_offset,
                                  make_uint2(quantized.codes_lo, quantized.codes_hi));
                        scales[kv_cache_nvfp4_scale_index(physical_page, kv_head, lane, page_offset,
                                                          kv_heads)] = quantized.scale;
                    }
                    __syncwarp();
                };
                float values[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    values[r] = __bfloat162float(
                        input.k[kv_cache_fp8_src_index(kv_head, lane + 32 * r, token, kv_heads)]);
                }
                normalized_hadamard_d256_inplace(values, lane);
                if constexpr (Profile::kKeyFp8) {
                    store_fp8(k_u8, static_cast<__half*>(cache_k_scale), values);
                } else {
                    store_nvfp4(k_u8, static_cast<std::uint8_t*>(cache_k_scale), values);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    values[r] = __bfloat162float(
                        input.v[kv_cache_fp8_src_index(kv_head, lane + 32 * r, token, kv_heads)]);
                }
                if constexpr (Profile::kValueFp8) {
                    store_fp8(v_u8, static_cast<__half*>(cache_v_scale), values);
                } else {
                    normalized_hadamard_d256_inplace(values, lane);
                    store_nvfp4(v_u8, static_cast<std::uint8_t*>(cache_v_scale), values);
                }
            }
            __syncthreads();
        }
    }

    const int load_k = tid >> 3;
    const int sub    = tid & 7;

    // Sweep row_count in tiles of TileRows (8 for T=1, 16 for T>1 -> <= 3 passes at max 48 rows).
    for (int row_base = 0; row_base < row_count; row_base += TileRows) {
        for (int r = warp; r < TileRows; r += Warps) {
            const int row = row_base + r;
            int q_head    = 0;
            int token     = 0;
            causal_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            const bool live =
                row < row_count && causal_valid_q_head<Geometry>(kv_head, q_head, kv_heads);
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals[i] = live ? __bfloat162float(__ldg(
                                     q + causal_q_index(q_head, lane + 32 * i, token, q_heads)))
                               : 0.0f;
            }
            if constexpr (Profile::kRotatedKeys) { normalized_hadamard_d256_inplace(vals, lane); }
#pragma unroll
            for (int i = 0; i < 8; ++i) { shared.attn.q_s[r][lane + 32 * i] = live ? vals[i] : 0.0f; }
        }
        __syncthreads();

        int qabs[RowsPerWarp];
        float m[RowsPerWarp];
        float l[RowsPerWarp];
        float o[RowsPerWarp][8];
        int warp_max_pos = -1;
#pragma unroll
        for (int rr = 0; rr < RowsPerWarp; ++rr) {
            const int row = row_base + warp * RowsPerWarp + rr;
            qabs[rr]      = row < row_count ? pos[row / Geometry::GroupSize] : -1;
            warp_max_pos  = max(warp_max_pos, qabs[rr]);
            m[rr]         = -CUDART_INF_F;
            l[rr]         = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { o[rr][i] = 0.0f; }
        }

        for (int block = 0; block < key_blocks; ++block) {
            const int k0   = first_tile + block * Bc;
            const int page = page_at(k0);
            if (partition.strided() && page < 0) { continue; }
            const int key_load   = k0 + load_k;
            const bool load_live = key_load >= split_start && key_load < load_end;
            const std::int64_t row_kv =
                (static_cast<std::int64_t>(page) * kv_heads + kv_head) * kPagedKVPageSize +
                (key_load & kPagedKVPageMask);

            // Phase 1: S = Q K^T over four 64-dim slices.
            float s[RowsPerWarp];
#pragma unroll
            for (int rr = 0; rr < RowsPerWarp; ++rr) { s[rr] = 0.0f; }

#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const int d0 = slice * kSliceDim;
                float vals[8];
                if (load_live) {
                    if constexpr (Profile::kFamily == SplitFamily::Bf16 && CacheInput::writes_cache) {
                        const int new_tok = key_load - first_pos;
                        if (key_load >= first_pos && new_tok < valid_tokens) {
                            decode_bf16x8<true>(
                                input.k + kv_cache_int8_new_index(kv_head, d0 + 8 * sub, new_tok,
                                                                  kv_heads),
                                vals);
                        } else {
                            decode_row8<Profile::kKey, false>(cache_k, cache_k_scale, row_kv,
                                                              d0 + 8 * sub, vals);
                        }
                    } else {
                        decode_row8<Profile::kKey, !CacheInput::writes_cache>(
                            cache_k, cache_k_scale, row_kv, d0 + 8 * sub, vals);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0f; }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) { shared.attn.kv_s[load_k][8 * sub + i] = vals[i]; }
                __syncthreads();

                if (warp_max_pos >= k0) {
                    const float* kp = &shared.attn.kv_s[lane][0];
#pragma unroll 8
                    for (int d = 0; d < kSliceDim; ++d) {
                        const float kv = kp[d];
#pragma unroll
                        for (int rr = 0; rr < RowsPerWarp; ++rr) {
                            s[rr] = fmaf(shared.attn.q_s[warp * RowsPerWarp + rr][d0 + d], kv, s[rr]);
                        }
                    }
                }
                __syncthreads();
            }

            // Online softmax over the tile's 32 keys.
            if (warp_max_pos >= k0) {
                const int key = k0 + lane;
#pragma unroll
                for (int rr = 0; rr < RowsPerWarp; ++rr) {
                    const bool keep =
                        qabs[rr] >= 0 && key >= split_start && key < load_end && key <= qabs[rr];
                    const float sc = keep ? s[rr] * scale : -CUDART_INF_F;
                    const float bm = warp_max(sc, FullMsk);
                    const float nm = fmaxf(m[rr], bm);
                    const float alpha =
                        (m[rr] == -CUDART_INF_F) ? 0.0f : exp2_approx((m[rr] - nm) * kLog2E);
                    const float p = (nm > -CUDART_INF_F && sc > -CUDART_INF_F)
                                        ? exp2_approx((sc - nm) * kLog2E)
                                        : 0.0f;
                    shared.attn.p_s[warp * RowsPerWarp + rr][lane] = p;
                    l[rr]                                          = l[rr] * alpha + warp_sum(p, FullMsk);
                    m[rr]                                          = nm;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { o[rr][i] *= alpha; }
                }
            }
            __syncwarp();

            // Phase 2: O += P V over four 64-dim slices.
#pragma unroll
            for (int slice = 0; slice < 4; ++slice) {
                const int d0 = slice * kSliceDim;
                float vals[8];
                if (load_live) {
                    if constexpr (Profile::kFamily == SplitFamily::Bf16 && CacheInput::writes_cache) {
                        const int new_tok = key_load - first_pos;
                        if (key_load >= first_pos && new_tok < valid_tokens) {
                            decode_bf16x8<true>(
                                input.v + kv_cache_int8_new_index(kv_head, d0 + 8 * sub, new_tok,
                                                                  kv_heads),
                                vals);
                        } else {
                            decode_row8<Profile::kValue, false>(cache_v, cache_v_scale, row_kv,
                                                                d0 + 8 * sub, vals);
                        }
                    } else {
                        decode_row8<Profile::kValue, !CacheInput::writes_cache>(
                            cache_v, cache_v_scale, row_kv, d0 + 8 * sub, vals);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0f; }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) { shared.attn.kv_s[load_k][8 * sub + i] = vals[i]; }
                __syncthreads();

                if (warp_max_pos >= k0) {
                    float alo[RowsPerWarp], ahi[RowsPerWarp];
#pragma unroll
                    for (int rr = 0; rr < RowsPerWarp; ++rr) {
                        alo[rr] = o[rr][2 * slice];
                        ahi[rr] = o[rr][2 * slice + 1];
                    }
#pragma unroll 4
                    for (int k = 0; k < Bc; ++k) {
                        const float vlo = shared.attn.kv_s[k][lane];
                        const float vhi = shared.attn.kv_s[k][lane + 32];
#pragma unroll
                        for (int rr = 0; rr < RowsPerWarp; ++rr) {
                            const float pk = shared.attn.p_s[warp * RowsPerWarp + rr][k];
                            alo[rr]        = fmaf(pk, vlo, alo[rr]);
                            ahi[rr]        = fmaf(pk, vhi, ahi[rr]);
                        }
                    }
#pragma unroll
                    for (int rr = 0; rr < RowsPerWarp; ++rr) {
                        o[rr][2 * slice]     = alo[rr];
                        o[rr][2 * slice + 1] = ahi[rr];
                    }
                }
                __syncthreads();
            }
        }

        // Write unnormalized partial outputs for this tile's rows.
#pragma unroll
        for (int rr = 0; rr < RowsPerWarp; ++rr) {
            const int row = row_base + warp * RowsPerWarp + rr;
            if (row >= row_count) { continue; }
            int q_head = 0;
            int token  = 0;
            causal_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (!causal_valid_q_head<Geometry>(kv_head, q_head, kv_heads)) { continue; }
            if (lane == 0) {
                const std::int64_t stat_at =
                    causal_partial_stat_index(q_head, token, split, tokens, q_heads);
                partial_m[stat_at] = m[rr];
                partial_l[stat_at] = l[rr];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                partial_acc[causal_partial_acc_index(q_head, lane + 32 * i, token, split, tokens,
                                                     q_heads)] = o[rr][i];
            }
        }
        __syncthreads();
    }
#else
    (void)q;
    (void)input;
    (void)pos;
    (void)cache_k;
    (void)cache_v;
    (void)cache_k_scale;
    (void)cache_v_scale;
    (void)block_tables;
    (void)valid_columns;
    (void)table_rows;
    (void)table_stride;
    (void)tokens;
    (void)full_width;
    (void)column_begin;
    (void)logical_capacity;
    (void)wave_splits;
    (void)scale;
    (void)partial_acc;
    (void)partial_m;
    (void)partial_l;
    (void)partition;
#endif
}

} // namespace ninfer::ops::sm60_attention
