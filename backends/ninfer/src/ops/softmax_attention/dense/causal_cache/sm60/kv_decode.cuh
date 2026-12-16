#pragma once

// FP32 KV-plane decoders shared by Pascal's causal prompt (sm60/prompt.cu) and small-T
// (sm60/small_t.cuh) kernels. Decodes any of the eight stored D256 KV plane codings straight to
// FP32 without FP16 intermediate narrowing or saturation.

#include "ops/kv_cache/e8_root_codec.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::sm60_attention {

inline constexpr int kHeadDim  = 256;
inline constexpr int kTile     = 32;
inline constexpr int kSliceDim = 64;
inline constexpr int kKvStride = kSliceDim + 1; // 65 floats: bank-conflict-free QK and PV reads

enum class Coding : int { Bf16, Int8, Lloyd4, Int4E8, RootE8, Int4, Fp8, Nvfp4 };

template <Coding C>
__host__ __device__ constexpr int row_bytes() {
    if constexpr (C == Coding::Bf16) {
        return kHeadDim * 2;
    } else if constexpr (C == Coding::Int8 || C == Coding::Fp8) {
        return kHeadDim;
    } else if constexpr (C == Coding::RootE8) {
        return kKVCacheE8RootRowBytes;
    } else {
        return kHeadDim / 2;
    }
}

__device__ __forceinline__ void unpack_s8x4_scaled(unsigned word, float scale, float* out) {
    out[0] = static_cast<float>(static_cast<std::int8_t>(word & 0xffu)) * scale;
    out[1] = static_cast<float>(static_cast<std::int8_t>((word >> 8) & 0xffu)) * scale;
    out[2] = static_cast<float>(static_cast<std::int8_t>((word >> 16) & 0xffu)) * scale;
    out[3] = static_cast<float>(static_cast<std::int8_t>((word >> 24) & 0xffu)) * scale;
}

template <bool ReadOnly, class T>
__device__ __forceinline__ T load_plane(const T* ptr) {
    if constexpr (ReadOnly) {
        return __ldg(ptr);
    } else {
        return *ptr;
    }
}

template <bool ReadOnly = true>
__device__ __forceinline__ void decode_bf16x8(const __nv_bfloat16* src, float (&out)[8]) {
    const uint4 v = load_plane<ReadOnly>(reinterpret_cast<const uint4*>(src));
    out[0]        = __uint_as_float(v.x << 16);
    out[1]        = __uint_as_float(v.x & 0xffff0000u);
    out[2]        = __uint_as_float(v.y << 16);
    out[3]        = __uint_as_float(v.y & 0xffff0000u);
    out[4]        = __uint_as_float(v.z << 16);
    out[5]        = __uint_as_float(v.z & 0xffff0000u);
    out[6]        = __uint_as_float(v.w << 16);
    out[7]        = __uint_as_float(v.w & 0xffff0000u);
}

// Decode 8 contiguous dimensions [d, d + 8) (d a multiple of 8) of plane row `row` to FP32.
// Pass ReadOnly = false when the same CTA may have written to `plane`/`scales` earlier in the
// kernel (Pascal's __ldg texture cache is not coherent with same-CTA global stores).
template <Coding C, bool ReadOnly = true>
__device__ __forceinline__ void decode_row8(const void* plane, const void* scales, std::int64_t row,
                                            int d, float (&out)[8]) {
    const auto* base = static_cast<const std::uint8_t*>(plane) + row * row_bytes<C>();
    if constexpr (C == Coding::Bf16) {
        decode_bf16x8<ReadOnly>(reinterpret_cast<const __nv_bfloat16*>(base) + d, out);
    } else if constexpr (C == Coding::Int8) {
        const uint2 v = load_plane<ReadOnly>(reinterpret_cast<const uint2*>(base + d));
        const float s = __half2float(load_plane<ReadOnly>(
            static_cast<const __half*>(scales) + row * kKVCacheInt8Groups + (d >> 6)));
        unpack_s8x4_scaled(v.x, s, out);
        unpack_s8x4_scaled(v.y, s, out + 4);
    } else if constexpr (C == Coding::Lloyd4) {
        const unsigned word =
            load_plane<ReadOnly>(reinterpret_cast<const unsigned*>(base + (d >> 1)));
        const float s = __half2float(load_plane<ReadOnly>(
            static_cast<const __half*>(scales) + row * kKVCacheInt8Groups + (d >> 6)));
        unpack_s8x4_scaled(kv_cache_lloyd4_expand4(word), s, out);
        unpack_s8x4_scaled(kv_cache_lloyd4_expand4(word >> 16), s, out + 4);
    } else if constexpr (C == Coding::Int4E8 || C == Coding::Int4) {
        const unsigned word =
            load_plane<ReadOnly>(reinterpret_cast<const unsigned*>(base + (d >> 1)));
        const std::int64_t scale_at = C == Coding::Int4E8 ? row * kKVCacheInt8Groups + (d >> 6)
                                                          : row * kKVCacheInt4ValueGroups + (d >> 5);
        const float s =
            __half2float(load_plane<ReadOnly>(static_cast<const __half*>(scales) + scale_at));
        const unsigned flipped = word ^ 0x88888888u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = static_cast<float>(static_cast<int>((flipped >> (4 * i)) & 0xfu) - 8) * s;
        }
    } else if constexpr (C == Coding::RootE8) {
        const unsigned block =
            load_plane<ReadOnly>(reinterpret_cast<const std::uint16_t*>(base + (d >> 2)));
        const float s = __half2float(load_plane<ReadOnly>(
            static_cast<const __half*>(scales) + row * kKVCacheInt8Groups + (d >> 6)));
        const uint2 decoded = kv_cache_e8_root_decode_block(block & 0xffu, (block >> 8) & 0xffu);
        unpack_s8x4_scaled(decoded.x, s, out);
        unpack_s8x4_scaled(decoded.y, s, out + 4);
    } else if constexpr (C == Coding::Fp8) {
        const uint2 v = load_plane<ReadOnly>(reinterpret_cast<const uint2*>(base + d));
        const float s =
            __half2float(load_plane<ReadOnly>(static_cast<const __half*>(scales) + row)) * 256.0f;
        const unsigned words[2] = {v.x, v.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 f0 = __half22float2(kv_cache_fp8_code2_to_half2_x2m8(words[j]));
            const float2 f1 = __half22float2(kv_cache_fp8_code2_to_half2_x2m8(words[j] >> 16));
            out[4 * j + 0]  = f0.x * s;
            out[4 * j + 1]  = f0.y * s;
            out[4 * j + 2]  = f1.x * s;
            out[4 * j + 3]  = f1.y * s;
        }
    } else {
        // Nvfp4: 8 E2M1 codes (4 bytes) lie inside one G16 group (d is a multiple of 8).
        const unsigned word =
            load_plane<ReadOnly>(reinterpret_cast<const unsigned*>(base + (d >> 1)));
        const std::uint8_t sc = load_plane<ReadOnly>(
            static_cast<const std::uint8_t*>(scales) + row * kKVCacheNvfp4Groups + (d >> 4));
        const float s = kv_cache_nvfp4_scale_to_float(sc);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 f = __half22float2(kv_cache_e2m1x2_to_half2(word >> (8 * b)));
            out[2 * b + 0] = f.x * s;
            out[2 * b + 1] = f.y * s;
        }
    }
}

} // namespace ninfer::ops::sm60_attention
