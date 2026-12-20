#pragma once

#include "core/dtype.h"
#include "core/sealed_kv.h"
#include "ninfer/kv_cache_storage.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer {

inline constexpr std::int32_t kD256KVCacheHeadDim = 256;

/** Physical data/scale planes for one K or V vector. */
struct PagedKVVectorLayout {
    DType data_dtype                  = DType::BF16;
    std::int32_t data_leading_extent  = 0;
    DType scale_dtype                 = DType::U8;
    std::int32_t scale_leading_extent = 0;

    [[nodiscard]] constexpr bool has_scale() const noexcept { return scale_leading_extent != 0; }

    [[nodiscard]] std::size_t physical_bytes() const {
        return static_cast<std::size_t>(data_leading_extent) * dtype_size(data_dtype) +
               static_cast<std::size_t>(scale_leading_extent) * dtype_size(scale_dtype);
    }

    friend bool operator==(const PagedKVVectorLayout&, const PagedKVVectorLayout&) = default;
};

/** Resolved physical plane schema for one paged K/V layer. */
struct PagedKVStorageLayout {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    std::int32_t head_dim  = 0;
    PagedKVVectorLayout key;
    PagedKVVectorLayout value;

    [[nodiscard]] constexpr std::size_t planes_per_layer() const noexcept {
        return 2ULL + static_cast<std::size_t>(key.has_scale()) +
               static_cast<std::size_t>(value.has_scale());
    }

    [[nodiscard]] constexpr std::size_t logical_vector_bytes() const noexcept {
        return static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t);
    }

    [[nodiscard]] constexpr std::size_t logical_bytes_per_token_head() const noexcept {
        return 2ULL * logical_vector_bytes();
    }

    [[nodiscard]] std::size_t physical_bytes_per_token_head() const {
        return key.physical_bytes() + value.physical_bytes();
    }

    friend bool operator==(const PagedKVStorageLayout&, const PagedKVStorageLayout&) = default;
};

[[nodiscard]] inline PagedKVStorageLayout paged_kv_storage_layout(KvCacheStorage storage,
                                                                  std::int32_t head_dim) {
    if (head_dim <= 0) { throw std::invalid_argument("KV-cache head dimension must be positive"); }

    const auto symmetric = [=](PagedKVVectorLayout vector) {
        return PagedKVStorageLayout{storage, head_dim, vector, vector};
    };
    switch (storage) {
    case KvCacheStorage::BFloat16:
        return symmetric({DType::BF16, head_dim, DType::U8, 0});
    case KvCacheStorage::Float16:
        if (head_dim == kD256KVCacheHeadDim) {
            return symmetric({DType::FP16, head_dim, DType::U8, 0});
        }
        break;
    case KvCacheStorage::Int8Group64:
        if (head_dim == kD256KVCacheHeadDim) { return symmetric({DType::I8, 256, DType::FP16, 4}); }
        break;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        // RotorQuant rk8v4 (this fork only): the key plane is the same rotated INT8 coding as
        // Int8Group64; the value plane packs two signed 4-bit codes per byte (U8, half the
        // leading extent) with a finer 32-value scale group, so its scale plane is twice as wide.
        if (head_dim == kD256KVCacheHeadDim) {
            return {storage,
                    head_dim,
                    {DType::I8, head_dim, DType::FP16, 4},
                    {DType::U8, head_dim / 2, DType::FP16, 8}};
        }
        break;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        // rk4v4 and rk4v4-e8: both code planes pack two 4-bit codes per byte. Keys keep the INT8
        // coding's G64 scale plane; values are rk8v4's G32 plane.
        if (head_dim == kD256KVCacheHeadDim) {
            return {storage,
                    head_dim,
                    {DType::U8, head_dim / 2, DType::FP16, 4},
                    {DType::U8, head_dim / 2, DType::FP16, 8}};
        }
        break;
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        // rk2v4-e8: two code bytes per eight key dimensions (U8, a quarter of the leading extent)
        // over the four G64 FP16 scales; the value plane is rk8v4's.
        if (head_dim == kD256KVCacheHeadDim) {
            return {storage,
                    head_dim,
                    {DType::U8, head_dim / 4, DType::FP16, 4},
                    {DType::U8, head_dim / 2, DType::FP16, 8}};
        }
        break;
    case KvCacheStorage::Fp8E4M3Row256:
        if (head_dim == kD256KVCacheHeadDim) {
            return symmetric({DType::FP8_E4M3FN, 256, DType::FP16, 1});
        }
        break;
    case KvCacheStorage::Nvfp4Group16:
        if (head_dim == kD256KVCacheHeadDim) { return symmetric({DType::U8, 128, DType::U8, 16}); }
        break;
    case KvCacheStorage::Bf16Packed:
        // 384 bytes of codes and exponent nibbles and an 8-byte side record a row.
        if (head_dim == kD256KVCacheHeadDim) { return symmetric({DType::U8, 384, DType::U8, 8}); }
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        if (head_dim == kD256KVCacheHeadDim) {
            return {storage,
                    head_dim,
                    {DType::FP8_E4M3FN, 256, DType::FP16, 1},
                    {DType::U8, 128, DType::U8, 16}};
        }
        break;
    case KvCacheStorage::Mxfp8:
        // Inkling 2's own planes (models/inkling2/kv_format.h); no paged form.
        break;
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2:
        // A page of one role and head is one block of bytes (ops/kv_cache/sealed/format.h): codes,
        // block means and scales, `sealed_kv_row_bytes` a row.
        if (head_dim == kD256KVCacheHeadDim || head_dim == 128) {
            const int key_bits   = storage == KvCacheStorage::SealedK2V2 ? 2 : 4;
            const int value_bits = storage == KvCacheStorage::SealedK4V4 ? 4 : 2;
            return {storage,
                    head_dim,
                    {DType::U8, sealed_kv_row_bytes(key_bits, head_dim), DType::U8, 0},
                    {DType::U8, sealed_kv_row_bytes(value_bits, head_dim), DType::U8, 0}};
        }
        break;
    }
    throw std::invalid_argument(
        "unsupported paged KV-cache storage geometry: storage " +
        std::to_string(static_cast<int>(storage)) + ", head_dim " + std::to_string(head_dim));
}

} // namespace ninfer
