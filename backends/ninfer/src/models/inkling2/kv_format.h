#pragma once

// Inkling 2's KV-cache storage (--kv-dtype). A cache row is one KV head of one position, its
// 128 values in one block: codes and scales in two planes of a visit (executor.cpp). The codings
// are the engine's 128-wide row codings (ops/kv_cache/row128.h).
//
// Only the eight full-attention visits store planes (int8: Int8G64 keys and values; rk8v4:
// Int8G64 keys and Int4G32 values; rk4v4: Lloyd4 keys and Int4G32 values; mxfp8: Mxfp8 keys and
// values; fp8: Fp8Row keys and values; nvfp4: Nvfp4G16 keys and values; k8v4: Fp8Row keys and
// Nvfp4G16 values; rk4v4-e8 and rk2v4-e8: Int4E8 or RootE8 keys and Int4G32 values; bf16p is
// refused, its packing keeping BF16 values where the cache holds F16); the windowed visits' rings, the convolution histories and the DSpark drafter's caches
// stay F16 whatever the flag says. Rounding the rings' rows to MXFP8 as well raised WikiText's
// mean NLL (+0.029% against +0.024% over 67,977 tokens, +0.091% against +0.015% over 9,718) and
// saves no memory, since a ring's size does not grow with the context. The rows are stored
// unrotated: Inkling's K and V come out of their convolutions clipped and RMS-normed, and rotating
// the keys as Flint's rk4v4 does (row128.h) raised the mean NLL over 67,977 tokens, rk8v4's from
// 1.784735 to 1.784842 and rk4v4's from 1.785611 to 1.785690.
//
// With sk4v4, sk4v2 and sk2v2 the full visits store sealed pages beside an edge store a sequence
// (models/sealed_sequences.h).

#include "core/sealed_kv.h"
#include "ninfer/kv_cache_storage.h"
#include "ops/kv_cache/row128.h"

#include <cstdint>

namespace ninfer::models::inkling2 {

using ops::kv128::KvCoding;
using ops::kv128::kKvRowDims;
using ops::kv128::kv_code_bytes;
using ops::kv128::kv_scale_bytes;
using ops::kv128::KvPlaneView;

struct KvPlane {
    KvCoding coding = KvCoding::F16;
};

struct KvFormat {
    KvCacheStorage storage = KvCacheStorage::BFloat16;
    KvPlane key, value;

    // Stores its rows in quantized planes; a sealed cache has none.
    [[nodiscard]] bool quantized() const noexcept { return key.coding != KvCoding::F16; }

    [[nodiscard]] bool sealed() const noexcept { return kv_storage_sealed(storage); }
    // MXFP8: attention_inputs encodes the full visits' planes itself; the other quantized formats
    // stage F16 rows for kv_store.
    [[nodiscard]] bool mxfp8() const noexcept { return storage == KvCacheStorage::Mxfp8; }
    [[nodiscard]] bool staged() const noexcept { return quantized() && !mxfp8(); }
};

[[nodiscard]] KvFormat kv_format(KvCacheStorage storage);

} // namespace ninfer::models::inkling2
