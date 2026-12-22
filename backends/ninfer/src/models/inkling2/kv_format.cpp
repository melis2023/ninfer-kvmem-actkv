#include "models/inkling2/kv_format.h"

#include <stdexcept>

namespace ninfer::models::inkling2 {

KvFormat kv_format(KvCacheStorage storage) {
    constexpr KvPlane f16{};
    switch (storage) {
    // The unquantized cache is F16, which --kv-dtype fp16 names and bf16 (the default) selects.
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Float16: return {storage, f16, f16};
    // The eight full-attention visits only: int8 G64 keys and values.
    case KvCacheStorage::Int8Group64: return {storage, {KvCoding::Int8G64}, {KvCoding::Int8G64}};
    // rk8v4: int8 G64 keys, packed int4 G32 values.
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return {storage, {KvCoding::Int8G64}, {KvCoding::Int4G32}};
    // rk4v4: 4-bit Lloyd-Max keys over the same value plane.
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return {storage, {KvCoding::Lloyd4}, {KvCoding::Int4G32}};
    // mxfp8: the release's MXFP8 keys and values.
    case KvCacheStorage::Mxfp8: return {storage, {KvCoding::Mxfp8}, {KvCoding::Mxfp8}};
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2:
        return {storage, f16, f16};
    // fp8: E4M3 keys and values over one FP16 scale a row.
    case KvCacheStorage::Fp8E4M3Row256:
        return {storage, {KvCoding::Fp8Row}, {KvCoding::Fp8Row}};
    // nvfp4: E2M1 keys and values over an E4M3 scale per 16.
    case KvCacheStorage::Nvfp4Group16:
        return {storage, {KvCoding::Nvfp4G16}, {KvCoding::Nvfp4G16}};
    // k8v4: those E4M3 keys over NVFP4 values.
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {storage, {KvCoding::Fp8Row}, {KvCoding::Nvfp4G16}};
    // rk4v4-e8 and rk2v4-e8: E8-lattice INT4 or E8 root-code keys over int4 G32 values, the keys
    // unrotated as every Inkling 2 plane (kv_format.h).
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return {storage, {KvCoding::Int4E8}, {KvCoding::Int4G32}};
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return {storage, {KvCoding::RootE8}, {KvCoding::Int4G32}};
    case KvCacheStorage::Bf16Packed:
        throw std::invalid_argument("Inkling 2: --kv-dtype bf16p packs BF16 values, and its cache "
                                    "holds F16 values, which the packing would not keep; use the "
                                    "F16 cache (bf16 or fp16) or a quantized format");
    }
    throw std::invalid_argument("Inkling 2: unknown KV-cache storage");
}

} // namespace ninfer::models::inkling2
