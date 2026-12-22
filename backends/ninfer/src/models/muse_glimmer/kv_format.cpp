#include "models/muse_glimmer/kv_format.h"

#include <stdexcept>

namespace ninfer::models::muse_glimmer {

KvFormat kv_format(KvCacheStorage storage) {
    switch (storage) {
    // The unquantized cache is F16, which --kv-dtype fp16 names and bf16 (the default) selects.
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Float16: return {storage, KvCoding::F16, KvCoding::F16};
    case KvCacheStorage::Int8Group64: return {storage, KvCoding::Int8G64, KvCoding::Int8G64};
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return {storage, KvCoding::Int8G64, KvCoding::Int4G32};
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return {storage, KvCoding::Lloyd4, KvCoding::Int4G32, true};
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2:
        return {storage, KvCoding::F16, KvCoding::F16};
    case KvCacheStorage::Fp8E4M3Row256: return {storage, KvCoding::Fp8Row, KvCoding::Fp8Row};
    case KvCacheStorage::Nvfp4Group16: return {storage, KvCoding::Nvfp4G16, KvCoding::Nvfp4G16};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {storage, KvCoding::Fp8Row, KvCoding::Nvfp4G16};
    case KvCacheStorage::Mxfp8: return {storage, KvCoding::Mxfp8, KvCoding::Mxfp8};
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return {storage, KvCoding::Int4E8, KvCoding::Int4G32, true};
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return {storage, KvCoding::RootE8, KvCoding::Int4G32, true};
    case KvCacheStorage::Bf16Packed:
        throw std::invalid_argument("Muse Glimmer: --kv-dtype bf16p packs BF16 values, and its "
                                    "cache holds F16 values, which the packing would not keep; use "
                                    "the F16 cache (bf16, the default, or fp16) or a quantized "
                                    "format");
    }
    throw std::invalid_argument("Muse Glimmer: unknown KV-cache storage");
}

} // namespace ninfer::models::muse_glimmer
