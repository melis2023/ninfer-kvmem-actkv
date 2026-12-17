#include "models/gemma4/kv_format.h"

#include <stdexcept>

namespace ninfer::models::gemma4 {

KvFormat kv_format(KvCacheStorage storage) {
    constexpr KvPlane f16{KvCoding::F16, false};
    const auto rot   = [](KvCoding c) { return KvPlane{c, true}; };
    const auto plain = [](KvCoding c) { return KvPlane{c, false}; };
    switch (storage) {
    // The unquantized cache is F16, which --kv-dtype fp16 names and bf16 (the default) selects.
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Float16: return {storage, f16, f16, f16};
    case KvCacheStorage::Int8Group64:
        return {storage, rot(KvCoding::Int8G64), plain(KvCoding::Int8G64), plain(KvCoding::Int8G64)};
    case KvCacheStorage::Fp8E4M3Row256:
        return {storage, rot(KvCoding::Fp8Row), plain(KvCoding::Fp8Row), plain(KvCoding::Fp8Row)};
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return {storage, rot(KvCoding::Int8G64), plain(KvCoding::Int4G32), plain(KvCoding::Int8G64)};
    case KvCacheStorage::Nvfp4Group16:
        return {storage, rot(KvCoding::Nvfp4G16), rot(KvCoding::Nvfp4G16), plain(KvCoding::Nvfp4G16)};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {storage, rot(KvCoding::Fp8Row), rot(KvCoding::Nvfp4G16), plain(KvCoding::Fp8Row)};
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return {storage, rot(KvCoding::Lloyd4), plain(KvCoding::Int4G32), plain(KvCoding::Int4G32)};
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return {storage, rot(KvCoding::Int4E8), plain(KvCoding::Int4G32), plain(KvCoding::Int4G32)};
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return {storage, rot(KvCoding::RootE8), plain(KvCoding::Int4G32), plain(KvCoding::Int4G32)};
    case KvCacheStorage::Bf16Packed:
        // bf16p packs BF16 rows; Gemma's unquantized cache holds FP16.
        throw std::invalid_argument(
            "gemma4: --kv-dtype bf16p packs BF16 rows, and Gemma's unquantized KV cache is FP16");
    case KvCacheStorage::Mxfp8:
        throw std::invalid_argument("gemma4: --kv-dtype mxfp8 is Inkling 2's KV storage");
    case KvCacheStorage::SealedK4V4:
    case KvCacheStorage::SealedK4V2:
    case KvCacheStorage::SealedK2V2:
        throw std::invalid_argument(
            "gemma4: the sealed --kv-dtype formats are not built for Gemma");
    }
    throw std::invalid_argument("gemma4: unknown KV-cache storage");
}

} // namespace ninfer::models::gemma4
