#pragma once

// What the environment chooses for the tests on real artifacts of the families with an executor of
// their own.

#include "models/kv_storage_name.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/engine_options.h"

#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace ninfer::test {

// NINFER_TEST_KV: a --kv-dtype name; F16 without it.
inline KvCacheStorage kv_from_env() {
    const char* name = std::getenv("NINFER_TEST_KV");
    if (name == nullptr) { return KvCacheStorage::BFloat16; }
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64,
          KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::RotatedLloyd4KeyInt4Value,
          KvCacheStorage::Mxfp8, KvCacheStorage::SealedK4V4, KvCacheStorage::SealedK4V2,
          KvCacheStorage::SealedK2V2}) {
        if (std::string_view(name) == models::kv_storage_name(storage)) { return storage; }
    }
    throw std::invalid_argument("NINFER_TEST_KV: unknown KV storage");
}

// `variable`: device, host or disk places the routed experts; the device by default.
inline ExpertResidency experts_from_env(const char* variable) {
    const char* place = std::getenv(variable);
    if (place == nullptr || std::string_view(place) == "device") { return ExpertResidency::Device; }
    if (std::string_view(place) == "host") { return ExpertResidency::Host; }
    if (std::string_view(place) == "disk") { return ExpertResidency::Disk; }
    throw std::invalid_argument("the experts' place is device, host or disk");
}

} // namespace ninfer::test
