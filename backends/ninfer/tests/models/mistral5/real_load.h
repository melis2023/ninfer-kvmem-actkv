#pragma once

// Loads a Mistral 5 Nano artifact for the tests on real artifacts: the routed experts where
// `place` says, no MTP, draft head or vision tower.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/model.h"

#include <memory>
#include <optional>

namespace ninfer::test {

inline std::unique_ptr<models::mistral5::Model> load_mistral5(const artifact::Reader& reader,
                                                             const char* path,
                                                             ExpertResidency place,
                                                             DeviceContext& device) {
    return models::mistral5::load(reader, path, place, std::nullopt, std::nullopt, false, false,
                                  false, false, false, device, nullptr);
}

} // namespace ninfer::test
