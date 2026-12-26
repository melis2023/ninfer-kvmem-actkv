#pragma once

// Loads a Mistral 5 Nano artifact for the tests on real artifacts: the routed experts where
// `place` says, no vision tower, and the MTP block with its draft head only on request.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/model.h"

#include <memory>
#include <optional>

namespace ninfer::test {

inline std::unique_ptr<models::mistral5::Model>
load_mistral5(const artifact::Reader& reader, const char* path, ExpertResidency place,
              DeviceContext& device, bool mtp = false) {
    const auto& proposal = reader.directory().component("text").proposal;
    return models::mistral5::load(reader, path, place, {}, {}, mtp,
                                  mtp && proposal && !proposal->indexed, false, false, false,
                                  device, nullptr);
}

} // namespace ninfer::test
