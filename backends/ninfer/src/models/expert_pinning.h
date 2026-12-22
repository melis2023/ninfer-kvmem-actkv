#pragma once

// Host experts (Residency::PinnedOrFiles) that the host cannot pin whole. The pinned block then
// takes experts instead of banks, in the order of a routing profile: first those past the ones the
// device cache will hold, the most routed first, since a miss falls on them; then the cached ones.
// The experts it leaves in the artifact's files are the rarest, so few calls read one. The order
// never changes a result, only where an expert's bytes come from.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/expert_delivery.h"
#include "models/load_options.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models {

// An expert's stored bytes: one run or more in the objects of its layer's banks.
using ExpertPieces = std::vector<artifact::PinnedPiece>;

// Sets `plan`'s pinned pieces from `experts` ([layer][expert], the layers of the family's routing
// profile). Does nothing without a profile of these layers: the block then takes whole banks in the
// artifact's order.
void order_pinned_experts(artifact::MaterializationPlan& plan, DeviceContext& device,
                          const artifact::Reader& reader, std::string_view family,
                          std::span<const std::vector<ExpertPieces>> experts,
                          const ExpertPinning& options);

// One run of an expert as ExpertDelivery copies it: from the pinned block where that holds the run,
// else from the artifact's files, or from the locked block where that holds it.
ExpertBlob stored_expert_blob(const artifact::Reader& reader,
                              const artifact::MaterializedArtifact& backing,
                              const artifact::PinnedPiece& run, std::uint64_t zero_tail = 0);

} // namespace ninfer::models
