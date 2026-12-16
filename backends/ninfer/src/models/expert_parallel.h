#pragma once

#include "artifact/reader.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

// The stored bytes of the parameters whose names `picked` takes, each object counted once.
[[nodiscard]] std::uint64_t stored_bytes(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& picked);

// Expert parallelism's split when --tensor-split gives none: each rank's share of the routed
// experts in proportion to its speed, except that a rank takes no more experts than fit in its free
// memory beside what it holds anyway (rank 0 every other parameter the load binds) and a margin for
// state, workspace and the exchange. `loaded` picks the logical parameters a load binds to the
// device and `expert` those of the routed experts, by the artifact's parameter names.
[[nodiscard]] std::vector<double>
default_expert_split(const artifact::Reader& reader,
                     const std::function<bool(std::string_view)>& loaded,
                     const std::function<bool(std::string_view)>& expert,
                     std::span<const std::uint64_t> free_bytes, std::span<const double> speed);

// The routed experts each rank holds in each MoE layer: owners[layer][rank], ascending expert ids.
using ExpertOwners = std::vector<std::vector<std::vector<std::uint32_t>>>;

// Rank r holds ends[r + 1] - ends[r] of the `experts` experts of each of `layers` layers (ends as
// split_shares gives them). Without `counts`: experts [ends[r], ends[r + 1]). With a routing
// profile's counts (counts[layer][expert], one row per layer): each layer's experts ranked by count,
// the higher id after on a tie, dealt in rank order, so rank 0 holds the layer's most routed.
[[nodiscard]] ExpertOwners place_experts(std::uint32_t experts, std::size_t layers,
                                         std::span<const std::uint64_t> ends,
                                         std::span<const std::vector<std::uint64_t>> counts);

// The ranks' experts for the startup line: "0-25, 26-127" for runs of consecutive experts, else
// each rank's count a layer and the share of the profile's routes it holds ("26 (51.3% of the
// profile's routes), 102 (48.7%)").
[[nodiscard]] std::string describe_expert_owners(
    const ExpertOwners& owners, std::span<const std::vector<std::uint64_t>> counts);

} // namespace ninfer::models
