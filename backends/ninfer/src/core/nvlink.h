#pragma once

#include <string_view>

namespace ninfer {

// True when the two cards at these PCI bus IDs (`cudaDeviceGetPCIBusId` spelling, e.g.
// 0000:01:00.0) are joined directly by an active NVLink. NVML reports each card's NVLink remote
// endpoint; the pair is connected when one card's active link ends at the other. False when NVML
// is absent, either card has no NVLink, or the links end at a switch or a third device rather than
// at each other.
[[nodiscard]] bool nvlink_pair_connected(std::string_view from_bus_id,
                                         std::string_view to_bus_id) noexcept;

} // namespace ninfer
