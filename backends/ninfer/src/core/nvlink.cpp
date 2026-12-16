#include "core/nvlink.h"

#include "core/nvml_library.h"

#include <cstdio>
#include <cstring>

namespace ninfer {
namespace {

// NVML's stable C ABI, loaded at run time like gpu_telemetry.cpp's. nvmlDeviceGetNvLinkState and
// both remote queries exist on every driver this line runs (the telemetry sampler already requires
// 450; the _v2 query is older than that), and the legacy symbol is kept as a fallback: it fills
// the bus id string but leaves the domain indeterminate.
using NvmlReturn = int;
using NvmlDevice = void*;

// nvmlPciInfo_t's documented layout, unchanged since driver 285: the legacy bus id string first,
// then the structured fields the _v2 queries fill. Only these fields are read.
struct NvmlPciInfo {
    char bus_id_legacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pci_device_id;
    unsigned int pci_subsystem_id;
    char bus_id[32];
};

constexpr unsigned int kMaxLinks = 18; // NVML_NVLINK_MAX_LINKS; a link past a card's count fails
constexpr NvmlReturn kSuccess    = 0;

using InitFn      = NvmlReturn (*)();
using ByPciFn     = NvmlReturn (*)(const char*, NvmlDevice*);
using StateFn     = NvmlReturn (*)(NvmlDevice, unsigned int, unsigned int*);
using RemotePciFn = NvmlReturn (*)(NvmlDevice, unsigned int, NvmlPciInfo*);

// One NVML session for the process, like the telemetry sampler: opened once and kept loaded, and
// any failure leaves it unusable so callers keep their no-NVLink behavior.
class Nvml {
public:
    Nvml() {
        library_ = open_nvml_library();
        if (library_ == nullptr) { return; }
        const auto init = reinterpret_cast<InitFn>(nvml_symbol(library_, "nvmlInit_v2"));
        if (init == nullptr || init() != kSuccess) {
            close_nvml_library(library_);
            library_ = nullptr;
            return;
        }
        by_pci_ =
            reinterpret_cast<ByPciFn>(nvml_symbol(library_, "nvmlDeviceGetHandleByPciBusId_v2"));
        state_ = reinterpret_cast<StateFn>(nvml_symbol(library_, "nvmlDeviceGetNvLinkState"));
        remote_v2_ = reinterpret_cast<RemotePciFn>(
            nvml_symbol(library_, "nvmlDeviceGetNvLinkRemotePciInfo_v2"));
        remote_ = reinterpret_cast<RemotePciFn>(
            nvml_symbol(library_, "nvmlDeviceGetNvLinkRemotePciInfo"));
        usable_ = by_pci_ != nullptr && state_ != nullptr &&
                  (remote_v2_ != nullptr || remote_ != nullptr);
        if (!usable_) {
            close_nvml_library(library_);
            library_ = nullptr;
        }
    }

    bool usable() const noexcept { return usable_; }
    ByPciFn by_pci() const noexcept { return by_pci_; }
    StateFn state() const noexcept { return state_; }
    RemotePciFn remote_v2() const noexcept { return remote_v2_; }
    RemotePciFn remote() const noexcept { return remote_; }

private:
    void* library_   = nullptr;
    ByPciFn by_pci_  = nullptr;
    StateFn state_   = nullptr;
    RemotePciFn remote_v2_ = nullptr;
    RemotePciFn remote_    = nullptr;
    bool usable_           = false;
};

// The one address spelling both sides share: a CUDA bus id or an NVML bus id string is parsed
// into "domain:bus:device.function", lower case with a four-digit domain.
bool canonical_address(std::string_view bus_id, char out[32]) {
    char text[40] = {};
    if (bus_id.size() >= sizeof text) { return false; }
    std::memcpy(text, bus_id.data(), bus_id.size());
    unsigned domain = 0;
    unsigned bus    = 0;
    unsigned slot   = 0;
    unsigned fn     = 0;
    if (std::sscanf(text, "%x:%x:%x.%x", &domain, &bus, &slot, &fn) != 4) { return false; }
    std::snprintf(out, 32, "%04x:%02x:%02x.%x", domain & 0xFFFFU, bus, slot, fn);
    return true;
}

// The canonical address of one remote query's result: the structured fields when the driver
// filled them, the legacy bus id string otherwise.
bool remote_address(const RemotePciFn& query, NvmlDevice handle, unsigned int link,
                    char out[32]) {
    NvmlPciInfo info{};
    if (query(handle, link, &info) != kSuccess) { return false; }
    // A GPU on its own bus; its function is always 0.
    if (info.domain != 0U || info.bus != 0U || info.device != 0U) {
        std::snprintf(out, 32, "%04x:%02x:%02x.0", info.domain & 0xFFFFU, info.bus, info.device);
        return true;
    }
    return canonical_address(info.bus_id_legacy, out);
}

// True when any active NVLink of `handle` ends at the card spelled `peer` (canonical form).
bool link_to_peer(const Nvml& nvml, NvmlDevice handle, std::string_view peer) noexcept {
    unsigned int active = 0;
    for (unsigned int link = 0; link < kMaxLinks; ++link) {
        if (nvml.state()(handle, link, &active) != kSuccess || active == 0U) { continue; }
        char remote[32] = {};
        const bool found = nvml.remote_v2() != nullptr
                               ? remote_address(nvml.remote_v2(), handle, link, remote)
                               : remote_address(nvml.remote(), handle, link, remote);
        if (found && std::string_view(remote) == peer) { return true; }
    }
    return false;
}

} // namespace

bool nvlink_pair_connected(std::string_view from_bus_id, std::string_view to_bus_id) noexcept {
    static const Nvml nvml;
    if (!nvml.usable()) { return false; }
    char from_canonical[32] = {};
    char to_canonical[32]   = {};
    if (!canonical_address(from_bus_id, from_canonical) ||
        !canonical_address(to_bus_id, to_canonical)) {
        return false;
    }
    NvmlDevice from = nullptr;
    NvmlDevice to   = nullptr;
    if (nvml.by_pci()(from_canonical, &from) != kSuccess ||
        nvml.by_pci()(to_canonical, &to) != kSuccess) {
        return false;
    }
    // One direction is enough for a direct bridge, but both are cheap and a one-sided report
    // would only ever cost the override, never invent one.
    return link_to_peer(nvml, from, to_canonical) || link_to_peer(nvml, to, from_canonical);
}

} // namespace ninfer
