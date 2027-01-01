#include "core/gpu_socket.h"

#include "core/peer_preflight.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <fstream>
#include <set>
#include <utility>

#ifdef __linux__
#    include <cuda_runtime_api.h>
#    include <sched.h>
#endif

namespace ninfer {
namespace {

std::optional<long> read_number(const std::string& path) {
    long value = 0;
    if (std::ifstream in(path); in >> value) { return value; }
    return std::nullopt;
}

// A sysfs CPU list ("0-31,64-95").
std::vector<int> read_cpu_list(const std::string& path) {
    std::vector<int> cpus;
    std::ifstream in(path);
    for (std::string part; std::getline(in, part, ',');) {
        int first          = 0;
        const char* end    = part.data() + part.size();
        const auto [at, e] = std::from_chars(part.data(), end, first);
        if (e != std::errc{}) { continue; }
        int last = first;
        if (at != end && *at == '-') { std::from_chars(at + 1, end, last); }
        for (int cpu = first; cpu <= last; ++cpu) { cpus.push_back(cpu); }
    }
    return cpus;
}

#ifdef __linux__
// The CPUs the calling thread may run on; empty where the kernel does not tell.
std::vector<int> thread_cpus() {
    std::vector<int> cpus;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) { cpus.push_back(cpu); }
        }
    }
    return cpus;
}

// Whether the calling thread now runs on these CPUs; a refusal leaves it where it was.
bool move_thread(std::span<const int> cpus) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int cpu : cpus) {
        if (cpu < CPU_SETSIZE) { CPU_SET(cpu, &set); }
    }
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

std::optional<GpuSocket> device_socket(std::span<const int> devices, std::span<const int> allowed) {
    std::vector<std::string> bus_ids;
    for (const int device : devices) {
        char bus_id[32] = {};
        // The device's own initialization reports what is wrong with it.
        if (cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, device) != cudaSuccess) {
            return std::nullopt;
        }
        bus_ids.emplace_back(bus_id);
    }
    return gpu_socket("/sys", bus_ids, allowed);
}
#endif

} // namespace

std::optional<GpuSocket> gpu_socket(std::string_view sysfs_root,
                                    std::span<const std::string> pci_bus_ids,
                                    std::span<const int> allowed) {
    const std::string system = std::string(sysfs_root) + "/devices/system/";
    const auto package       = [&](int cpu) {
        return read_number(system + "cpu/cpu" + std::to_string(cpu) +
                                 "/topology/physical_package_id");
    };
    GpuSocket socket;
    std::set<long> packages;
    for (const std::string& bus_id : pci_bus_ids) {
        const std::optional<std::string> address = sysfs_pci_address(bus_id);
        if (!address) { return std::nullopt; }
        const std::optional<long> node =
            read_number(std::string(sysfs_root) + "/bus/pci/devices/" + *address + "/numa_node");
        if (!node || *node < 0) { return std::nullopt; }
        std::set<long> own;
        for (const int cpu :
             read_cpu_list(system + "node/node" + std::to_string(*node) + "/cpulist")) {
            const std::optional<long> id = package(cpu);
            if (!id) { return std::nullopt; }
            own.insert(*id);
        }
        if (own.empty() || (!packages.empty() && own != packages)) { return std::nullopt; }
        packages = std::move(own);
        if (socket.node < 0) { socket.node = static_cast<int>(*node); }
    }
    if (packages.empty()) { return std::nullopt; }
    for (const int cpu : read_cpu_list(system + "cpu/online")) {
        if (const std::optional<long> id = package(cpu); id && packages.contains(*id)) {
            socket.cpus.push_back(cpu);
        }
    }
    const auto may_run = [&](int cpu) { return std::ranges::find(allowed, cpu) != allowed.end(); };
    if (socket.cpus.size() >= allowed.size() || !std::ranges::all_of(socket.cpus, may_run)) {
        return std::nullopt;
    }
    return socket;
}

std::optional<GpuSocket> join_gpu_socket(std::span<const int> devices) {
#ifdef __linux__
    // A later Engine of the process may drive a GPU of another socket: its choice is among the CPUs
    // the first one started from, not those it moved to.
    static const std::vector<int> started = thread_cpus();
    std::optional<GpuSocket> socket       = device_socket(devices, started);
    if (!socket || !move_thread(socket->cpus)) { return std::nullopt; }
    return socket;
#else
    (void)devices;
    return std::nullopt;
#endif
}

GpuSocketScope::GpuSocketScope(int device) {
#ifdef __linux__
    std::vector<int> cpus = thread_cpus();
    const auto socket     = device_socket({&device, 1}, cpus);
    if (socket && move_thread(socket->cpus)) { previous_ = std::move(cpus); }
#else
    (void)device;
#endif
}

GpuSocketScope::~GpuSocketScope() {
#ifdef __linux__
    if (!previous_.empty()) { (void)move_thread(previous_); }
#endif
}

std::vector<std::vector<int>> cpus_by_node(std::string_view sysfs_root,
                                           std::span<const int> allowed) {
    const std::string nodes = std::string(sysfs_root) + "/devices/system/node/";
    std::vector<std::vector<int>> out;
    for (const int node : read_cpu_list(nodes + "online")) {
        std::vector<int> cpus = read_cpu_list(nodes + "node" + std::to_string(node) + "/cpulist");
        std::erase_if(cpus, [&](int cpu) {
            return std::ranges::find(allowed, cpu) == allowed.end();
        });
        if (!cpus.empty()) { out.push_back(std::move(cpus)); }
    }
    return out;
}

NodeTurns::NodeTurns() {
#ifdef __linux__
    previous_ = thread_cpus();
    nodes_    = cpus_by_node("/sys", previous_);
    if (nodes_.size() < 2) { nodes_.clear(); }
#endif
}

NodeTurns::~NodeTurns() {
#ifdef __linux__
    if (!nodes_.empty()) { (void)move_thread(previous_); }
#endif
}

void NodeTurns::next() {
#ifdef __linux__
    // Small blocks go around the nodes too.
    static std::atomic<std::size_t> turn{0};
    if (!nodes_.empty()) { (void)move_thread(nodes_[turn++ % nodes_.size()]); }
#endif
}

} // namespace ninfer
