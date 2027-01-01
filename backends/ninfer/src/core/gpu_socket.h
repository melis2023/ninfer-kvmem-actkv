#pragma once

// The CPUs beside the GPU on a host of several sockets. A GPU reads pinned host memory (streamed
// KV, host experts, snapshots, staging) and its thread launches passes over its own socket's PCIe
// root; from the other socket both cross the link between them. The kernel gives a page to the NUMA
// node of the thread that first touches it and starts a process on either socket, so the same
// server ran at one of two speeds from one start to the next: on two EPYC sockets with an RTX 4090,
// Qwen4-35B-A3B at a context of 262,144 tokens (streamed KV) read a 24,457-token prompt at 8,138
// tok/s on the GPU's socket and at 6,011 on the other.
//
// The Engine therefore moves the thread that constructs it, before CUDA starts, to the CPUs of the
// GPU's socket; every thread it starts then inherits them, and the memory those threads touch first
// comes from that socket's nodes, as far as they have it free.

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {

struct GpuSocket {
    int node = -1;         // the GPUs' NUMA node
    std::vector<int> cpus; // every CPU of that node's sockets
};

// The socket of the devices at `pci_bus_ids` (cudaDeviceGetPCIBusId spelling), read under
// `sysfs_root` (normally "/sys"), for a thread that may run on `allowed` CPUs. A socket of several
// nodes (sub-NUMA clustering) counts whole. Nothing where no move is due: the kernel names no node,
// the devices sit on different sockets, `allowed` lies within theirs, or `allowed` leaves out some
// of its CPUs, which the user's own mask (taskset, numactl, a cpuset) then chose.
[[nodiscard]] std::optional<GpuSocket> gpu_socket(std::string_view sysfs_root,
                                                  std::span<const std::string> pci_bus_ids,
                                                  std::span<const int> allowed);

// Moves the calling thread to the socket of these CUDA devices where gpu_socket names one for the
// CPUs the process started with, and returns it. Linux only; elsewhere the OS places the threads.
std::optional<GpuSocket> join_gpu_socket(std::span<const int> devices);

// Keeps the calling thread on the CPUs of a device's socket for a scope, where gpu_socket names one
// for the CPUs the thread may run on, so that the host memory allocated in it comes from that
// socket's nodes. For buffers whose place matters where the devices of one Engine sit on different
// sockets and join_gpu_socket leaves the threads alone.
class GpuSocketScope {
public:
    explicit GpuSocketScope(int device);
    ~GpuSocketScope();

    GpuSocketScope(const GpuSocketScope&)            = delete;
    GpuSocketScope& operator=(const GpuSocketScope&) = delete;

private:
    std::vector<int> previous_; // the CPUs to return to; empty where the thread did not move
};

// The CPUs of `allowed` by NUMA node, for each node that has any of them.
[[nodiscard]] std::vector<std::vector<int>> cpus_by_node(std::string_view sysfs_root,
                                                         std::span<const int> allowed);

// Runs the calling thread on the NUMA nodes of its CPUs in turn for a scope. The driver takes the
// host memory it allocates (cuMemCreate) from the node of the thread that asks, and one node of a
// divided socket has a share of its memory channels: eight threads filled 512 MiB of one node of an
// EPYC 7742 with four a socket in 33 ms, and 512 MiB spread over the four in 21 ms.
class NodeTurns {
public:
    NodeTurns();
    ~NodeTurns();
    // Moves the thread to the next node; nothing where its CPUs are of one node.
    void next();

    NodeTurns(const NodeTurns&)            = delete;
    NodeTurns& operator=(const NodeTurns&) = delete;

private:
    std::vector<int> previous_;
    std::vector<std::vector<int>> nodes_; // empty where they are of one node
};

} // namespace ninfer
