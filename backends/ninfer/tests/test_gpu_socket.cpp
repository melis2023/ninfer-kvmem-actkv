// The socket the Engine's threads move to and its NUMA nodes (core/gpu_socket.h), read from
// fabricated sysfs trees:
// two sockets with SMT siblings, a socket of two nodes, hypervisors that give every CPU a package
// of its own, GPUs on different sockets, and the masks that leave the thread where it is.

#include "core/gpu_socket.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#endif

namespace {

namespace fs = std::filesystem;

int failures = 0;

#if !defined(_WIN32)
void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

void write(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path) << text << '\n';
}

// `packages[cpu]`: the CPU's package; `nodes[n]`: node n's CPU list.
void make_host(const fs::path& root, const std::vector<int>& packages,
               const std::vector<std::string>& nodes) {
    const fs::path system = root / "devices/system";
    write(system / "cpu/online", "0-" + std::to_string(packages.size() - 1));
    for (std::size_t cpu = 0; cpu < packages.size(); ++cpu) {
        write(system / "cpu" / ("cpu" + std::to_string(cpu)) / "topology/physical_package_id",
              std::to_string(packages[cpu]));
    }
    if (!nodes.empty()) { write(system / "node/online", "0-" + std::to_string(nodes.size() - 1)); }
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        write(system / "node" / ("node" + std::to_string(n)) / "cpulist", nodes[n]);
    }
}

void make_gpu(const fs::path& root, const std::string& address, int node) {
    write(root / "bus/pci/devices" / address / "numa_node", std::to_string(node));
}

using Cpus = std::vector<int>;

Cpus first(int count) {
    Cpus cpus(static_cast<std::size_t>(count));
    std::iota(cpus.begin(), cpus.end(), 0);
    return cpus;
}

void cases(const fs::path& root) {
    const auto socket = [](const fs::path& host, const std::vector<std::string>& gpus,
                           const Cpus& allowed) {
        return ninfer::gpu_socket(host.string(), gpus, allowed);
    };

    // Two sockets of two cores, their SMT siblings numbered after both.
    const fs::path two = root / "two";
    make_host(two, {0, 0, 1, 1, 0, 0, 1, 1}, {"0-1,4-5", "2-3,6-7"});
    make_gpu(two, "0000:01:00.0", 0);
    make_gpu(two, "0000:a1:00.0", 1);
    make_gpu(two, "0000:a2:00.0", 1);
    make_gpu(two, "0000:ff:00.0", -1);
    const auto near = socket(two, {"0000:A1:00.0"}, first(8));
    check(near && near->node == 1 && near->cpus == Cpus({2, 3, 6, 7}),
          "a thread free to run anywhere moves to the GPU's socket");
    const auto pair = socket(two, {"0000:a1:00.0", "00000000:A2:00.0"}, first(8));
    check(pair && pair->cpus == Cpus({2, 3, 6, 7}), "two GPUs of one socket name it");
    check(!socket(two, {"0000:01:00.0", "0000:a1:00.0"}, first(8)), "GPUs of two sockets: no move");
    check(!socket(two, {"0000:ff:00.0"}, first(8)), "a GPU the kernel gives no node: no move");
    check(!socket(two, {"0000:77:00.0"}, first(8)), "a GPU absent from sysfs: no move");
    check(!socket(two, {"0000:a1:00.0"}, {2, 3, 6, 7}), "a thread already there: no move");
    check(!socket(two, {"0000:a1:00.0"}, {0, 1, 4, 5}), "a mask on the other socket stays");
    check(!socket(two, {"0000:a1:00.0"}, {0, 1, 2, 3}),
          "a mask without some of the socket's CPUs stays");

    // One socket, and one socket of two nodes: nowhere to move.
    const fs::path one = root / "one";
    make_host(one, {0, 0, 0, 0}, {"0-1", "2-3"});
    make_gpu(one, "0000:01:00.0", 1);
    check(!socket(one, {"0000:01:00.0"}, first(4)), "one socket of two nodes: no move");

    // Two sockets of two nodes each: the whole socket.
    const fs::path four = root / "four";
    make_host(four, {0, 0, 0, 0, 1, 1, 1, 1}, {"0-1", "2-3", "4-5", "6-7"});
    make_gpu(four, "0000:01:00.0", 2);
    const auto whole = socket(four, {"0000:01:00.0"}, first(8));
    check(whole && whole->node == 2 && whole->cpus == Cpus({4, 5, 6, 7}),
          "a socket of two nodes counts whole");
    using Nodes = std::vector<Cpus>;
    check(ninfer::cpus_by_node(four.string(), whole->cpus) == Nodes({{4, 5}, {6, 7}}),
          "a thread's CPUs by node, without the nodes it may not use");
    check(ninfer::cpus_by_node(two.string(), Cpus({1, 5, 6})) == Nodes({{1, 5}, {6}}),
          "a node counts with the CPUs the thread may use");
    check(ninfer::cpus_by_node((root / "none").string(), first(4)).empty(),
          "a kernel without nodes names none");

    // A virtual machine whose every CPU is a package of its own.
    const fs::path vm = root / "vm";
    make_host(vm, {0, 1, 2, 3}, {"0-1", "2-3"});
    make_gpu(vm, "0000:01:00.0", 1);
    const auto node = socket(vm, {"0000:01:00.0"}, first(4));
    check(node && node->cpus == Cpus({2, 3}), "packages of one CPU: the GPU's node");
}

#    if defined(__linux__)
// Where the host has several sockets the scope narrows the thread's CPUs; it always gives them
// back.
void scope_returns_the_cpus() {
    cpu_set_t before, inside, after;
    sched_getaffinity(0, sizeof before, &before);
    {
        const ninfer::GpuSocketScope scope(0);
        sched_getaffinity(0, sizeof inside, &inside);
    }
    sched_getaffinity(0, sizeof after, &after);
    cpu_set_t both;
    CPU_AND(&both, &before, &inside);
    check(CPU_COUNT(&inside) > 0 && CPU_EQUAL(&both, &inside),
          "a scope stays within the thread's CPUs");
    check(CPU_EQUAL(&before, &after), "a scope gives the thread's CPUs back");
}

void turns_return_the_cpus() {
    cpu_set_t before, inside, after;
    sched_getaffinity(0, sizeof before, &before);
    {
        ninfer::NodeTurns nodes;
        for (int turn = 0; turn < 3; ++turn) {
            nodes.next();
            sched_getaffinity(0, sizeof inside, &inside);
            cpu_set_t both;
            CPU_AND(&both, &before, &inside);
            check(CPU_COUNT(&inside) > 0 && CPU_EQUAL(&both, &inside),
                  "a turn stays within the thread's CPUs");
        }
    }
    sched_getaffinity(0, sizeof after, &after);
    check(CPU_EQUAL(&before, &after), "the turns give the thread's CPUs back");
}
#    endif
#endif

} // namespace

int run_gpu_socket_test() {
    // NTFS forbids the ':' of PCI address directories, and Windows places the threads itself.
#if !defined(_WIN32)
    const fs::path root =
        fs::temp_directory_path() / ("ninfer-gpu-socket-" + std::to_string(std::random_device{}()));
    try {
        fs::remove_all(root);
        cases(root);
#    if defined(__linux__)
        scope_returns_the_cpus();
        turns_return_the_cpus();
#    endif
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
#endif
    if (failures != 0) { return 1; }
    std::cout << "GPU socket tests passed\n";
    return 0;
}
