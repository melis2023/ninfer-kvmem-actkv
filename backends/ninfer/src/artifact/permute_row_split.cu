#include "artifact/permute_row_split.h"

#include "artifact/schema.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace ninfer::artifact {
namespace {

constexpr int kPanel   = kRowSplitPanelRows;
constexpr int kThreads = 256;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw ArtifactError(std::string("failed to ") + operation + ": " +
                            cudaGetErrorString(status));
    }
}

struct ScopedDeviceScratch {
    std::byte* ptr = nullptr;
    ~ScopedDeviceScratch() {
        if (ptr != nullptr) { (void)cudaFree(ptr); }
    }
};

// One block owns one panel and rewrites it in place through shared memory. The permutation never
// crosses a panel, so blocks are independent and the object needs no scratch: the panel is exactly
// as large after as before. Within a panel, row-major (row, group) becomes group-major
// (group, row), which is what makes a row tile's records for one k-group contiguous.
__global__ void permute_panel_kernel(std::byte* __restrict__ data, int groups, int bytes_per_group,
                                     long long panels) {
    extern __shared__ unsigned int staged[];
    const long long panel = blockIdx.x;
    if (panel >= panels) { return; }

    const int row_bytes   = groups * bytes_per_group;
    const int panel_bytes = kPanel * row_bytes;
    auto* base            = reinterpret_cast<unsigned int*>(data + panel * panel_bytes);
    const int words       = panel_bytes / 4;

    for (int i = static_cast<int>(threadIdx.x); i < words; i += kThreads) { staged[i] = base[i]; }
    __syncthreads();

    for (int i = static_cast<int>(threadIdx.x); i < words; i += kThreads) {
        // Destination word i lands at group g, row r, byte j of that record.
        const int byte = i * 4;
        const int g    = byte / (kPanel * bytes_per_group);
        const int rem  = byte - g * (kPanel * bytes_per_group);
        const int r    = rem / bytes_per_group;
        const int j    = rem - r * bytes_per_group;
        base[i]        = staged[(r * row_bytes + g * bytes_per_group + j) / 4];
    }
}

// Out-of-place panel permute into bounded device scratch when one panel exceeds the device's
// per-block shared memory limit (for example wide Q8 rows on Pascal's 48 KiB limit).
__global__ void permute_panel_chunk_kernel(const std::byte* __restrict__ src,
                                           std::byte* __restrict__ dst, int groups,
                                           int bytes_per_group, long long chunk_panels) {
    const long long panel = blockIdx.x;
    if (panel >= chunk_panels) { return; }

    const int row_bytes   = groups * bytes_per_group;
    const int panel_bytes = kPanel * row_bytes;
    const auto* in_base   = reinterpret_cast<const unsigned int*>(src + panel * panel_bytes);
    auto* out_base        = reinterpret_cast<unsigned int*>(dst + panel * panel_bytes);
    const int words       = panel_bytes / 4;

    for (int i = static_cast<int>(threadIdx.x); i < words; i += kThreads) {
        const int byte = i * 4;
        const int g    = byte / (kPanel * bytes_per_group);
        const int rem  = byte - g * (kPanel * bytes_per_group);
        const int r    = rem / bytes_per_group;
        const int j    = rem - r * bytes_per_group;
        out_base[i]    = in_base[(r * row_bytes + g * bytes_per_group + j) / 4];
    }
}

std::size_t current_device_max_shared_memory() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "query current device for panel permute");
    int optin   = 0;
    int standard = 0;
    check_cuda(cudaDeviceGetAttribute(&standard, cudaDevAttrMaxSharedMemoryPerBlock, device),
               "query standard shared memory for panel permute");
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        optin = 0;
    }
    return static_cast<std::size_t>(std::max(standard, optin));
}

void permute_plane(std::byte* data, int groups, int bytes_per_group, long long rows,
                   cudaStream_t stream) {
    if (!bytes_per_group || !groups || rows <= 0) { return; }
    const long long panels   = rows / kPanel;
    const std::size_t shared = static_cast<std::size_t>(kPanel) * groups * bytes_per_group;
    const std::size_t limit  = current_device_max_shared_memory();
    if (shared <= limit) {
        if (shared > 48u * 1024u) {
            check_cuda(cudaFuncSetAttribute(permute_panel_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(shared)),
                       "raise shared memory for the panel permute");
        }
        permute_panel_kernel<<<static_cast<unsigned>(panels), kThreads, shared, stream>>>(
            data, groups, bytes_per_group, panels);
        check_cuda(cudaGetLastError(), "launch the panel permute");
        return;
    }

    constexpr std::size_t kChunkBudget = std::size_t{16} << 20;
    const long long max_chunk          = std::max<long long>(1, kChunkBudget / shared);
    const long long chunk_panels       = std::min(panels, max_chunk);
    const std::size_t scratch_bytes    = static_cast<std::size_t>(chunk_panels) * shared;
    ScopedDeviceScratch scratch;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&scratch.ptr), scratch_bytes),
               "allocate scratch for wide panel permute");
    for (long long offset = 0; offset < panels; offset += chunk_panels) {
        const long long count     = std::min(chunk_panels, panels - offset);
        std::byte* chunk_data     = data + static_cast<std::size_t>(offset) * shared;
        const std::size_t n_bytes = static_cast<std::size_t>(count) * shared;
        permute_panel_chunk_kernel<<<static_cast<unsigned>(count), kThreads, 0, stream>>>(
            chunk_data, scratch.ptr, groups, bytes_per_group, count);
        check_cuda(cudaGetLastError(), "launch wide panel permute");
        check_cuda(
            cudaMemcpyAsync(chunk_data, scratch.ptr, n_bytes, cudaMemcpyDeviceToDevice, stream),
            "copy permuted panel chunk back");
    }
    check_cuda(cudaStreamSynchronize(stream), "synchronize wide panel permute");
}

} // namespace

bool row_split_panel_supported(const WeightGeometry& geometry) noexcept {
    if (!is_row_split(geometry.layout) || geometry.shape.size() != 2 || !geometry.group_size) {
        return false;
    }
    // A partial panel has nowhere to go, and every consumer slices rows on a multiple of 64.
    return geometry.shape[0] % kRowSplitPanelRows == 0;
}

void permute_row_split_to_panel(const WeightGeometry& geometry, std::byte* data,
                                cudaStream_t stream) {
    if (!row_split_panel_supported(geometry)) {
        throw ArtifactError("weight cannot take the panel layout");
    }
    const auto rows  = static_cast<long long>(geometry.shape[0]);
    const int groups = static_cast<int>(geometry.padded_columns / geometry.group_size);
    permute_plane(data, groups, static_cast<int>(geometry.code_bytes_per_row / groups), rows,
                  stream);
    if (geometry.high_bytes) {
        permute_plane(data + geometry.high_offset, groups,
                      static_cast<int>(geometry.high_bytes_per_row / groups), rows, stream);
    }
    // Scales stay row-major. They are 2 bytes per row per group against 16-32 for the codes, and the
    // prefill kernels prefetch them once per ring refill rather than once per group, so the same
    // argument that makes the codes worth permuting does not carry to them. Measure before adding.
}

} // namespace ninfer::artifact
