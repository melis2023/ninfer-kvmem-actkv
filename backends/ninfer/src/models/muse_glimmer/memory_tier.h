#pragma once

// KVMem's Host tier over a GrowableRegion: a block is one granule of the region, its payload
// opaque to the policy. The engine plans a working set (kvmem::MemorySession::prepare), the
// transfer moves granules between the device and pinned host memory, and publish exposes the
// resulting view.

#include "core/growable_region.h"
#include "kvmem/memory_contract.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

class GranuleMemoryTransfer;

class GranuleMemoryBackend final : public kvmem::MemoryBackend {
public:
    GranuleMemoryBackend(GrowableRegion& region, std::uint32_t block_tokens,
                         std::uint64_t max_position, std::uint64_t session_id,
                         cudaStream_t stream);

    [[nodiscard]] kvmem::MemoryDescriptor descriptor() const override;
    [[nodiscard]] kvmem::MemorySnapshot snapshot() const override;
    [[nodiscard]] kvmem::MemoryStamp stamp() const noexcept override;
    [[nodiscard]] std::unique_ptr<kvmem::MemoryTransfer>
    prepare(const kvmem::WorkingSetPlan& plan) override;
    void invalidate() noexcept override;

    // The view of the last published plan, when one was.
    [[nodiscard]] const std::optional<kvmem::ExecutionView>& published_view() const noexcept {
        return view_;
    }

private:
    friend class GranuleMemoryTransfer;
    GrowableRegion& region_;
    std::uint32_t block_tokens_ = 0;
    std::uint64_t max_position_ = 0;
    std::uint64_t session_id_   = 0;
    cudaStream_t stream_       = nullptr;
    kvmem::MemoryStamp stamp_{};
    std::optional<kvmem::ExecutionView> view_;
    bool invalid_ = false;
};

} // namespace ninfer::models::muse_glimmer
