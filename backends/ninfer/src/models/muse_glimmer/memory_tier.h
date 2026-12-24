#pragma once

// KVMem's logical view of the shared KV page pool (models/kv_page_pool.h). A block is `block_tokens`
// positions of every full-attention plane, and the record's planes are those areas' rows for them.
// The pool's granules are transparent to the view: a granule that lives in the Host tier keeps its
// address and the kernels read and write it across the bus in place, so every block up to the
// committed frontier is resident in the device view. The snapshot reports which blocks have a
// complete host copy, and the plan moves those blocks between the tiers when the policy evicts or
// restores one.

#include "kvmem/memory_contract.hpp"
#include "models/kv_page_pool.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

// One full-attention plane of the pool: a layer's keys or values (or their code/scale planes), as
// the pool's Rows hold them.
struct GranulePlane {
    std::uint32_t layer            = 0;
    kvmem::PayloadPlaneKind kind   = kvmem::PayloadPlaneKind::Key;
    std::uint32_t rows             = 0; // KV heads of one sequence
    std::uint64_t position_bytes   = 0; // bytes of one position of one row
};

class GranuleMemoryTransfer;

class GranuleMemoryBackend final : public kvmem::MemoryBackend {
public:
    GranuleMemoryBackend(KvPagePool& pool, std::vector<GranulePlane> planes,
                         std::uint32_t block_tokens, std::uint64_t max_position,
                         std::uint64_t session_id, cudaStream_t stream);

    // The committed positions the view holds: the catalog is blocks [0, ceil(frontier /
    // block_tokens)). A change of the frontier is a history revision.
    void set_frontier(std::uint64_t positions);

    [[nodiscard]] std::uint32_t block_tokens() const noexcept { return block_tokens_; }
    [[nodiscard]] std::uint64_t frontier() const noexcept { return stamp_.frontier; }
    // Every block id the catalog holds at the current frontier.
    [[nodiscard]] std::vector<std::uint64_t> blocks() const;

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
    KvPagePool& pool_;
    std::vector<GranulePlane> planes_;
    std::uint32_t block_tokens_ = 0;
    std::uint64_t max_position_ = 0;
    std::uint64_t session_id_   = 0;
    cudaStream_t stream_       = nullptr;
    kvmem::MemoryStamp stamp_{};
    std::optional<kvmem::ExecutionView> view_;
    bool invalid_ = false;
};

} // namespace ninfer::models::muse_glimmer
