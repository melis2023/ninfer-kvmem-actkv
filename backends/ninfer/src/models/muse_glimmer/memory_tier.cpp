#include "models/muse_glimmer/memory_tier.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::muse_glimmer {

class GranuleMemoryTransfer final : public kvmem::MemoryTransfer {
public:
    GranuleMemoryTransfer(GranuleMemoryBackend& backend, kvmem::WorkingSetPlan plan)
        : backend_(backend), plan_(std::move(plan)) {}

    void start_spill() override {
        for (const kvmem::BlockDescriptor& block : plan_.spill) {
            if (!backend_.pool_.spill_block(block.original_start, block.valid_tokens,
                                            backend_.stream_)) {
                throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                                         "the Host tier has no room for block " +
                                             std::to_string(block.id));
            }
        }
    }

    // The pool's spills and restores complete inside start_spill()/start_restore(): the granules
    // are synchronous on the stream.
    [[nodiscard]] kvmem::TransferPoll poll() override {
        return {.status = kvmem::TransferStatus::Complete};
    }

    void start_restore() override {
        for (const kvmem::BlockDescriptor& block : plan_.restore) {
            if (!backend_.pool_.restore_block(block.original_start, block.valid_tokens,
                                              backend_.stream_)) {
                throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                                         "the device cannot take block " +
                                             std::to_string(block.id) + " back");
            }
        }
    }

    void publish(const kvmem::ExecutionView& view) override {
        backend_.stamp_ = view.stamp;
        backend_.view_  = view;
    }

    [[nodiscard]] kvmem::AbortResult abort() noexcept override {
        return kvmem::AbortResult::PreviousViewPreserved;
    }

private:
    GranuleMemoryBackend& backend_;
    kvmem::WorkingSetPlan plan_;
};

GranuleMemoryBackend::GranuleMemoryBackend(KvPagePool& pool, std::vector<GranulePlane> planes,
                                           std::uint32_t block_tokens, std::uint64_t max_position,
                                           std::uint64_t session_id, cudaStream_t stream)
    : pool_(pool), planes_(std::move(planes)), block_tokens_(block_tokens),
      max_position_(max_position), session_id_(session_id), stream_(stream) {
    if (block_tokens_ == 0 || !max_position_ || planes_.empty() || session_id_ == 0) {
        throw std::invalid_argument("a granule memory backend needs a pool layout and block tokens");
    }
    stamp_.valid             = true;
    stamp_.session           = {.id = session_id_, .incarnation = 1};
    stamp_.history_revision  = 1;
    stamp_.view_version      = 1;
    stamp_.frontier          = 0;
    stamp_.execution_history = 1;
}

void GranuleMemoryBackend::set_frontier(std::uint64_t positions) {
    if (positions > max_position_) {
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::InvalidPlan,
                                 "the frontier passes the backend's maximum position");
    }
    if (positions == stamp_.frontier) { return; }
    stamp_.frontier = positions;
    ++stamp_.history_revision;
}

std::vector<std::uint64_t> GranuleMemoryBackend::blocks() const {
    const std::uint64_t count = (stamp_.frontier + block_tokens_ - 1) / block_tokens_;
    std::vector<std::uint64_t> out(static_cast<std::size_t>(count));
    for (std::uint64_t id = 0; id < count; ++id) { out[static_cast<std::size_t>(id)] = id; }
    return out;
}

kvmem::MemoryDescriptor GranuleMemoryBackend::descriptor() const {
    kvmem::MemoryDescriptor out;
    out.identity = {.backend      = "ninfer-granule",
                    .revision     = "1",
                    .model        = "muse-glimmer",
                    .state_schema = "growable-region"};
    out.layout.format       = "granule-opaque";
    out.layout.version      = 1;
    out.layout.block_tokens = block_tokens_;
    out.layout.record_bytes = 0;
    out.layout.alignment    = 1;
    const std::uint64_t owners = pool_.owners();
    for (const GranulePlane& p : planes_) {
        kvmem::PayloadPlane plane;
        plane.layer        = p.layer;
        plane.kind         = p.kind;
        plane.offset       = out.layout.record_bytes;
        plane.token_stride = std::uint64_t(p.rows) * owners * p.position_bytes;
        plane.bytes        = plane.token_stride * block_tokens_;
        plane.alignment    = 1;
        out.layout.record_bytes += plane.bytes;
        out.layout.planes.push_back(plane);
    }
    out.capabilities = {.page_tokens             = block_tokens_,
                        .max_position            = max_position_,
                        .native_payload          = true,
                        .sparse_view             = true,
                        .original_rope_positions = true,
                        .pre_rope_statistics     = false,
                        .state_checkpoint        = false,
                        .asynchronous_transfer   = false};
    out.validate();
    return out;
}

kvmem::MemorySnapshot GranuleMemoryBackend::snapshot() const {
    kvmem::MemorySnapshot out;
    out.stamp = stamp_;
    const std::uint64_t count = (stamp_.frontier + block_tokens_ - 1) / block_tokens_;
    for (std::uint64_t id = 0; id < count; ++id) {
        const std::uint32_t start = static_cast<std::uint32_t>(id * block_tokens_);
        const std::uint32_t valid = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(block_tokens_, stamp_.frontier - start));
        kvmem::BlockDescriptor block;
        block.session         = stamp_.session;
        block.id              = id;
        block.original_start  = start;
        block.valid_tokens    = valid;
        block.content_version = 1;
        bool hosted = true;
        for (std::uint32_t owner = 0; owner < pool_.owners() && hosted; ++owner) {
            hosted = pool_.block_hosted(owner, start, valid);
        }
        out.blocks.push_back({.block = block, .host_version = hosted ? 1ULL : 0ULL});
        // The Host tier keeps the address: every block stays in the device view.
        out.resident.push_back(id);
    }
    return out;
}

kvmem::MemoryStamp GranuleMemoryBackend::stamp() const noexcept { return stamp_; }

std::unique_ptr<kvmem::MemoryTransfer>
GranuleMemoryBackend::prepare(const kvmem::WorkingSetPlan& plan) {
    if (invalid_) {
        throw kvmem::MemoryError(kvmem::MemoryErrorCode::InvalidSession,
                                 "the memory session was invalidated");
    }
    return std::make_unique<GranuleMemoryTransfer>(*this, plan);
}

void GranuleMemoryBackend::invalidate() noexcept { invalid_ = true; }

} // namespace ninfer::models::muse_glimmer
