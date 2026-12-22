#include "models/muse_glimmer/memory_tier.h"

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
            if (backend_.region_.host_granule(block.id)) { continue; }
            if (!backend_.region_.spill_granule(block.id, backend_.stream_)) {
                throw kvmem::MemoryError(kvmem::MemoryErrorCode::BudgetExceeded,
                                         "the Host tier has no room for block " +
                                             std::to_string(block.id));
            }
        }
    }

    [[nodiscard]] kvmem::TransferPoll poll() override { return {}; }

    void start_restore() override {
        for (const kvmem::BlockDescriptor& block : plan_.restore) {
            if (!backend_.region_.restore_granule(block.id, backend_.stream_)) {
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

GranuleMemoryBackend::GranuleMemoryBackend(GrowableRegion& region, std::uint32_t block_tokens,
                                           std::uint64_t max_position, std::uint64_t session_id,
                                           cudaStream_t stream)
    : region_(region), block_tokens_(block_tokens), max_position_(max_position),
      session_id_(session_id), stream_(stream) {
    if (block_tokens_ == 0 || !region_) {
        throw std::invalid_argument("a granule memory backend needs a region and block tokens");
    }
    stamp_.valid             = true;
    stamp_.session           = {.id = session_id_, .incarnation = 1};
    stamp_.history_revision  = 1;
    stamp_.view_version      = 1;
    stamp_.frontier          = 0;
    stamp_.execution_history = 0;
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
    out.layout.record_bytes = region_.granule();
    out.layout.alignment    = region_.granule();
    out.layout.planes.push_back({.layer        = 0,
                                 .kind         = kvmem::PayloadPlaneKind::Key,
                                 .offset       = 0,
                                 .bytes        = region_.granule(),
                                 .alignment    = region_.granule(),
                                 .token_stride = 0});
    out.capabilities = {.page_tokens             = block_tokens_,
                        .max_position            = max_position_,
                        .native_payload          = true,
                        .sparse_view             = false,
                        .original_rope_positions = false,
                        .pre_rope_statistics     = false,
                        .state_checkpoint        = false,
                        .asynchronous_transfer   = false};
    out.validate();
    return out;
}

kvmem::MemorySnapshot GranuleMemoryBackend::snapshot() const {
    kvmem::MemorySnapshot out;
    out.stamp                 = stamp_;
    const std::size_t granules = region_.bytes() / region_.granule();
    for (std::size_t index = 0; index < granules; ++index) {
        if (!region_.mapped_granule(index)) { continue; }
        kvmem::BlockDescriptor block;
        block.session         = {.id = session_id_, .incarnation = 1};
        block.id              = index;
        block.original_start  = std::uint64_t(index) * block_tokens_;
        block.valid_tokens    = block_tokens_;
        block.content_version = 1;
        const bool on_host    = region_.host_granule(index);
        out.blocks.push_back({.block = block, .host_version = on_host ? 1ULL : 0ULL});
        if (!on_host) { out.resident.push_back(index); }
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
