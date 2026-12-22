#include "models/qwen3_5/program/storage/draft_context.h"
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {

DFlashPersistentState::DFlashPersistentState(DeviceSpan backing,
                                             const DFlashPersistentLayout& layout,
                                             CyclicKVCache& local_state)
    : local(local_state), pending_features(layout.pending_features.bind(backing)) {
    const Tensor features    = layout.prefill_features.bind(backing);
    const Tensor positions   = layout.prefill_positions.bind(backing);
    const std::int32_t chunk = positions.ne[0] / layout.prefill_buffers;
    for (std::int32_t buffer = 0; buffer < layout.prefill_buffers; ++buffer) {
        prefill_features.push_back(features.slice(1, buffer * chunk, chunk));
        prefill_positions.push_back(positions.slice(0, buffer * chunk, chunk));
    }
    if (layout.full) { full.emplace(backing, *layout.full); }
    if (layout.dspine_head_write) { dspine_head_write = layout.dspine_head_write->bind(backing); }
}

CyclicKVCacheLayerView DFlashPersistentState::local_layer(std::uint32_t layer) const {
    return local.layer_view(layer);
}

PagedKVBatchLayerView DFlashPersistentState::full_batch_layer(std::uint32_t layer) const {
    if (!full) { throw std::logic_error("masked draft has no full KV layer"); }
    return full->batch_layer_view(layer);
}

void DFlashPersistentState::save_rewrite_checkpoint(std::int32_t source_slot,
                                                    std::int32_t destination_slot,
                                                    cudaStream_t stream) {
    local.copy_slot_from(local, source_slot, destination_slot, stream);
}

} // namespace ninfer::models::qwen3_5::detail
