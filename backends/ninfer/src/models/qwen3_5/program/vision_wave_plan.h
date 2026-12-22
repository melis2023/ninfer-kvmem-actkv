#pragma once

#include "models/qwen3_5/program/vision_control.h"

#include "runtime/contract/vision_wave.h"
#include <limits>

namespace ninfer::models::qwen3_5 {

using runtime::kVisionWaveHostBytes;

// Extend one ordinary handoff to a bounded wave of complete items from the
// very same prepared clip. Content identity alone is insufficient: repeated
// attachments can share a digest and even the same backing allocation.
[[nodiscard]] inline std::uint32_t
select_vision_wave_end(const PreparedPromptData& data, const VisionControlPlan& plan,
                       VisionControlRound round, std::size_t workers, std::size_t output_hidden,
                       std::size_t host_budget = kVisionWaveHostBytes) noexcept {
    if (round.begin >= data.vision_items.size() || round.end != round.begin + 1 || workers < 2 ||
        plan.items.size() != data.vision_items.size() ||
        data.media_payloads.size() != data.vision_items.size() || !output_hidden ||
        output_hidden > host_budget / 2) {
        return round.end;
    }
    const auto& first  = data.vision_items[round.begin];
    const auto& source = data.media_payloads[round.begin];
    const auto merged  = plan.items[round.begin].merged_count;
    if (first.modality != PromptModality::Video || !source || !source->backing ||
        !source->patch_elements || !merged || merged > host_budget / 2 / output_hidden) {
        return round.end;
    }
    const auto compatible = [&](std::size_t previous, std::size_t end) noexcept {
        const auto& prev  = data.vision_items[previous];
        const auto& next  = data.vision_items[end];
        const auto& left  = data.media_payloads[previous];
        const auto& right = data.media_payloads[end];
        return !(
            next.modality != first.modality || next.content_digest != first.content_digest ||
            next.grid.height != first.grid.height || next.grid.width != first.grid.width ||
            next.grid.temporal != first.grid.temporal || next.patch_count != first.patch_count ||
            plan.items[end].merged_count != merged || !right || right->backing != source->backing ||
            right->patch_elements != source->patch_elements ||
            left->backing_offset > std::numeric_limits<std::size_t>::max() - left->patch_elements ||
            right->backing_offset != left->backing_offset + left->patch_elements ||
            prev.patch_begin > std::numeric_limits<std::size_t>::max() - prev.patch_count ||
            next.patch_begin != prev.patch_begin + prev.patch_count);
    };
    return static_cast<std::uint32_t>(runtime::plan_vision_wave_end(
        round.begin, round.end, data.vision_items.size(), workers, host_budget,
        [merged, output_hidden](std::size_t) noexcept { return merged * output_hidden * 2; },
        compatible));
}

} // namespace ninfer::models::qwen3_5
