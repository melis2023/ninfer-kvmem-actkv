#pragma once

#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/program/vision_control.h"
#include "runtime/contract/vision_embedding_cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <span>

namespace ninfer::models::qwen3_5 {

// The common Qwen Vision tower consumes patches and these three position
// arrays, with attention segmented by segment_length. Prompt scatter and
// patch offsets are placement, not encoder input. Hash each tensor separately
// so concatenation and tensor boundaries cannot be confused.
[[nodiscard]] inline runtime::VisionEmbeddingKey
vision_embedding_key(const runtime::VisionDigest& encoder, std::span<const std::uint16_t> patches,
                     const VisionItemControl& control, std::uint64_t width) noexcept {
    try {
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        if (patches.empty() || !control.patch_count || !control.merged_count ||
            control.patch_count > std::numeric_limits<std::size_t>::max() / 4 ||
            control.segment_length <= 0 || control.segment_count <= 0 ||
            control.position_ids.size() != 2 * control.patch_count ||
            control.position_table_indices.size() != 4 * control.patch_count ||
            control.position_table_weights.size() != 4 * control.patch_count ||
            control.scatter_indices.size() != control.merged_count ||
            (control.modality != PromptModality::Image &&
             control.modality != PromptModality::Video)) {
            return {};
        }
        const auto digest = [](auto values) {
            const auto bytes = std::as_bytes(std::span(values));
            return frontend::sha256(std::span<const std::uint8_t>(
                reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
        };
        // Include geometry and counts even when the tensor bytes happen to match.
        const std::array<std::uint64_t, 9> geometry{
            static_cast<std::uint64_t>(control.grid.temporal),
            static_cast<std::uint64_t>(control.grid.height),
            static_cast<std::uint64_t>(control.grid.width),
            control.patch_count,
            control.merged_count,
            static_cast<std::uint64_t>(control.segment_length),
            static_cast<std::uint64_t>(control.segment_count),
            patches.size(),
            width};
        const std::array<runtime::VisionDigest, 5> fields{
            digest(std::span(geometry)), digest(patches), digest(std::span(control.position_ids)),
            digest(std::span(control.position_table_indices)),
            digest(std::span(control.position_table_weights))};
        return {.encoder  = encoder,
                .input    = digest(std::span(fields)),
                .modality = control.modality == PromptModality::Image
                                ? runtime::VisionEmbeddingModality::Image
                                : runtime::VisionEmbeddingModality::Video,
                .rows     = control.merged_count,
                .width    = width};
    } catch (...) { return {}; }
}

} // namespace ninfer::models::qwen3_5
