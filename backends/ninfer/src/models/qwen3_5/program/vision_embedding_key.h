#pragma once

#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/vision_control.h"
#include "ninfer/engine_options.h"
#include "runtime/contract/vision_embedding_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <limits>
#include <span>

namespace ninfer::models::qwen3_5 {

// An encoder of its own for each loaded model: one set of weights on one numeric path. Nothing
// matches across models or after a reload.
[[nodiscard]] inline runtime::VisionDigest vision_encoder_instance() noexcept {
    static std::atomic<std::uint64_t> next{1};
    const std::uint64_t instance = next.fetch_add(1, std::memory_order_relaxed);
    runtime::VisionDigest out{};
    for (std::size_t i = 0; i < sizeof(instance); ++i) {
        out[i] = static_cast<std::uint8_t>(instance >> (8 * i));
    }
    return out;
}

// Names the embeddings of `rows` soft tokens an encoder makes of `item`'s patches from value
// `first` of its payload on. The item's content digest stands for the source bytes with every
// preprocessing setting, so that and the grid are the patches and the encoder's positions, without
// reading the patches. Where the prompt has the item is no part of the key. Empty (it matches
// nothing) without a content digest.
[[nodiscard]] inline runtime::VisionEmbeddingKey
vision_embedding_key(const runtime::VisionDigest& encoder, const VisionItem& item,
                     const PreparedMediaPayload& payload, std::uint64_t first, std::uint64_t rows,
                     std::uint64_t width) noexcept {
    if (std::all_of(item.content_digest.begin(), item.content_digest.end(),
                    [](std::uint8_t byte) { return byte == 0; })) {
        return {};
    }
    try {
        const std::array<std::uint64_t, 7> numbers{
            static_cast<std::uint64_t>(item.modality),
            static_cast<std::uint64_t>(item.grid.temporal),
            static_cast<std::uint64_t>(item.grid.height),
            static_cast<std::uint64_t>(item.grid.width),
            payload.backing_offset + first,
            rows,
            width};
        std::array<std::uint8_t, 32 + 8 * numbers.size()> bytes{};
        auto out = std::copy(item.content_digest.begin(), item.content_digest.end(), bytes.begin());
        for (const std::uint64_t number : numbers) {
            for (unsigned shift = 0; shift < 64; shift += 8) {
                *out++ = static_cast<std::uint8_t>(number >> shift);
            }
        }
        return {.encoder  = encoder,
                .input    = frontend::sha256(std::span<const std::uint8_t>(bytes)),
                .modality = item.modality == PromptModality::Image
                                ? runtime::VisionEmbeddingModality::Image
                                : runtime::VisionEmbeddingModality::Video,
                .rows     = rows,
                .width    = width};
    } catch (...) { return {}; }
}

// The cache of encoded media an Engine reads and fills, and its encoder's name in it; no cache
// where the options keep none.
struct VisionEmbeddings {
    runtime::VisionEmbeddingCache* cache = nullptr;
    runtime::VisionDigest encoder{};

    VisionEmbeddings() = default;

    VisionEmbeddings(runtime::VisionEmbeddingCache* frontend_cache, const EngineOptions& options)
        : cache(options.enable_vision && options.vision_embedding_cache &&
                        options.media_cache_bytes != 0
                    ? frontend_cache
                    : nullptr),
          encoder(vision_encoder_instance()) {}

    // vision_embedding_key() of this encoder; empty without a cache.
    [[nodiscard]] runtime::VisionEmbeddingKey key(const VisionItem& item,
                                                  const PreparedMediaPayload& payload,
                                                  std::uint64_t first, std::uint64_t rows,
                                                  std::uint64_t width) const noexcept {
        return cache ? vision_embedding_key(encoder, item, payload, first, rows, width)
                     : runtime::VisionEmbeddingKey{};
    }
};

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
