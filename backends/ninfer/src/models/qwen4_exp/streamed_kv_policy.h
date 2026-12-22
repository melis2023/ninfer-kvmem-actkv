#pragma once

#include "core/sealed_kv.h"
#include "models/qwen4_exp/executor.h"
#include "models/qwen4_exp/verification.h"
#include "ninfer/ops/kv_stream.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {

// TP does not automatically trade device KV for host storage. A numeric
// --kv-resident request uses the same block rounding/minimum as one device.
[[nodiscard]] inline std::uint32_t resident_positions(const std::optional<std::uint32_t>& requested,
                                                      bool tensor_parallel, ExpertResidency experts,
                                                      KvCacheStorage storage) {
    if (kv_storage_sealed(storage)) {
        if (requested.value_or(0U) != 0) {
            throw std::invalid_argument(
                "--kv-resident streams 4-position blocks of the KV cache, which the pages of a "
                "sealed --kv-dtype (sk4v4, sk4v2, sk2v2) do not divide into; leave it unset");
        }
        return 0;
    }
    return requested.value_or(tensor_parallel || experts == ExpertResidency::Device
                                  ? 0U : kDefaultKvResidentPositions);
}

// The most queries one call that reads the pool resolves at once: the widest decode,
// verification or MTP call (`verify_width`, at least one), or kVectorTokens where passes of more
// columns keep a decode step's bits (`wide_exact`), since such a pass resolves kVectorTokens
// queries a call (qsa_part_wide) at any verification width, a plain run of a control span's
// tokens included.
[[nodiscard]] inline std::uint32_t streamed_width(std::uint32_t verify_width, bool wide_exact) {
    return wide_exact ? static_cast<std::uint32_t>(kVectorTokens)
                      : std::max<std::uint32_t>(verify_width, 1);
}

[[nodiscard]] inline std::uint32_t streamed_slots(std::uint32_t resident,
                                                 std::uint32_t context,
                                                 std::uint32_t width) {
    if (resident == 0 || resident >= context) { return 0; }
    const std::uint64_t slots = std::max<std::uint64_t>(
        (std::uint64_t(resident) + ops::kKvStreamPageTokens - 1) /
            ops::kKvStreamPageTokens,
        ops::kv_stream_minimum_slots(static_cast<std::int32_t>(width)));
    return slots * ops::kKvStreamPageTokens < context
               ? static_cast<std::uint32_t>(slots) : 0U;
}

// The initial TP contract is deliberately narrower than single-device
// streaming. This is a storage-placement option, not a new attention mode.
inline void validate_tensor_streaming(const TextConfig& config,
                                      const ExecutorOptions& options,
                                      std::size_t ranks, ExpertResidency experts) {
    const bool a3b = config.hidden_size == 2048 && config.num_attention_heads == 16;
    if (ranks != 2 || config.dense() || config.latent_moe || config.loop ||
        !a3b || config.num_key_value_heads != 2 || config.head_dim != 256 ||
        config.indexer_compress_ratio != ops::kKvStreamPageTokens ||
        config.indexer_budget != (ops::kKvStreamQueryBlocks - 1) * ops::kKvStreamPageTokens ||
        experts != ExpertResidency::Device) {
        throw std::invalid_argument(
            "--kv-resident with --tensor-parallel: streaming requires two ranks, "
            "Qwen4-35B-A3B MoE geometry and device-resident experts "
            "(no latent experts or loop adapter)");
    }
    if (options.sequences != 1 || options.kv_cache != KvCacheStorage::Int8Group64 ||
        options.dflash2 || options.dspine || options.lookup_tokens != 0 ||
        options.sampled_drafts ||
        options.draft_tokens >= std::uint32_t(ops::kKvStreamMaxTokens)) {
        throw std::invalid_argument(
            "--kv-resident with --tensor-parallel: streaming requires concurrency 1, "
            "--kv-dtype int8 and ordinary decode or MTP (1..15 drafts, "
            "no lookup, sampled drafts or masked drafter)");
    }
}

} // namespace ninfer::models::qwen4_exp
