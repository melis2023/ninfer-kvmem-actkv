#pragma once

// The forward pass of Tencent Hy4-Flash (HYV4FlashForCausalLM) over a loaded Model.
// Each sequence owns an F16 KV latent ring (`kv_lora + qk_rope`) per sliding-window block,
// an F16 full KV latent cache + compressed k-pool indexer cache (`[max_ctx/kpool][128]` F16)
// + kpool-slot FP32 tail per sparse block, and an EngramHasher::History. Supports 1..64
// sequences, prompt chunks up to 2048 tokens, CUDA graphs for device-resident decode,
// host/disk expert delivery with CPU share, expert parallelism (--tensor-parallel),
// context-lookup verification/commit, checkpoints, and host context images.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/expert_disk.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/model.h"
#include "models/qwen4_exp/ngram_table.h"
#include "models/score_rows.h"
#include "ninfer/model_enums.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::hy4_flash {

struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    bool nvfp4_a4               = true;
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 2048;
    std::uint32_t sequences     = 1;
    bool cuda_graphs            = true;
    std::uint32_t draft_tokens  = 0;
    bool checkpoints            = true;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<ExpertRouteCounts> expert_profile;
    std::optional<float> expert_dma_share;
    std::uint32_t expert_cpu_threads = 0;
    float expert_route_bias          = 0.0F;
    bool expert_route_bias_prompts   = false;
    ExpertDiskReads expert_disk{};
    std::optional<qwen4_exp::NgramTableLayout> engram_table;
    QType engram_format = QType::GGUF_Q4_0;
    qwen4_exp::NgramReadOptions engram_read;
};

struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes              = 0;
    std::uint64_t workspace_bytes       = 0;
    std::uint64_t engram_resident_bytes = 0;
    ExpertDeliveryMemory experts;
};

struct SequenceSnapshot {
    std::uint32_t position = 0;
    EngramHasher::History history;
};

struct SequenceImage {
    std::uint32_t position = 0;
    EngramHasher::History history;
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    void reset(std::uint32_t sequence);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    void warm_up();
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    [[nodiscard]] std::optional<NgramTableStats> engram_stats() const;
    [[nodiscard]] std::string engram_description() const;
    [[nodiscard]] std::string expert_cpu_description() const;
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;

    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows);
    // Runs `tokens`, of any count the sequence has room for, at its next positions, in chunks of up
    // to kMaxLogitRows, and hands `take` the logits of the rows from `first_row` on, in order.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t sequence, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    void forward_pieces(std::span<const PromptPiece> pieces);
    [[nodiscard]] bool shares_prompt_passes() const noexcept;
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> accepted);

    [[nodiscard]] SequenceSnapshot snapshot(std::uint32_t sequence);
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& snap);
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const;

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes);
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

    [[nodiscard]] cudaStream_t head_stream() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::hy4_flash
