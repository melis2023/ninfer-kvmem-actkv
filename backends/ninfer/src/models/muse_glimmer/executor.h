#pragma once

// The forward pass of Muse Glimmer over a loaded Model. Each sequence owns an F16 cache per block:
// keys and values in a ring of the last window (and a round's drafts) for the sliding-window
// blocks, and of every position for the full-attention blocks (or their quantized planes or sealed
// pages, kv_format.h). Prompt chunks run llama.cpp's tensor-core flash attention; decode steps run
// one token of each of several sequences at once, replayed from a CUDA graph per batch size. The
// NVFP4 projections run ops::linear, the MLPs with NVFP4 activations (their calibrated input
// scales) where it selects them.
//
// Verification reserves one row for the anchor plus the largest of the chain, lookup and tree
// limits. A copy extends only a chain. A tree compacts the accepted path before commit() keeps
// the first rows. With the drafter (ExecutorOptions::dflash2)
// every pass stores its taps of the rows it computes, the rows a sequence keeps go into the
// drafter's context ring (a lane per sequence and one per checkpoint), and draft() proposes.
//
// With the model's vision tower and image_cells or frame_cells, a prompt's images and video frames
// (set_media()) are encoded as its prompt chunks reach them: one image or pair of frames at a time
// (vision.h), its rows in place of the embeddings of its placeholder tokens.
//
// Over several devices (a Model loaded with LoadOptions::tensor_split) each rank computes its KV
// heads' attention and its run of the MLP rows on a thread of its own, and the ranks sum the o- and
// down-projections' partials in FP32 (core/tensor_parallel.h); the head, the drafter and the vision
// tower run on rank 0, whose stream is head_stream().

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/muse_glimmer/model.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/vision_embedding_key.h"
#include "models/score_rows.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/model_enums.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::dspine { struct ProposalTree; }

namespace ninfer::models::muse_glimmer {

// The device lacks the memory the options need; the message names the amounts.
struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct Lora;

struct ExecutorOptions {
    std::shared_ptr<const Lora> lora;
    // Sequence images start with their whole blocks of positions (core/image_blocks.h).
    bool image_blocks           = false;
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 2048; // prompt tokens per forward()
    std::uint32_t sequences     = 1;
    bool cuda_graphs            = true;
    // Drafts the DFlash2 drafter proposes per sequence a round (0: none), at most its block less
    // one.
    std::uint32_t draft_tokens = 0;
    std::uint32_t draft_tree = 0;
    // Drafts of a context lookup a verification may carry per sequence (0: no lookup).
    std::uint32_t lookup_tokens = 0;
    // One checkpoint of every sequence's rings (snapshot/restore), allocated with the caches.
    bool checkpoints = true;
    // Drafts with the model's DFlash2 drafter (Model::dflash2()).
    bool dflash2 = false;
    // Keep the one-row NVFP4 projection arithmetic for Muse DFlash2 target verification.
    bool draft_gemv_order = false;
    // The MLPs may take NVFP4 activations (their recipe's AllowA4); false keeps BF16
    // (--nvfp4-w4a16).
    bool nvfp4_a4 = true;
    // The blocks' and the vision tower's NVFP4 projections take int8 activations on the int8
    // tensor cores (W4A8, --nvfp4-w4a8-int) at every width, in place of their A16 or A4 routes.
    bool nvfp4_int8 = false;
    // The blocks' and the head's packed INT4 projections take INT8 activations (--int4-w4a8).
    bool int4_int8 = false;
    // Prompt passes (prompt chunks and causal scoring) run the blocks' NVFP4 projections on the
    // int8 tensor cores as nvfp4_int8 does; decode, drafted verification, the head and the vision
    // tower keep their routes (--fast-prefill, on the cards where that is faster).
    bool fast_prefill = false;
    // The full-attention blocks' KV storage (kv_format.h).
    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    // Device bytes of the shared KV page pool (models/kv_page_pool.h) that holds every sequence's
    // full-attention rows (0: each sequence owns rows for its whole context; --kv-page-budget).
    std::uint64_t kv_page_budget_bytes = 0;
    // KVMem Host tier granules attached to the shared device KV page pool.
    std::uint64_t kv_host_bytes = 0;
    std::uint32_t kvmem_device_tokens = 0;
    // Upstream Muse KVMem Mean-K retrieval (single-GPU F16, with or without DFlash2).
    std::uint32_t kvmem_selected_tokens = 0;
    std::uint32_t kv_reserve_tokens = 0;
    std::uint32_t query_limit = 0;
    double graph_alpha = 0.0;
    std::uint32_t sink_tokens = 0, recent_tokens = 0;
    bool kvmem_lrfu = false;
    double kvmem_lrfu_lambda = 0.5, kvmem_lrfu_top_fraction = 0.9;
    bool kvmem_score_agg_max = false, kvmem_query_meanq_cosine = false;
    // KVMem prompt prefill window in tokens (0: full prefix; default 32768).
    std::uint32_t kvmem_prefill_window = 32768;
    // --kvmem-keep: structural pins (system preamble, tool definitions and tool messages, task
    // query and first user brief) and the sink before the first user turn survive reselection.
    bool kvmem_keep = false;
    std::uint32_t kvmem_tool_recent_messages = 4;
    std::uint32_t kvmem_tool_recent_errors = 2;
    std::uint32_t kvmem_tool_recent_mutations = 2;
    std::uint32_t kvmem_tool_recent_successes = 2;
    bool per_layer = false; // reserved: Layerwise recall is not yet ported
    // Host-VMM backed global KV; prompt/decode attention must use the executor's VRAM staging.
    bool kv_host_vmm = false;
    // Keep as many full-attention KV layers in VRAM as fit, spilling only the rest to Host VMM.
    bool kv_host_auto = false;
    // Prompt rows of the largest image and of a video's largest pair of frames (0: none); with
    // either, the model's vision tower encodes the prompts' media.
    std::uint32_t image_cells = 0;
    std::uint32_t frame_cells = 0;
    // The Engine's cache of encoded media, which the encodes read and fill.
    qwen3_5::VisionEmbeddings embeddings;
    // Tensor parallelism: how the ranks exchange their partial sums (--tensor-transport).
    TensorParallelTransport tensor_transport = TensorParallelTransport::Auto;
};

// One sequence's prompt tokens in a shared prompt pass (Executor::forward_pieces).
struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes        = 0;
    std::uint64_t kv_backed_bytes = 0;
    bool kv_grows                 = false;
    // The shared KV page pool (0 pages: none): its pages, their size, and the positions one
    // sequence holds with the whole pool.
    std::uint32_t kv_pages          = 0;
    std::uint64_t kv_page_bytes     = 0;
    std::uint32_t kv_page_positions = 0;
    std::uint64_t workspace_bytes = 0;
    // The DFlash2 drafter's ring, features and workspace (its weights are the model's).
    std::uint64_t drafter_bytes = 0;
    // The vision tower's workspace, one group's patches and rows (0: no media); overlaid
    // (Model::vision_overlay), its window's two slots on the device and its block matrices in
    // pinned host memory.
    std::uint64_t vision_encode_bytes = 0;
    std::uint64_t vision_window_bytes = 0;
    std::uint64_t vision_pinned_bytes = 0;
    ExpertDeliveryMemory experts; // none: a dense model
};

// A sequence's checkpoint: its sliding-window rings (and a sealed cache's edge store) in the
// executor's checkpoint storage, and its position.
struct SequenceSnapshot {
    std::uint32_t position = 0;
    std::array<std::uint64_t, 2> lora{};
};

// A sequence's state in host memory, laid out as image_bytes() sizes it.
struct SequenceImage {
    std::uint32_t position = 0;
    std::array<std::uint64_t, 2> lora{};
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;
    // The DFlash2 block includes its anchor. A lookup can use up to 128 verification rows.
    static constexpr std::uint32_t kMaxDrafts       = 15;
    static constexpr std::uint32_t kMaxLookupDrafts = 127;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    [[nodiscard]] ExecutorMemory rank_memory(std::size_t rank) const;
    // The sequence holds nothing; with the shared KV page pool its pages go back unless
    // `keep_pages`.
    void reset(std::uint32_t sequence, bool keep_pages = false);
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes, runtime/engine/kv_page_pool.h).
    // Admission runs on the engine thread and grants a request its positions before any work on its
    // sequence; reserve_pages() is false when the pool lacks the pages.
    [[nodiscard]] bool paged_kv() const noexcept;
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t sequence, std::uint32_t tokens) const;
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t sequence) const;
    [[nodiscard]] bool reserve_pages(std::uint32_t sequence, std::uint32_t tokens);
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens);
    // The sequence's prompt media: its items and their patches, encoded as its prompt chunks reach
    // their placeholder tokens (items wholly before the sequence's position are in its state).
    void set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt);
    // Mean-K selection owns an attention-node index that the generic prefix image does not carry.
    // Until query replay/full KVMem prefix snapshots are ported, the Engine must not reuse a
    // partial Muse KVMem prefix image.
    [[nodiscard]] bool kvmem_prefix_reuse_safe() const noexcept;
    // Seconds the sequence's media encodes took since set_media().
    [[nodiscard]] double vision_seconds(std::uint32_t sequence) const;
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    void set_lora(std::uint32_t slot, std::span<const float> scales,
                  std::array<std::uint64_t, 2> key);
    [[nodiscard]] std::array<std::uint64_t, 2> lora_key(std::uint32_t slot) const;
    void warm_up();
    // No experts: nothing to check, nothing to count.
    void check_experts() const {}
    [[nodiscard]] ExpertDeliveryStats expert_stats() const { return {}; }
    [[nodiscard]] ExpertRouteCounts expert_totals() const { return {}; }
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    // Runs up to prompt_step() tokens at the sequence's next positions and leaves the logits of the
    // last `logit_rows` (at most kMaxLogitRows) in logits().
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::uint32_t state_at = 0);
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    // Branches of a prompt in one pass, each continuing the sequence from its position.
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t sequence, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    // Prompt tokens of several sequences in one pass.
    void forward_pieces(std::span<const PromptPiece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // BF16 [vocab, rows], ready on head_stream().
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    void draft_tree(std::int32_t anchor, std::uint32_t depth, dspine::ProposalTree& tree,
                    std::span<std::int32_t> greedy);
    void verify_tree(std::span<const std::int32_t> tokens, const dspine::ProposalTree& tree);
    void compact_tree(std::span<const std::int32_t> path);
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    // The drafter's greedy drafts of the k positions after each sequence's anchor; with
    // `samplers` (one a sequence, runtime/contract/draft_sampling.h) a Gumbel row's DFlash2 drafts
    // are the drafter's own draws under the noise of the target's decode keys there.
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {});
    [[nodiscard]] cudaStream_t head_stream() const noexcept;
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& from);
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const;
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page = 0);
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const;
    std::uint32_t take_image_floor(std::uint32_t sequence);
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

private:
    struct Impl;
    // Tensor parallelism: the ranks' threads and exchange (none: one device), declared first so it
    // outlives the ranks' Impls.
    std::unique_ptr<class RankTeam> team_;
    std::unique_ptr<Impl> impl_;               // rank 0's
    std::vector<std::unique_ptr<Impl>> peers_; // ranks 1, 2, ...

    // `work(impl)` for every rank: at once, each on its own thread (`parallel`), or one after
    // another with the rank's device current; then rank 0's stream waits for the other ranks'.
    template <typename Work>
    void each_rank(Work&& work, bool parallel);
    void copy_team_image(std::uint32_t sequence, std::uint32_t position,
                         std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                         bool checkpoint, std::size_t first_page);
};

} // namespace ninfer::models::muse_glimmer
