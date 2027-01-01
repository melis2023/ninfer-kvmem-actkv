#pragma once
#include "models/direction.h"

// The forward pass of Inkling 2 over a loaded Model: 48 visits of its 24 stored layers (the
// prelude, the looped core three times, the coda), each visit with its own keys and values (with
// ExecutorOptions::loop_kv, the core's earlier passes share the last pass's) and its own
// short-convolution history (LoopCD-Logits adds a visit of each coda layer from the reference
// pass after them). The caches are F16, or — with kv_cache rk8v4 / rk4v4 — the
// eight full-attention visits' planes are quantized (kv_format.h) while every windowed visit
// keeps its F16 ring. A sliding-window visit keeps a ring of the last window
// (and a round's drafts) per sequence, a full-attention visit every position. Every visit's
// convolution sites keep a ring of their last kHistory raw inputs (FP32) per sequence. Prompt
// chunks run up to prefill_chunk tokens of one sequence; decode steps run one token of each of
// several sequences at once, replayed from a CUDA graph per batch size.
//
// With draft_tokens or lookup_tokens, verify() runs a sequence's next token (its anchor) and up to
// the wider of them proposed tokens after it as decode rows, and commit() keeps the first ones. With a DSpine
// drafter (ExecutorOptions::dspine) every pass stores the drafter's taps of the rows it computes,
// the rows a sequence keeps go into the drafter's context ring, and draft() proposes. With the
// model's DSpark drafter (ExecutorOptions::dspark) every pass writes the drafter's context keys and
// values and its recurrent head's context for each row it computes from the visits the drafter taps
// (a verification's rejected rows lie past the next anchor, where the next block overwrites them);
// draft() runs the drafter's block (the anchor and masks, every row seeing the anchor's window and
// the whole block), then its recurrent head row by row, a draft at a time. The model's DFlash2
// drafter (ExecutorOptions::dflash2) runs in a DSpine drafter's runtime (models/dspine/runtime.h):
// every pass stores its taps, the inputs of the visits it reads and the final norm's rows, and the
// rows a sequence keeps go into its context ring; draft() runs its block of masks and candidate
// selector.
//
// With the model's vision tower (vision_max_patches), encode_image() turns an image's patches into
// its span's rows, and a prompt chunk's image rows take the place of their tokens' embeddings.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_disk.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/inkling2/kv_format.h"
#include "models/inkling2/model.h"
#include "models/score_rows.h"
#include "ninfer/model_enums.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::inkling2 {

// The device lacks the memory the options need; the message names the amounts.
struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    std::shared_ptr<const DirectionPlan> directions;
    // Sequence images start with their whole blocks of positions (core/image_blocks.h), so later
    // images of a state can share them (--host-cache-sharing).
    bool image_blocks = false;
    // GGUF NVFP4 routed experts take NVFP4 activations in their matrix products on a device that
    // runs the 120a code (gguf::moe_matrix_fp4); false keeps q8_1 (--nvfp4-w4a16,
    // --nvfp4-w4a8-int).
    bool nvfp4_a4               = true;
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 2048; // prompt tokens per forward()
    std::uint32_t sequences     = 1;
    // A nonzero limit pools the full visits' quantized KV in groups of 64 positions.
    std::uint64_t paged_kv_budget_bytes = 0;
    // Beside an elastic expert cache, where the sequences' full-attention visits' caches cannot all
    // reach max_context, they share the room the device has (Executor::shared_bytes) when it holds
    // one whole context; otherwise such a run does not start.
    bool share_context = false;
    bool cuda_graphs            = true;
    // The KV cache's storage (kv_format.h): F16 (bf16, the default, or fp16), or the quantized
    // full-attention visits of rk8v4 / rk4v4 — the windowed visits' rings stay F16 whatever this
    // says.
    KvCacheStorage kv_cache     = KvCacheStorage::BFloat16;
    // Which keys and values the core's passes keep (--loop-kv). LastFull: an earlier pass's
    // full-attention visit of a core layer owns no store; it writes its rows of a call into the
    // last pass's store at their positions and attends over that store (the positions before the
    // call hold the last pass's rows), and the last pass overwrites them. LastAll: the core's
    // sliding-window visits share the last pass's ring and its checkpoint the same way. The
    // convolution histories stay every visit's own.
    LoopKvCache loop_kv = LoopKvCache::PerPass;
    // LoopCD (--loop-cd-mode, --loop-cd-omega, --loop-cd-ref) against pass loop_cd_reference (0:
    // the first), for every row; loop_cd_omega 0 is off, the model's. Hidden: at the end of the
    // last pass's core, the current state and the pass's core blocks extrapolated by loop_cd_omega
    // from the reference pass's (kernels::loop_contrast). Logits and Adaptive: after the head, the
    // coda runs again from the reference pass's core output, as visits of their own (their own
    // keys, values and histories, which every call of a sequence advances), and its head's logits
    // z_ref pull the model's logits z to z + w (z - z_ref) (ops::loop_cd_logits): w is
    // loop_cd_omega, or with Adaptive loop_cd_omega times one less the top-2 probability margin
    // of z over the sampled vocabulary.
    LoopCdMode loop_cd_mode         = LoopCdMode::Hidden;
    float loop_cd_omega             = 0.0F;
    std::uint32_t loop_cd_reference = 0;
    // Drafts a drafter proposes per sequence a round (0: no drafter); a verification's rows, the
    // anchors and drafts of all its sequences, are at most 8.
    std::uint32_t draft_tokens = 0;
    // Drafts of a context lookup a verification may carry per sequence (--lookup-draft-tokens, 0:
    // no lookup). A verification takes the wider of the two.
    std::uint32_t lookup_tokens = 0;
    // One checkpoint of every sequence's rings (snapshot/restore), allocated with the caches.
    bool checkpoints = true;
    // Drafts with the model's DSpine drafter (Model::dspine(), draft_tokens of them at most).
    bool dspine = false;
    // Drafts with the model's DSpark drafter (Model::dspark(); its block of drafts a round).
    bool dspark = false;
    // Drafts with the model's DFlash2 drafter (Model::dflash2(); draft_tokens of them at most, its
    // block less one).
    bool dflash2 = false;
    // --gumbel-sampling: draft() may take samplers, whose rows' DSpark drafter then draws its
    // drafts (runtime/contract/draft_sampling.h).
    bool sampled_drafts = false;
    // Prompt calls may carry images (a model loaded with its vision tower): the most patches an
    // image has, which sizes the tower's scratch. 0: text only.
    std::uint32_t vision_max_patches = 0;
    std::optional<std::uint64_t> expert_cache_bytes;
    // Host or disk experts: the cache's first contents, the most routed of these counts
    // ([expert layer][expert]) once warm-up is done; none leaves the cache empty then.
    std::optional<ExpertRouteCounts> expert_profile;
    // The share 0..1 of a decode or verification call's missing experts the GPU copies; the CPU
    // computes the rest (cpu_experts.h). Unset: each call splits its misses by measured CPU and
    // bus times. CPU threads: 0 for one per physical core.
    std::optional<float> expert_dma_share;
    std::uint32_t expert_cpu_threads = 0;
    // Host or disk experts: the route bias toward the experts the device holds of decode and
    // verification calls, with `prompts` also of prompt chunks (HybridExpertOptions::route_bias).
    float expert_route_bias         = 0.0F;
    bool expert_route_bias_prompts  = false;
    // Disk experts: a drive mirror and the direct path (core/expert_disk.h).
    ExpertDiskReads expert_disk{};
    // --expert-map (ExpertDeliveryOptions::map).
    std::filesystem::path expert_map;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes        = 0;
    // Beside an elastic expert cache, the full-attention caches grow with their sequences: the
    // bytes backed now, of kv_bytes at most.
    std::uint64_t kv_backed_bytes = 0;
    bool kv_grows                 = false;
    // Shared pool capacity in 64-token groups. Zero for separate sequence buffers.
    std::uint32_t kv_pages = 0;
    std::uint64_t kv_peak_bytes = 0;
    // The short convolutions' histories (and their checkpoints), inside kv_bytes.
    std::uint64_t history_bytes   = 0;
    std::uint64_t workspace_bytes = 0;
    // The vision tower: the scratch of one encode within workspace_bytes, and the device bytes the
    // tower's image buffers own beside the model's weights.
    std::uint64_t vision_encode_bytes = 0;
    std::uint64_t vision_owned_bytes  = 0;
    // A drafter's rings, table, features and workspace (its weights are the model's).
    std::uint64_t drafter_bytes = 0;
    ExpertDeliveryMemory experts;
};

// A sequence's checkpoint: its rings (sliding-window caches and convolution histories), kept in the
// executor's checkpoint storage of that sequence, and its position, which restore() resumes from.
struct SequenceSnapshot {
    std::uint32_t position = 0;
};

// A sequence's state in host memory, laid out as image_bytes() sizes it: its rings, its
// full-attention rows below `position` and a drafter's ring slots of the positions before it.
struct SequenceImage {
    std::uint32_t position = 0;
    std::array<std::uint64_t, 2> lora{};
};

// An image's rows in a prompt call: the call's rows from `row` on, as many as `embeddings` holds
// (BF16 [rows][hidden] in host memory, a slice of the span encode_image() wrote).
struct ImageRows {
    std::uint32_t row = 0;
    std::span<const std::uint16_t> embeddings;
};

// One sequence's prompt tokens in a shared prompt pass (Executor::forward_pieces).
struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    // The logits of the piece's last token: one column of logits() each, in piece order.
    bool logits = false;
};

class Executor {
public:
    // Logit rows forward() may leave at once.
    static constexpr std::uint32_t kMaxLogitRows = 256;
    // Raw inputs each convolution site keeps per sequence.
    static constexpr int kHistory = 32;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    void set_lora(unsigned slot, std::span<const float> scales, std::array<std::uint64_t, 2> key);

    [[nodiscard]] std::array<std::uint64_t, 2> lora_key(unsigned slot) const {
        return lora_keys_.at(slot);
    }
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    // Admission runs on the engine thread. Grant all the positions the request can
    // write, including verification, before any work on the lane. A busy pool returns false.
    [[nodiscard]] bool reserve_pages(std::uint32_t sequence, std::uint32_t tokens);
    // Retain the live prefix and its checkpoint when a shorter request replaces a long one.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens);
    // The device bytes the sequences' full-attention visits' caches share
    // (ExecutorOptions::share_context): a request holds context_bytes() of its prompt and output in
    // them while it runs (runtime/engine/shared_context.h). 0 where every sequence has room for
    // max_context.
    [[nodiscard]] std::uint64_t shared_bytes() const noexcept;
    // The positions the shared bytes hold, as one sequence's rows; 0 where not shared.
    [[nodiscard]] std::uint32_t shared_positions() const noexcept;
    // The device bytes a sequence's full-attention visits' caches take backed to `positions`.
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const;
    // The positions sequence `sequence`'s full-attention visits' caches are backed to.
    [[nodiscard]] std::uint32_t backed_positions(std::uint32_t sequence) const;
    [[nodiscard]] bool paged_kv() const noexcept;
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t sequence) const;
    // The pool's pages, and those a sequence's first `tokens` positions take
    // (runtime/engine/kv_page_pool.h).
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t sequence, std::uint32_t tokens) const;
    // Logit rows of a column: the unpadded vocabulary.
    [[nodiscard]] std::uint32_t vocab() const noexcept;
    void reset(std::uint32_t sequence, bool keep_pages = false);
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    // Loads the kernels every route reaches, and captures the decode graphs.
    void warm_up();
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    [[nodiscard]] std::string expert_cpu_description() const;
    // Prompt tokens one forward() may take: prefill_chunk, or with host or disk experts a span of
    // several chunks (as many as memory allows beside the expert cache), which forward() runs
    // visit by visit so that each visit's missing experts cross the bus once for all of them.
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    // Runs up to prompt_step() tokens at the sequence's next positions and leaves the logits of the
    // last `logit_rows` (at most kMaxLogitRows) in logits(). `images` (in row order) put encoded
    // image rows in place of their tokens' embeddings. A call of more than prefill_chunk tokens (a
    // span) carries no images, its logit rows lie in its last chunk, and each of its chunks
    // computes the bits it would alone.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const ImageRows> images = {},
                 std::uint32_t state_at = 0);
    // Runs `tokens`, of any count the sequence has room for, at its next positions and hands `take`
    // the logits of the rows from `first_row` on, in order. Where prompt_step() is a span, the
    // tokens run a span at a time, so that experts kept off the GPU cross the bus once for its
    // rows; else, and with LoopCD-Logits, in chunks of up to kMaxLogitRows.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    // Branches of a prompt in one pass, each continuing the sequence from its position: branch b
    // runs `lengths[b]` of `tokens` (in branch order) at the positions after the sequence's,
    // seeing the sequence's keys and its own. Leaves the logits of each branch's last token in
    // logits(), one column per branch. The sequence keeps its position and state.
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    // A prompt's last chunk and the first branches of a read in one pass (Flint's contract).
    void forward_prompt_branches(std::uint32_t sequence, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    // Text prompt tokens of several sequences (distinct, at most prefill_chunk tokens in all) in
    // one pass, each piece at its sequence's next positions as forward() runs it: the products,
    // depth mixes, controllers, routers and experts take every piece's rows in one call, the
    // convolutions, keys, values and attention each piece's own sequence. A row's arithmetic
    // follows the call's width, as in a decode step of several sequences. Leaves one logit column
    // per piece that wants it, in piece order.
    void forward_pieces(std::span<const PromptPiece> pieces);
    // One token of each of `sequences` (distinct) at its next position; logits one column each.
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // BF16 [vocab, rows], ready on head_stream().
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    // The most drafts a verification takes per sequence: draft_tokens or lookup_tokens, the wider.
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    // The drafter's greedy drafts of the `k` positions after each sequence's anchor and each
    // draft's probability under it, sequence-major; returns once they are on the host. DSpark runs
    // one block per sequence. A block needs a committed token before it. With sampled_drafts and
    // `configs`, a DSpark row whose config samples draws its draft i among its candidates with
    // that config at the key lengths[j] + i + 1 instead. With `configs`, a DFlash2 row whose config
    // draws by Gumbel takes the drafter's own draws under the noise of the target's decode keys at
    // the positions they fill; a DSpine drafter's drafts stay greedy.
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> configs = {},
               std::span<const std::int32_t> lengths       = {});
    // A block drafter (DSpark, DFlash2): the drafts its block proposes a round, its block less one
    // (0 without one).
    [[nodiscard]] std::uint32_t block_drafts() const noexcept;
    [[nodiscard]] cudaStream_t head_stream() const noexcept;
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& from);
    // Takes the sequence back `tokens` positions: false, changing nothing, when its rings no
    // longer hold what the earlier position needs (not before its last prompt, checkpoint or
    // image, and within the slots its rings keep past the window, the convolutions' taps and a
    // round's drafts).
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    // How many positions past `position` (one the sequence has read, not before its last prompt,
    // checkpoint or image) it may read and still rewind() to it.
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const;
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    // The pages before `first_page` hold their bytes already.
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page = 0);
    // The bytes at an image's start that every later image of the same state repeats (none
    // without ExecutorOptions::image_blocks), and ImageFloors::take.
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const;
    std::uint32_t take_image_floor(std::uint32_t sequence);
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

    // Whether prompt calls may carry images.
    [[nodiscard]] bool vision() const noexcept;
    // The span rows of an image of grid_w x grid_h patches (BF16 [grid_h * grid_w][patch
    // features], row-major) into `out` (BF16 [rows][hidden], host memory); returns the rows.
    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::array<std::array<std::uint64_t, 2>, kMaximumConcurrency> lora_keys_{};
};

} // namespace ninfer::models::inkling2
