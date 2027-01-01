#pragma once

// The forward pass of Gemma 4 over a loaded Model. Each sequence owns a cache per block, F16 or a
// quantized format (kv_format.h): keys and values in a ring of the last window (and a round's
// drafts) for the sliding-window blocks, the values of every position for the full-attention blocks,
// whose keys (K = V) are derived from them where they are read. Prompt chunks run llama.cpp's tensor-core flash attention; decode steps run
// one token of each of several sequences at once, replayed from a CUDA graph per batch size.
//
// With draft_tokens, the model's assistant drafts: from a sequence's next token (its anchor) and the
// target's final hidden state before it, a chain of steps at the anchor's position, each attending
// over the target's caches, proposes the tokens after it; verify() runs the anchor and the drafts
// of each sequence as decode rows, and commit() keeps the first ones.
//
// With ExecutorOptions::dspine, a masked block drafter (models/dspine/runtime.h), a standalone
// DSpine drafter or the artifact's DFlash or DSpark drafter, drafts in the assistant's place: every pass leaves the residual after each block the drafter taps, a prompt
// chunk's last window of rows, a decode step's rows and the rows commit() keeps continue each
// sequence's lane of its context ring, and draft() proposes for several sequences at once. Branch
// passes keep nothing there. A rewind leaves the lane's later positions in place, which the
// sequence writes again before a proposal reads them; only a ring that wraps (a context longer than
// the drafter's window) then loses earlier positions, which lowers the drafts' acceptance and
// leaves the output exact.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/expert_disk.h"
#include "core/tensor.h"
#include "models/expert_profile.h"
#include "models/gemma4/kv_format.h"
#include "models/gemma4/model.h"
#include "models/score_rows.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "runtime/contract/vision_embedding_cache.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::gemma4 {

// The device lacks the memory the options need (the caches, or the workspace and CUDA graphs
// beside them); the message names the amounts.
struct InsufficientMemory : DeviceMemoryExhausted {
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct ExecutorOptions {
    // Sequence images start with their whole blocks of positions (core/image_blocks.h), so later
    // images of a state can share them (--host-cache-sharing).
    bool image_blocks = false;
    // GGUF NVFP4 routed experts take NVFP4 activations in their matrix products on a device that
    // runs the 120a code (gguf::moe_matrix_fp4); false keeps q8_1 (--nvfp4-w4a16,
    // --nvfp4-w4a8-int).
    bool nvfp4_a4               = true;
    std::uint32_t max_context   = 32768;
    std::uint32_t prefill_chunk = 1024; // prompt tokens per forward()
    std::uint32_t sequences     = 1;
    bool cuda_graphs            = true;
    // Drafts a speculative round may propose per sequence (0: no assistant); a verification's rows,
    // the anchors and drafts of all its sequences, are at most 8.
    std::uint32_t draft_tokens = 0;
    // End the assistant's chain after its first token at or below this probability.
    float draft_min_p = 0.0F;
    // Drafts of a context lookup a round may verify per sequence (--lookup-draft-tokens), beside
    // the drafter's: the verification and the rings take the wider of the two, the drafter keeps
    // draft_tokens. 0: no lookup.
    std::uint32_t lookup_tokens = 0;
    // Prompt chunks may carry media (a model loaded with its vision tower): the most patches one
    // media unit (an image or a video frame) has, which also bounds a batch of units the device
    // tower encodes at once. 0: text only.
    std::uint32_t vision_max_patches = 0;
    // The caches' storage (kv_format.h); BFloat16 and Float16 select the F16 cache.
    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    // Device bytes of the shared KV page pool (models/kv_page_pool.h) that holds every sequence's
    // full-attention rows (0: none; --kv-page-budget).
    std::uint64_t kv_page_budget_bytes = 0;
    // Beside an elastic expert cache, where the sequences' full-attention value planes cannot all
    // reach max_context, they share the room the device has (Executor::shared_bytes) when it holds
    // one whole context; otherwise such a run does not start.
    bool share_context = false;
    // One checkpoint of every sequence's rings (snapshot/restore), allocated with the caches.
    bool checkpoints = true;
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
    float expert_route_bias        = 0.0F;
    bool expert_route_bias_prompts = false;
    // Disk experts: a drive mirror and the direct path (core/expert_disk.h).
    ExpertDiskReads expert_disk{};
    // --expert-map (ExpertDeliveryOptions::map).
    std::filesystem::path expert_map;
    // --gumbel-sampling: draft() may take samplers, whose rows' assistant then draws its drafts.
    bool sampled_drafts = false;
    // The model's masked block drafter, its standalone DSpine drafter (Model::dspine()) or its
    // DFlash or DSpark drafter (Model::dflash()), drafts draft_tokens a round in the assistant's
    // place.
    bool dspine = false;
    // YaRN past the model's native window (a factor above one) for the full-attention blocks'
    // rotation, the assistant's included: their proportional schedule takes YaRN's frequencies,
    // and the queries the square of its attention factor. The sliding-window blocks never see a
    // distance past their window and keep their rotation. Inactive keeps every rotation as is.
    ops::RopeYarn rope_yarn;
};

// One media item's units in a prompt chunk: consecutive units (an image, or frames of a video) of
// grid_w x grid_h patches, and the chunk row of each unit's first soft token; a unit's
// (grid_w / pooling) x (grid_h / pooling) soft tokens fill the rows from there. The units come as
// their patches, BF16 [units][grid_h * grid_w][patch features] in host memory, which the device
// tower encodes, or as soft-token embeddings already computed (the CPU tower), BF16
// [units][tokens][hidden] in host memory. `keys` names each unit's soft tokens in the cache
// forward() takes, which gets those it encodes.
struct ChunkMedia {
    std::int32_t grid_w = 0, grid_h = 0;
    std::span<const std::uint16_t> patches;
    std::span<const std::uint16_t> embeddings;
    std::vector<std::uint32_t> rows;
    std::vector<runtime::VisionEmbeddingKey> keys;
};

// One sequence's prompt tokens in a shared prompt pass (Executor::forward_pieces).
struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    // The logits of the piece's last token: one column of logits() each, in piece order.
    bool logits = false;
};

struct ExecutorMemory {
    std::uint64_t kv_bytes        = 0;
    // Beside an elastic expert cache, the full-attention caches grow with their sequences: the
    // bytes backed now, of kv_bytes at most.
    std::uint64_t kv_backed_bytes = 0;
    bool kv_grows                 = false;
    // The shared KV page pool (0 pages: none): its pages, their size, and the positions one
    // sequence holds with the whole pool.
    std::uint32_t kv_pages          = 0;
    std::uint64_t kv_page_bytes     = 0;
    std::uint32_t kv_page_positions = 0;
    std::uint64_t workspace_bytes = 0;
    // A device vision tower: the scratch of one encode within workspace_bytes, and the device bytes
    // the tower owns beside the model's weights (the streamed window and its resident copies).
    std::uint64_t vision_encode_bytes = 0;
    std::uint64_t vision_owned_bytes  = 0;
    // A masked block drafter's rings, head-write table, features, operands and workspace.
    std::uint64_t dspine_bytes = 0;
    ExpertDeliveryMemory experts;
};

// A sequence's checkpoint: its sliding-window rings, kept in the executor's checkpoint storage of
// that sequence (one per sequence), and its position, which Executor::restore resumes from. The
// full-attention caches of earlier positions are not copied, since a sequence only writes positions
// at or past its own.
struct SequenceSnapshot {
    std::uint32_t position = 0;
};

// A sequence's state in host memory, laid out as image_bytes() sizes it: its sliding-window rings,
// its full-attention rows below `position` and a DSpine drafter's lane. The context cache keeps
// prefixes this way beyond the device's sequences; the header travels beside the bytes.
struct SequenceImage {
    std::uint32_t position = 0;
};

class Executor {
public:
    // Logit rows forward() may leave at once.
    static constexpr std::uint32_t kMaxLogitRows = 256;

    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    // Position 0; growing caches give the sequence's rows back (ExecutorMemory::kv_grows), and
    // the shared KV page pool takes the sequence's pages back unless `keep_pages`.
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
    // The device bytes the sequences' full-attention value planes share
    // (ExecutorOptions::share_context): a request holds context_bytes() of its prompt and output in
    // them while it runs (runtime/engine/shared_context.h). 0 where every sequence has room for
    // max_context.
    [[nodiscard]] std::uint64_t shared_bytes() const noexcept;
    // The positions the shared bytes hold, as one sequence's rows; 0 where not shared.
    [[nodiscard]] std::uint32_t shared_positions() const noexcept;
    // The device bytes a sequence's full-attention value planes take backed to `positions`.
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const;
    // The positions sequence `sequence`'s full-attention value planes are backed to.
    [[nodiscard]] std::uint32_t backed_positions(std::uint32_t sequence) const;
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;
    // Loads the kernels every route reaches, and captures the decode graphs.
    void warm_up();
    // Check after a stream completion and before output publication.
    void check_experts() const;
    [[nodiscard]] ExpertDeliveryStats expert_stats() const;
    // Every route the decode and verification calls took through each expert layer's experts
    // since warm-up, the form a recorded routing profile takes.
    [[nodiscard]] ExpertRouteCounts expert_totals() const;
    // The CPU's share of missing experts: its threads and backend, or empty without one.
    [[nodiscard]] std::string expert_cpu_description() const;
    // Prompt tokens one forward() may take: prefill_chunk, or with host or disk experts a span of
    // several chunks (as many as memory allows beside the expert cache), which forward() runs
    // block by block so that each block's missing experts cross the bus once for all of them.
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    // Runs up to prompt_step() tokens at the sequence's next positions and leaves the logits of the
    // last `logit_rows` (at most kMaxLogitRows) in logits(). With no logit rows (a chunk whose
    // output nothing reads), a full-attention last block only writes the chunk's keys and values,
    // the bytes the whole block writes, and the assistant drafts after the next chunk. The soft
    // tokens of `media` take the place of their rows' placeholder embeddings, and with the vision
    // config's bidirectional attention a unit's soft tokens see each other in the sliding-window
    // blocks; a unit must lie whole in one chunk. A call of more than prefill_chunk tokens (a span)
    // carries no media, its logit rows lie in its last chunk, and each of its chunks computes the
    // bits it would alone.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const ChunkMedia> media = {},
                 std::uint32_t state_at = 0, runtime::VisionEmbeddingCache* media_cache = nullptr);
    // Runs `tokens`, of any count the sequence has room for, at its next positions and hands `take`
    // the logits of the rows from `first_row` on, in order. Where prompt_step() is a span, the
    // tokens run a span at a time, so that experts kept off the GPU cross the bus once for its
    // rows; else in chunks of up to kMaxLogitRows.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take);
    // Branches of a text prompt in one pass, each continuing the sequence from its position:
    // branch b runs `lengths[b]` of `tokens` (in branch order, at most prefill_chunk in all, at
    // most kMaxLogitRows branches) at the positions after the sequence's, seeing the sequence's
    // keys and its own, no other branch's. Leaves the logits of each branch's last token in
    // logits(), one column per branch in order. The sequence keeps its position and window.
    void forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    // Text prompt tokens of several sequences (distinct, at most prefill_chunk tokens in all) in
    // one pass, each piece at its sequence's next positions as forward() runs it: the products,
    // routers and experts take every piece's rows in one call, the keys, values and attention each
    // piece's own sequence. A row's arithmetic follows the call's width, as in a decode step of
    // several sequences. Leaves one logit column per piece that wants it, in piece order; after
    // a piece without logits the assistant drafts after the sequence's next chunk, as after
    // forward() without logit rows.
    void forward_pieces(std::span<const PromptPiece> pieces);
    // Whether prompt chunks may carry media.
    [[nodiscard]] bool vision() const noexcept;
    // The device time the last forward() spent on its media (encoding and placing its soft
    // tokens); waits for it.
    [[nodiscard]] double last_media_seconds() const;
    // One token of each of `sequences` (distinct) at its next position; logits one column each.
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // BF16 [vocab, rows], ready on head_stream().
    [[nodiscard]] Tensor logits(std::uint32_t rows) const;

    // The assistant (draft_tokens > 0). A sequence can draft once a prompt chunk, a decode step or
    // a commit has left the target's hidden state after its last fed token; with a DSpine drafter,
    // once it holds a position.
    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    // The most drafts a verification takes per sequence: the drafter's or a lookup's, the wider.
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    [[nodiscard]] bool can_draft(std::uint32_t sequence) const;
    // `steps` (1..draft_tokens) drafts after each sequence's anchor, the token its next position
    // takes: drafts[j * steps + i] is sequence j's i-th draft, the assistant's argmax. With
    // `configs` (one per sequence; penalties, masks and counts unused) and `lengths`, draft i of
    // sequence j is drawn from the assistant's distribution under configs[j] with the key
    // (configs[j].seed, lengths[j] + i + 1, kSamplePurposeDecode), the key of the verification
    // column that draws the target's token at its place; a row at temperature 0 takes the argmax.
    // With extents, return each row's length through the first token at or below draft_min_p.
    // Unused columns of that row contain zero.
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::span<std::int32_t> drafts, std::uint32_t steps,
               std::span<const ops::SamplingConfig> configs = {},
               std::span<const std::int32_t> lengths = {},
               std::span<std::uint32_t> extents = {});
    // The DSpine drafter's proposals (ExecutorOptions::dspine): for each of up to eight `sequences`
    // (distinct), the k (1..draft_tokens) greedy drafts after its anchor, the token its next
    // position takes, and each draft's probability under the drafter's refined law;
    // drafts[j * k + i] and confidence[j * k + i] are sequence j's i-th. Returns once both are on
    // the host. With `samplers` (one a sequence, runtime/contract/draft_sampling.h) a Gumbel row's
    // DSpark drafts are the drafter's own draws under the noise of the target's decode keys there;
    // a DFlash drafter without a Markov head and a DSpine drafter stay greedy.
    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {});
    // widths[j] (1..verify_tokens() + 1) tokens of sequence j (its anchor, then its drafts; without
    // widths, tokens.size() / sequences.size() each) at its next positions, as decode rows: logits
    // one column each, sequence by sequence. The positions advance only with commit().
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    // Keeps the first kept[j] (1..its width) of sequence j's verified tokens.
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    [[nodiscard]] cudaStream_t head_stream() const noexcept;
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& from);
    // Takes the sequence back `tokens` positions, to the state it had before it read them: false,
    // changing nothing, when its sliding-window rings no longer hold the window before that
    // position. They hold it for as many positions as their slots exceed the window and a
    // round's drafts, and not before the sequence's last prompt, checkpoint or image; rings no
    // wider than the window hold it for the 32 decode steps after hold().
    bool rewind(std::uint32_t sequence, std::uint32_t tokens);
    // How many positions past `position` (one the sequence has read, not before its last prompt,
    // checkpoint or image) it may read and still rewind() to it: the rings' spare slots, or the
    // rows a hold() at or before that position keeps; with `hold`, as if hold() marked it now.
    [[nodiscard]] std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position,
                                             bool hold) const;
    // The sequence may return to its current position: its next decode steps keep the rows they
    // overwrite in rings no wider than the window. release_hold() ends that.
    void hold(std::uint32_t sequence);
    void release_hold(std::uint32_t sequence);
    // Bytes of an image at `position`.
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    // Copies the sequence's state into `pages`, pinned host memory that holds image_bytes() of its
    // position in consecutive slices of `page_bytes` (the last one may be partly used): its live
    // state, or the state at `at`, its checkpoint, whose positions it has not written since.
    // Snapshots, restores and image copies are enqueued on the executor's stream, ordered with
    // the work around them, and the host does not wait for them: device work enqueued later sees
    // them done, and pages are only to be rewritten by later image copies.
    // The pages before `first_page` hold their bytes already.
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page = 0);
    // The bytes at an image's start that every later image of the same state repeats (none
    // without ExecutorOptions::image_blocks), and ImageFloors::take.
    [[nodiscard]] std::uint64_t image_stable_bytes(std::uint32_t position) const;
    std::uint32_t take_image_floor(std::uint32_t sequence);
    // Makes the sequence hold the image's state.
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::gemma4
