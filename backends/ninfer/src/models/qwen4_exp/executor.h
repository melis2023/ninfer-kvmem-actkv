#pragma once

// The forward pass of Qwen3.8-Flash-Next over a loaded Model: the four-stream residual stack in
// FP32, Gated DeltaNet and sparse-attention mixers, the PLE n-gram injection and the 512-expert
// MoE, layer by layer on each layer's stage device, the stack crossing to the next device at a
// stage boundary. The executor owns every sequence's mutable state (recurrent and convolution
// states, paged KV, the indexer's pooled keys, the PLE history and n-gram context) and the
// workspace; the model stays immutable.
//
// MTP speculative decoding (a model loaded with its MTP block and ExecutorOptions::draft_tokens):
// the MTP block drafts from the stack the target left at a sequence's last position and the token
// that follows (vLLM's cells: cell i pairs the target's pre-mixer stack of position i with token
// i + 1 and rotates at i), verify() runs a sequence's anchor and drafts without committing them,
// and commit() keeps a prefix: the Gated DeltaNet layers replay their recorded transitions over it
// (gdn_replay_fold), the sparse-attention indexer tails and the PLE history advance over it from
// what the verification recorded, and the MTP block catches up over the committed cells. Every
// other pass (a prompt chunk, a plain decode step) advances the MTP block too, so a sequence can
// draft whenever it decodes. A catch-up runs the block's attention and router but not its
// experts, whose output only a draft reads.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/tensor.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/engine_options.h"
#include "ninfer/kv_cache_storage.h"
#include "ninfer/observability/resources.h"
#include "models/qwen4_exp/expert_cache.h"
#include "models/qwen4_exp/hybrid_experts.h"
#include "models/qwen4_exp/model.h"
#include "models/qwen4_exp/ngram_component.h"
#include "models/qwen4_exp/ngram_hash.h"
#include "models/qwen3_5/program/vision_control.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct ExecutorOptions {
    std::uint32_t max_context = 32768;
    // Tokens per forward call: a prompt is fed in calls of at most this many.
    std::uint32_t prefill_chunk = 2048;
    std::uint32_t sequences     = 1;
    // The n-gram table of the PLE layer. Empty runs the model without it: the PLE injection is
    // skipped, which is what an all-zero table would give.
    std::optional<NgramTableSource> ngram;
    NgramReadOptions ngram_read;
    // GGUF IQ1_M routed experts of a wide call over device banks: the integer matrix kernel once
    // the call routes enough rows to each expert (gguf::iq1m_moe_matrix_pays), or (false) the
    // vector products.
    bool iq1m_matrix = true;
    // GGUF NVFP4 routed experts of a wide call take NVFP4 activations on a device that runs the
    // 120a code (gguf::moe_matrix_fp4); false keeps them on q8_1 (--nvfp4-w4a16, --nvfp4-w4a8-int).
    bool nvfp4_a4 = true;
    // Host- or disk-resident experts: device memory lent to the expert cache, split evenly over
    // the ranks; kAutoExpertCache starts at half of what each device has free less a margin,
    // which grow_expert_cache completes once startup has allocated the rest; 0 none (host
    // experts only).
    static constexpr std::uint64_t kAutoExpertCache = ~std::uint64_t{0};
    std::uint64_t expert_cache_bytes                = kAutoExpertCache;
    HybridExpertOptions hybrid_experts;
    // Decode steps (one token), verifications of up to eight tokens and draft chains of a single
    // sequence of device- and host-resident experts replay CUDA Graphs, a graph per segment of
    // consecutive layers on one device, which the sequences share.
    bool cuda_graphs = true;
    // A model loaded with its Vision tower: the most merged tokens of the media one prompt encodes
    // (those past the prefix it resumes from), which sizes the encoder's workspace and the
    // embeddings a prefill reads.
    std::uint32_t vision_max_merged_tokens = 16384;
    // Where the tower runs: Resident on the device, or Cpu on host threads with lazily loaded
    // FP32 weights (Overlay is refused for this family).
    VisionResidency vision_residency = VisionResidency::Resident;
    // How the sparse-attention layers store their paged KV: any storage kv_cache_append writes
    // for two heads of 256.
    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    // The MTP layer's own KV cache (--mtp-kv-dtype): BF16 by default, int8 trades memory.
    KvCacheStorage mtp_kv_storage = KvCacheStorage::Fp8E4M3Row256;
    // Positions of each sparse-attention layer's KV a sequence keeps in device memory; 0 keeps
    // all of them. Fewer than max_context streams those layers (ops/kv_stream.h): their paged KV
    // lives in pinned host memory, and the device keeps that many positions' blocks (at least
    // what one decode or verification call reads), the ones the indexer selected most recently.
    // A prompt chunk reads one layer's KV from a staging copy on the device.
    std::uint32_t kv_resident = 0;
    // With kv_resident 0 on one device: the layers stream as with kDefaultKvResidentPositions when
    // every position's KV would take more than half the device memory free after the weights, or
    // half as many where a drafter runs and the indexer's pooled keys and a prompt chunk's scores
    // would take more than half that memory, where the indexer also scores a chunk's queries in
    // spans (--kv-resident auto with device experts), so a long context leaves room for the
    // drafter and the workspace.
    bool kv_resident_when_short = false;
    bool fit_prefill_chunk = false; // The Engine may narrow its automatic prompt chunk.
    // Drafts per speculative round (1..15), for a model loaded with its MTP block (or with
    // `dflash2`, its DFlash2 drafter); 0 runs without speculation.
    std::uint32_t draft_tokens = 0;
    // The most drafts a context lookup proposes a round (0..15, with draft_tokens): a
    // verification checks up to the wider of the two, while the drafter's rounds keep
    // draft_tokens.
    std::uint32_t lookup_tokens = 0;
    // The drafts come from the DFlash2 drafter the model was loaded with (one masked block over
    // a context ring of the target's features) instead of the MTP block.
    bool dflash2 = false;
    // The drafts come from the standalone DSpine drafter the model was loaded with
    // (LoadOptions::dspine): DFlash2's ring, taps and rounds, with DSpine's block and code bridge.
    bool dspine = false;
    // Absolute greedy-draft probability floor; zero disables confidence computation.
    float draft_min_p = 0;
    // --gumbel-sampling: draft() may take samplers, whose rows' MTP block then draws its drafts.
    bool sampled_drafts = false;
    // follow() may chain a lone sequence's next drafts to its verification.
    bool follow_drafts = true;
    // YaRN past the model's native window (a factor above one), for the sparse-attention layers'
    // RoPE, their indexer's and the MTP block's alike; inactive keeps the unscaled rotation.
    ops::RopeYarn rope_yarn;
    // With tensor parallelism, how the ranks' exchanges travel (TensorParallelExchange), and
    // whether a prompt chunk's partials cross rounded to BF16 (Rounded partials there).
    TensorParallelTransport tensor_parallel_transport = TensorParallelTransport::Auto;
    TensorParallelPartials tensor_parallel_prompt_partials = TensorParallelPartials::Fp32;
};

// One media item of a prompt for the Vision tower: its patches and the frontend's control.
struct MediaItem {
    std::span<const std::uint16_t> patches;
    const qwen3_5::VisionItemControl* control = nullptr;
};

// One sequence's prompt tokens in a packed prompt span (Executor::forward_pieces).
struct PromptPiece {
    std::uint32_t sequence = 0;
    std::span<const std::int32_t> tokens;
    // Whether the piece leaves its last token's logits; a piece that does not end its prompt
    // need not (Executor::forward_pieces).
    bool logits = true;
    // The next position whose state is kept (anchor, shared prefix checkpoint, or prompt end);
    // 0 keeps the piece's own last window.
    std::uint32_t state_at = 0;
};

struct SequenceSnapshot;

// A place inside a prompt step where Executor::forward keeps the sequence's state: after the
// first `tokens` of the step, into `state`.
struct PromptCut {
    std::uint32_t tokens    = 0;
    SequenceSnapshot* state = nullptr;
};

struct ExecutorMemory {
    struct Rank {
        std::uint64_t state_bytes        = 0; // the sequences' state of the rank's layers
        std::uint64_t workspace_bytes    = 0;
        std::uint64_t expert_cache_bytes = 0;
    };
    // Over every device.
    std::uint64_t state_bytes        = 0;
    std::uint64_t workspace_bytes    = 0;
    std::uint64_t expert_cache_bytes = 0;
    // The sparse-attention layers' KV and scale pages on the device (a streamed layer's pool), in
    // state_bytes, and a streamed layer's pinned host copies.
    std::uint64_t kv_bytes      = 0;
    std::uint64_t host_kv_bytes = 0;
    bool streamed_kv            = false;
    // A prompt span's tokens (0 without spans) and its planes' bytes, in workspace_bytes, with
    // its expert groups' where `span_groups`.
    std::uint32_t span_tokens = 0;
    std::uint64_t span_bytes  = 0;
    bool span_groups          = false;
    std::vector<Rank> ranks; // by device rank
};

// One sequence's recurrent state at its position: the Gated DeltaNet and convolution states, the
// indexer's partial block, the PLE history and the n-gram context. Executor::restore continues
// the sequence from that position after it moved on; the paged KV and the indexer's pooled keys
// of earlier positions are not copied, since a sequence only writes positions at or past its own.
// Device buffers on each layer's device, sized at the first snapshot (or by size_snapshot) and
// reused after.
struct SequenceSnapshot {
    struct Layer {
        std::vector<DeviceBuffer> buffers; // ssm, conv, tail, history; empty where absent
    };
    std::vector<Layer> layers;
    // The MTP block: its indexer tail and the stack its next cell starts from.
    std::vector<DeviceBuffer> mtp;
    // The DFlash2 drafter: the sequence's context ring lane (every layer's K, then its V).
    DeviceBuffer ring;
    bool drafter_follows   = false;
    // The state was computed without the loop adapter's LoopCD-Hidden (Executor::set_loop_cd);
    // restore() sets the sequence so again.
    bool loop_cd_off       = false;
    std::uint32_t position = 0;
    NgramContext context;
};

// A sequence's whole state at a position, in host memory: the paged KV and the indexer's pooled
// keys of the positions before it, the recurrent state there, and the MTP block's, in the byte
// layout image_bytes() sizes. The context cache keeps prefixes this way beyond the device's
// sequences. The header travels beside the bytes.
struct SequenceImage {
    std::uint32_t position = 0;
    NgramContext context;
    bool drafter_follows = false;
    // As SequenceSnapshot::loop_cd_off; load_image() sets the sequence so.
    bool loop_cd_off = false;
};

class Executor {
public:
    Executor(const Model& model, DeviceContext& device, ExecutorOptions options);
    ~Executor();
    Executor(const Executor&)            = delete;
    Executor& operator=(const Executor&) = delete;

    [[nodiscard]] const ExecutorOptions& options() const noexcept;
    [[nodiscard]] ExecutorMemory memory() const noexcept;
    // The n-gram table's reads since startup, and the RAM its resident rows take.
    [[nodiscard]] NgramTableStats ngram_stats();
    [[nodiscard]] std::uint64_t ngram_resident_bytes() const noexcept;
    // The tensor-parallel exchange's routes (TensorParallelExchange::describe); empty without
    // tensor parallelism.
    [[nodiscard]] std::string tensor_parallel_routes() const;

    // Empties the sequence: position zero, zero states, a fresh n-gram context.
    void reset(std::uint32_t sequence);
    // Whether the loop adapter's LoopCD-Hidden corrects the sequence's tokens from its next pass
    // on (off for a request with thinking off, docs/looped-qwen.md); on at startup. A state
    // computed one way serves only prompts that run the same way: snapshots and images record it
    // (loop_cd_off) and restoring them sets it. No effect without LoopCD-Hidden.
    void set_loop_cd(std::uint32_t sequence, bool on);
    [[nodiscard]] bool loop_cd_off(std::uint32_t sequence) const;
    // Discards a pass interrupted inside a layer, draining its row reads and device work before
    // releasing provisional state. The caller must discard this sequence's reusable prefix.
    void abort(std::uint32_t sequence);
    // Rethrows a failure the staged misses' service recorded while serving a pass's layers (a
    // failed expert read among them). Such a pass ran without some missing experts, so call this
    // once its results are on the host and before they are used. No effect without staged misses.
    void raise_service_failure();
    // Runs the routes requests take once and resets the sequences, so that requests neither pay
    // for loading their kernels (CUDA loads each at its first launch) nor take device memory for
    // them or for CUDA Graphs: on sequence 0 one token, a verification's width, a full prefill
    // chunk (16 tokens with host or disk experts, which a chunk would copy or read whole), with
    // drafts a verification at every width and a commit, then the CUDA Graphs of a decode step, of
    // a verification at every width up to eight and of every draft chain or step; over every
    // sequence a decode step of each batch size and, with drafts, a round of all of them.
    void warm_up();
    // After warm_up and every other allocation of startup (snapshot buffers among them): gives
    // the automatic expert cache (host, disk or native host experts) what each device still has
    // free beyond `keep_free_bytes`, as more slots. No effect without one.
    void grow_expert_cache(std::uint64_t keep_free_bytes, std::uint64_t target_bytes = 0);
    // Device bytes, on the rank that took the most, of the CUDA Graphs the warm-up captured
    // (zero without CUDA Graphs).
    [[nodiscard]] std::uint64_t graph_bytes() const;
    // Gives `out` the device buffers snapshot() fills for a sequence, unless it has them.
    void size_snapshot(SequenceSnapshot& out);
    // The device bytes those buffers take, by device rank.
    [[nodiscard]] std::vector<std::uint64_t> snapshot_bytes() const;
    // The device bytes of one sequence's own state (recurrent state, indexer keys, KV or its
    // streamed pool, MTP state), by device rank: what one sequence fewer gives back.
    [[nodiscard]] std::vector<std::uint64_t> sequence_bytes() const;
    [[nodiscard]] std::uint32_t position(std::uint32_t sequence) const;

    // Prompt tokens one forward() may take: prefill_chunk, or with layer-major spans (one stage,
    // GGUF host or disk experts) several chunks, which forward() runs layer by layer so that each
    // layer's uncached experts cross the bus once for all of them, a media prompt's as a text
    // prompt's.
    [[nodiscard]] std::uint32_t prompt_step() const noexcept;
    // Runs `tokens` (at most prompt_step()) at the sequence's next positions and leaves the
    // logits of the last `logit_rows` of them in logits(), BF16 [vocab, logit_rows] on the head
    // device. With `logit_rows` 0 the step leaves no logits, and unless an MTP block follows the
    // prompt the last layer of the step's chunks, a sparse-attention one, runs only its KV and
    // indexer appends, which leave the sequence as the whole layer does; in a step that leaves
    // logits, the chunks that share no expert call of the last layer with its last chunk run that
    // layer so as well. Work is queued on the device streams; logits() is ready on
    // head_stream(). Once the table rows of `tokens` are read, the rows of `next` (the known
    // tokens that follow, at most prompt_step()) are hinted, to be read while the device runs
    // `tokens`. With a `cut` (needs packs_prompts(); 0 < cut.tokens < tokens.size()), the step's
    // chunks restart at the cut, as two calls split there would run them, and cut.state takes
    // the sequence's state there, as snapshot() after the first of those calls would, while the
    // step runs on in one span.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const std::int32_t> next = {},
                 PromptCut cut = {}, std::uint32_t state_at = 0);
    // Whether forward_pieces() runs: prompt steps are layer-major spans.
    [[nodiscard]] bool packs_prompts() const noexcept;
    // Called on the calling thread of forward() and forward_pieces() as a layer-major span has
    // queued each layer: the layers done and the span's layers. With the experts off the GPU the
    // host waits for each layer's routes, so the count follows the device within a layer. Empty:
    // none.
    void set_span_progress(std::function<void(std::uint32_t done, std::uint32_t layers)> progress);
    // The widest prompt chunk a span runs alone over the cache and the missed experts rather than
    // from the layer's copied experts (64 tokens without the lossy tail skip, else 8); 0 without
    // spans. A step of such chunks only copies the experts it misses.
    [[nodiscard]] std::uint32_t narrow_prompt_tokens() const noexcept;
    // The prompt tokens of several distinct sequences in one span (prompt_step() tokens in all,
    // at most max_logit_rows() pieces), each piece at its sequence's next positions with the
    // arithmetic forward() gives it, while each layer's uncached experts cross the bus once for
    // all of them. Leaves the logits of each piece's last token in logits(), one column per piece
    // in order, where the piece wants them (PromptPiece::logits; as forward() with 0 rows, a piece
    // without them may run its last layer's appends alone). A media prompt's tokens run only as a
    // single piece. `next`, as in forward(), are the known tokens after the last piece.
    void forward_pieces(std::span<const PromptPiece> pieces,
                        std::span<const std::int32_t> next = {});
    // Branches of a sequence in one pass, each from the state `at` (a snapshot of the sequence):
    // branch b runs `lengths[b]` of `tokens` (in branch order, at most prefill_chunk in all) at the
    // positions after `at`, its mixers from `at`'s state, while every layer's experts run over all
    // branches' tokens at once. Leaves the logits of each branch's last token in logits(), one
    // column per branch in order, at most max_logit_rows() branches. The sequence then holds the
    // last branch's state, which its MTP block does not follow; restore it before it runs again.
    // Needs runs_branches(): no streamed KV layer.
    void forward_branches(std::uint32_t sequence, const SequenceSnapshot& at,
                          std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    // A prompt's last tokens and the first branches of a branched read in one pass, so their
    // experts cross the bus once: the first `prompt` of `tokens` continue the sequence, `at` takes
    // its state at their end (as snapshot() would; the MTP block follows none of the pass), and
    // the branches (`lengths`, the rest of `tokens`) run from there as forward_branches() runs
    // them, with the same logits. Needs runs_branches().
    void forward_prompt_branches(std::uint32_t sequence, std::uint32_t prompt, SequenceSnapshot& at,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);
    [[nodiscard]] bool runs_branches() const noexcept;
    // The most logit rows one pass leaves.
    [[nodiscard]] std::uint32_t max_logit_rows() const noexcept;
    // Runs one token of each of `sequences` (distinct) at its next position in one pass, and
    // leaves their logits in logits(), one column per sequence in that order. The experts read
    // their weights once for the whole batch; each sequence's mixers run on its own state.
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    // Copies the sequence's recurrent state into `out`, and back; both wait for the copies.
    void snapshot(std::uint32_t sequence, SequenceSnapshot& out);
    void restore(std::uint32_t sequence, const SequenceSnapshot& from);
    // Bytes of an image at `position`.
    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const;
    // Copies the sequence's state into `pages`, host memory that holds image_bytes() of its
    // position in consecutive slices of `page_bytes` (the last one may be partly used): its live
    // state, or the state at `at`, a snapshot it took whose positions it has not written since.
    // Returns the image's header once the copies are done.
    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes);
    // Makes the sequence hold the image's state; returns once the copies are done.
    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes);
    // Vision: encodes the media of the prompt the sequence prefills next from its position (a
    // prefix of the prompt it holds, or none), whose image and video tokens then take the items'
    // merged embeddings in place of the token embedding; items wholly inside that prefix are not
    // encoded again, and the merged-token limit counts the others. `rope_positions` holds the
    // prompt's three RoPE position axes, axis-major [3, tokens]; every later position rotates at
    // its index plus `rope_delta`. The embeddings are kept until another sequence's media replace
    // them, so the prompt must be prefilled before that. Returns the items encoded, once the tower
    // has run.
    std::size_t set_media(std::uint32_t sequence, std::span<const MediaItem> items,
                          std::vector<std::int32_t> rope_positions, std::int32_t rope_delta);
    [[nodiscard]] bool vision() const noexcept;

    // Speculative decoding with the MTP block or the DFlash2 drafter; every call needs an
    // executor with drafts.
    [[nodiscard]] std::uint32_t draft_tokens() const noexcept;
    // The most drafts a verification checks: the wider of draft_tokens() and the options'
    // lookup_tokens; 0 without drafts.
    [[nodiscard]] std::uint32_t verify_tokens() const noexcept;
    // Whether the sequence's drafter follows its tokens (the MTP block's state, which a prompt
    // that ends in media breaks until the sequence is reset, or the DFlash2 context ring); a
    // sequence drafts only from a position past its first.
    [[nodiscard]] bool can_draft(std::uint32_t sequence) const;
    // The sequence's drafter stops following its tokens until a reset or a restore of a state
    // that follows them: its passes skip the MTP block's catch-up or the ring's context, for a
    // request that never drafts.
    void stop_drafting(std::uint32_t sequence);
    // Drafts `steps` tokens (1..draft_tokens(); 0 means draft_tokens()) for each of `sequences`
    // (distinct) from its next position. The MTP block runs its anchor (the token it sampled last
    // and has not fed) and then its own drafts, greedily; the DFlash2 drafter proposes all of them
    // in one block from the anchor and the ring. `out` receives them sequence-major, each
    // sequence's row draft_tokens() long; returns once they are on the host, with the number of
    // steps run. Optional `extents` receives one length per sequence, up to the first draft at or
    // below the probability floor (DFlash2: the selector's probability of its draft). Without a
    // floor or `extents` an MTP chain of `steps` runs whole, captured once per step count; with
    // both, each step runs from its own graph and the chain ends at the first step after which
    // every sequence has drafted at or below the floor (the row's entries past the steps run are
    // -1). With `configs` (one per sequence; penalties, masks and counts unused) and `lengths`,
    // the MTP block draws draft i of sequence j from its distribution under configs[j] with the key
    // (configs[j].seed, lengths[j] + i + 1, kSamplePurposeDecode), the key of the verification
    // column that draws the target's token at its place; a row at temperature 0 takes the argmax.
    // The DFlash2 drafter proposes greedily at temperature 0 and samples from its selector's
    // candidate distribution at a positive temperature, whatever the draw (a Gumbel config under
    // --gumbel-sampling couples its filtered candidates to the target's keyed noise).
    std::uint32_t draft(std::span<const std::uint32_t> sequences,
                        std::span<const std::int32_t> anchors, std::span<std::int32_t> out,
                        std::span<std::uint32_t> extents = {}, std::uint32_t steps = 0,
                        std::span<const ops::SamplingConfig> configs = {},
                        std::span<const std::int32_t> lengths       = {});
    // The last DFlash2 proposal's selector probability of each draft, [K, S], for a verifier that
    // accepts a draft with min(1, p/q) instead of requiring the target's own draw.
    [[nodiscard]] Tensor draft_confidence(std::int32_t k, std::int32_t batch) const;
    // The last DFlash2 proposal's candidate ids [16, K, B] and their proposal probabilities
    // [16, K, B] on the head rank, for a sparse probabilistic verifier.
    [[nodiscard]] Tensor draft_candidates(std::int32_t k, std::int32_t batch) const;
    [[nodiscard]] Tensor draft_proposal_q(std::int32_t k, std::int32_t batch) const;
    // Runs 1..verify_tokens() + 1 tokens of each sequence (its anchor, then its drafts) at its next
    // positions without committing them, and leaves the logits of every token in logits(), one
    // column per token, sequence after sequence. The sequences' positions and states stay where
    // they were until commit(). `widths` gives each sequence's token count; without it every
    // sequence has the same width, tokens.size() / sequences.
    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {});
    // Chains the next round's drafts to the last verify(), of `sequence` alone, on the device: from
    // the run of tokens its acceptance licenses (`licensed`, device I32 [its width], of which the
    // first `count`, device I32 [1]; both written by work already queued on head_stream()) the MTP
    // block runs the cells of the run and then draft_tokens() drafts, or the DFlash2 or DSpine
    // drafter takes the run's features into its ring and drafts one block, without a wait on the
    // host. A commit() of at most the run's tokens then leaves the drafter's state as its own
    // cells or features would, and a draft() from the run's last token after it returns the chained
    // drafts. With a sampling `sampler` the MTP block's are drawn as draft() draws them for a
    // sequence of `length` tokens plus the run. Returns false, and queues nothing, where the
    // sequence, the verification or the executor's placement has no such chain (device experts, one
    // device, CUDA Graphs).
    bool follow(std::uint32_t sequence, const Tensor& licensed, const Tensor& count,
                std::int32_t length, const ops::SamplingConfig* sampler = nullptr);
    // The next tokens of a request's text (its prompt, then what it generates): drafts through a
    // proposal head may take the rare ones too (draft_mentions.h). No effect without such a head.
    void mention(std::span<const std::int32_t> tokens);
    // Keeps the first `columns[i]` (1..its verified width) tokens of the last verify() of
    // `sequences[i]`, which lists the verified sequences in their order: each sequence's state is
    // then what feeding those tokens would have left, and its MTP block has run their cells (or
    // its DFlash2 ring holds their context).
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> columns);

    [[nodiscard]] Tensor logits(std::uint32_t rows) const;
    [[nodiscard]] std::size_t head_rank() const noexcept;
    [[nodiscard]] ExpertCacheStats expert_cache_stats() const noexcept;
    [[nodiscard]] std::string expert_execution_profile() const;
    // GGUF host or disk experts with a CPU share: its threads and vector backend; else empty.
    [[nodiscard]] std::string expert_cpu_description() const;
    // The widest verification whose missing experts CPU threads share: with a CPU share, every
    // miss of a call of up to kNarrowMissTokens tokens, and with GGUF host experts those of few
    // pairs up to kCpuMissTokens; 0 without a CPU share. Wider calls copy every miss to the GPU.
    [[nodiscard]] std::uint32_t cpu_share_tokens() const noexcept;
    [[nodiscard]] bool hybrid_experts() const noexcept;
    void save_expert_profile() const;
    // Worker-thread scope only. The owner retains the flag until the eager call returns, then
    // clears the borrow. No consumer thread mutates Program state through this method.
    void bind_cancellation(const std::atomic<bool>* cancelled) noexcept;
    [[nodiscard]] cudaStream_t head_stream() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4_exp
