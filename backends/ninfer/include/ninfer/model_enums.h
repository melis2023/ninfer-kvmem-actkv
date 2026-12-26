#pragma once

// Engine-wide choices of purpose, KV capacity, speculative drafting and weight residency that
// the Engine options, the statistics and the model loaders share.

#include <cstdint>
#include <filesystem>
#include <optional>

namespace ninfer {

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

enum class ProposalHead : std::uint8_t {
    // The artifact's optimized proposal head when it stores one, the full output head otherwise;
    // resolved when the model loads.
    Auto,
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
    DSpark, // the release's DSpark drafter (DeepSeek-V4.1, Inkling 2)
    DSpine, // a standalone DSpine drafter artifact (SpeculativeOptions::draft_model)
    DMtp, // Qwen4-35B-A3B MTP followed by a standalone DMTP block
    SoloSpec, // a LoRA draft pass and the target's own verification (--solospec-adapter)
};

// How many of its drafts an MTP round verifies: always all of them, or a width the Engine adapts
// to the drafts' measured survival and the measured round cost. Greedy output does not depend on
// it.
enum class MtpDraftPolicy : std::uint8_t {
    Fixed,
    Adaptive,
};

enum class VisionResidency : std::uint8_t {
    Resident, // fixed Vision GPU allocations for the process lifetime
    Overlay,  // tower host-pinned; each image borrows device memory inside a bounded window
    Cpu,      // tower decoded to FP32 host memory and run on CPU threads; no device Vision memory
    // Overlay where the routed experts are off the device (the tower's memory then holds experts),
    // Resident otherwise. The Engine resolves it before it loads the model.
    Auto,
};

// Where the input token embedding lives (Qwen3.5, Flash-Next's family and Mistral 5 Nano). The
// table is only read as a gather of one row per token, so it can stay in host RAM that the device
// reads in place.
enum class EmbeddingResidency : std::uint8_t {
    // In the primary device's weight arena.
    Device,
    // In page-locked host RAM mapped into the primary device's address space: the gather reads
    // each step's rows over the bus, and the table's device memory goes to the KV cache.
    Host,
    // Mistral 5 Nano: Host beside host or disk experts. Qwen3.5 family:
    // Host where the freed device memory goes to a KV pool that takes all free memory (automatic
    // capacity with the hybrid prefix cache), no drafter reads the table and the table is the
    // gather's alone (untied, not transcoded), on a Linux driver with the host's pinning headroom
    // left; Device otherwise. Startup resolves it.
    Auto,
};

// Where supported MoE families keep routed expert banks (see each family guide).
enum class ExpertResidency : std::uint8_t {
    // In the weight arena of each layer's stage device.
    Device,
    // In host RAM: experts the device cache lacks are copied to the GPU or computed on the CPU
    // (HybridExpertOptions).
    Host,
    // Left in the artifact's files and copied into a device cache when a pass routes to them,
    // through the OS page cache: the least host memory, at the cost of a wait for every expert a
    // pass needs that the cache does not hold.
    Disk,
};

// The fallback a Qwen4Exp FP8 model's experts run when their FP8 A8 route is not live (no
// --ada-fp8, or a card that cannot run it). A16 runs the stored row-scaled E4M3 on the A16 expert
// route: the codes widen exactly to BF16 in the fragment load and the row scale folds into the FP32
// accumulator (the integer formats' grouped_a16 structure), so the weights stay lossless and the
// slots stay the stored E4M3's size. Int8 re-quantizes them to Q8 group-32: the device slots stay
// about the size of the stored E4M3 (near-full expert-cache residency), at the cost of a lossy
// second quantization. Consulted only when the fallback triggers.
enum class AdaFp8Fallback : std::uint8_t {
    A16  = 0, // default: exact E4M3 widening on the A16 expert route, lossless
    Int8 = 1, // opt-in: lossy Q8 group-32 re-quantization
};

// Whether decode replays CUDA Graphs.
enum class CudaGraphMode : std::uint8_t {
    // Graphs, except where a device's copies queue behind one another (WDDM: Windows, WSL2) and
    // Qwen3.5 MoE, Gemma 4, Flint, DeepSeek-V4.1-Flash or Inkling 2 keep their routed experts in
    // host memory or on disk: those passes run eagerly and wait for the experts on the host.
    // Startup resolves it to On or Off (Engine::options()).
    Auto,
    // Graphs for every model and placement.
    On,
    // Eager decode.
    Off,
};

// Disk experts on Linux: whether the NVMe drive writes the experts a pass reads straight into
// device memory (peer-to-peer DMA through the kernel modules in kernel/ninfer-direct) instead of
// through host memory.
enum class ExpertDirect : std::uint8_t {
    // When the modules are loaded and a self-test read over the direct path returns the bytes a
    // normal read does; otherwise through host memory.
    Auto,
    // Always; startup fails with the reason when the direct path is unavailable.
    On,
    // Never.
    Off,
};

// Qwen3.5-core tensor parallelism: how the devices divide a full-attention layer.
enum class TensorAttention : std::uint8_t {
    // Each device holds a run of the KV heads with their cache and query heads; devices past the
    // KV-head count hold no attention.
    Heads,
    // Each device holds every KV head of every page p with p % devices == its index, projects every
    // head, attends over its own keys, and merges its query heads' partial outputs with the
    // others' before its share of the output projection.
    Positions,
};

// Expert parallelism over Gemma 4, Flint or Inkling 2 device experts: which routed experts each
// device holds. Each device holds as many of a layer's experts either way (--tensor-split).
enum class ExpertPlacement : std::uint8_t {
    // Each device a run of consecutive experts, in device order: the same for every layer.
    Contiguous,
    // Each layer's experts by how often a routing profile (--expert-profile, else the family's
    // built-in one) saw them routed: the first device holds the most routed, the next device the
    // next most routed, and so on.
    Hot,
};

// Tensor parallelism over a Qwen3.5-core model or Qwen3.8-Flash-Next: how the devices exchange
// their partial sums.
enum class TensorParallelTransport : std::uint8_t {
    // Each exchange size takes whichever of the others, with the reduce's form, was fastest when
    // the engine timed them on these devices at startup.
    Auto,
    // Through pinned host memory: the copy engines write each partial there and every device's
    // kernels read the others' copies. Works between any cards.
    Host,
    // Every device's kernels read the other devices' memory (peer access).
    PeerRead,
    // Every device writes what another device sums into that device's memory, and reads only its
    // own (peer access).
    PeerWrite,
};

// Tensor parallelism: how a prompt chunk's partial sums cross between the devices.
enum class TensorParallelPartials : std::uint8_t {
    // As the devices computed them, in FP32.
    Fp32,
    // Each device's partial rounded to BF16 first, which moves half their bytes; the sum differs
    // from the FP32 partials' by that rounding.
    Bf16,
    // Each device's partial rounded to 8-bit blocks first (32 values as one FP32 scale and 32
    // signed codes), which moves 9/32 of their bytes; the sum differs from the FP32 partials' by
    // that rounding, which is coarser than BF16's.
    Int8,
};

// Qwen3.8-Flash-Next: where the n-gram table's rows come from.
enum class NgramResidency : std::uint8_t {
    // The table's file, with a bounded cache of rows read as the hash addresses them.
    Disk,
    // RAM: the whole table is read at startup.
    Ram,
    // RAM for the rows a hot-row profile ranks most frequent, as many as the RAM budget holds,
    // read at startup; the other rows come from the file.
    RamHot,
};

// Qwen3.8-Flash-Next: how rows are read from the table's file.
enum class NgramIo : std::uint8_t {
    // Positioned reads through the OS page cache.
    Buffered,
    // Reads that bypass the page cache (O_DIRECT, FILE_FLAG_NO_BUFFERING): the table takes no
    // RAM beyond what the residency keeps, and every cache miss reaches the drive.
    Direct,
    // Copies out of a read-only mapping of the file, faulted in through the page cache.
    Mapped,
};

// DeepSeek-V4.1-Flash: the rows of a prompt step that the blocks after its last key-value source
// block run. Those decoder blocks (21-39 of the release) keep no compressed state: each reads that
// block's caches and its own ring of the last `window` positions, so only the last decoder blocks x
// (window - 1) + 1 rows before a position (2,414) decide its logits and the state kept there.
enum class PrefillTail : std::uint8_t {
    // Every row.
    Full,
    // The exact count of rows before each position whose state the Engine keeps or resumes from
    // (an anchor, a stored prefix, the prompt's end), from the step's chunk boundary at or below
    // it: the chunks keep a full run's shapes, and the output is a full run's bit for bit.
    Exact,
    // A given count of rows before each such position, from that row on; below the exact count the
    // decoder blocks' first rows see a shorter window, which changes the output.
    Rows,
};

// Inkling 2: which keys and values the three passes of its looped core keep (--loop-kv).
// transformers' recurrent_kv_cache_mode "last_loop" is LastAll.
enum class LoopKvCache : std::uint8_t {
    // Every visit keeps its own keys and values: the model's arithmetic.
    PerPass,
    // The core's full-attention layers keep only the last pass's keys and values. An earlier pass
    // reads the positions before its call from the last pass's rows and the call's positions from
    // its own, which the last pass then overwrites. Lossy, and the output depends on how the tokens
    // are split into calls.
    LastFull,
    // LastFull, and the core's sliding-window layers share the last pass's ring the same way.
    LastAll,
};

// A recurrent-depth loop adapter's LoopCD-Hidden (the artifact's `loop` component): the state the
// last pass's output is contrasted with (--loop-cd-ref).
enum class LoopCdReference : std::uint8_t {
    // The artifact's choice.
    Artifact,
    // The output of the pass before the last.
    Previous,
    // The output of the first pass.
    First,
};

// Where LoopCD contrasts the last pass with the reference (--loop-cd-mode, arXiv:2610.02185).
enum class LoopCdMode : std::uint8_t {
    // LoopCD-Hidden (Eq. 2): the last pass's output extrapolated from the reference pass's before
    // the coda, which then runs once.
    Hidden,
    // LoopCD-Logits (Eq. 3): the coda and head run a second time from the reference pass's output,
    // and the logits are extrapolated from those, z + omega (z - z_ref).
    Logits,
    // LoopCD-Logits with the adaptive weight (Eq. 4): omega times one less the top-2 probability
    // margin of softmax(z).
    Adaptive,
};

// The generated tokens a loop adapter's passes apply to (--loop-scope).
enum class LoopScope : std::uint8_t {
    // Every token.
    All,
    // The tokens of the reasoning, from <think> up to the last one before </think>. The others
    // take one pass, as the base model runs, without LoopCD. A prompt takes every pass.
    Thinking,
};

// How a Qwen3.5-core, Qwen3.8-Flash-Next or DeepSeek-V4.1 model with a loop adapter runs it: the
// adapter, passes over its core layers and LoopCD's form, weight and reference. Unset values take
// the artifact's (--loop-adapter, --loop-passes, --loop-cd-mode, --loop-cd-omega, --loop-cd-ref,
// --loop-halt-threshold, --loop-early-exit, --loop-scope).
// Inkling 2 takes the LoopCD values only: unset, it runs without LoopCD, and Artifact names its
// first pass.
struct LoopDepthOptions {
    // A loop adapter overlay (docs/looped-qwen.md): an artifact of a `loop` component, and
    // optionally an `mtp` head, that the engine attaches to the model's artifact; its components
    // replace the artifact's of the same names. Empty: the artifact's own adapter, if any.
    std::filesystem::path adapter;
    // 0: the artifact's pass count; 1 runs the base model.
    std::uint32_t passes = 0;
    // Unset: the artifact's weight with three or more passes, 0 below.
    std::optional<float> cd_omega;
    LoopCdReference cd_reference = LoopCdReference::Artifact;
    LoopCdMode cd_mode           = LoopCdMode::Hidden;
    // A DeepSeek-V4.1 adapter with a halting head: the probability from which a token keeps the
    // state of the pass it reached, in (0, 1); 0 runs every pass for every token. Unset: the
    // artifact's.
    std::optional<float> halt_threshold;
    // With that head: a decode or verification step whose every token has halted skips the passes
    // left, and their attention keeps the last pass's window rows of its tokens (--loop-early-exit).
    // Later tokens that take those passes read other rows than without it.
    bool early_exit = false;
    // A DeepSeek-V4.1 adapter: the tokens that take its passes.
    LoopScope scope = LoopScope::All;

    bool operator==(const LoopDepthOptions&) const = default;
    [[nodiscard]] bool defaulted() const noexcept {
        return adapter.empty() && passes == 0 && !cd_omega &&
               cd_reference == LoopCdReference::Artifact && cd_mode == LoopCdMode::Hidden &&
               !halt_threshold && !early_exit && scope == LoopScope::All;
    }
};

} // namespace ninfer
