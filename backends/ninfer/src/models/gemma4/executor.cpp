#include "models/gemma4/executor.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/pdl_scope.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/tensor_parallel.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/gemma4/cpu_experts.h"
#include "models/gemma4/kernels.h"
#include "models/kv_page_pool.h"
#include "models/gemma4/vision.h"
#include "models/gemma4/vision_kernels.h"
#include "models/divided_head.h"
#include "models/dspine/runtime.h"
#include "models/expert_bank_formats.h"
#include "models/weight_read_ahead.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/mtp_round.h"
#include "ninfer/ops/target_logprobs.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_expert_prefetch.h"
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/ggml_fattn.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/dense_rows.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::models::gemma4 {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

Weight matrix(const Model& model, std::initializer_list<WeightId> ids) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    if (inputs.size() == 1) { return ops::prepare_linear_weight(inputs.front()).weight; }
    if (!ops::joins(inputs)) {
        throw std::invalid_argument("gemma4: projection parts are not one stored parent");
    }
    return ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs)).weight;
}

// The matrices of `ids`: one when they are rows of one stored parent, else each on its own (a
// mixed-format GGUF stores a block's Q, K and V, or its MLP's gate and up, in different formats).
std::vector<Weight> matrices(const Model& model, std::initializer_list<WeightId> ids) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    if (inputs.size() > 1 && ops::joins(inputs)) {
        return {ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs)).weight};
    }
    std::vector<Weight> out;
    for (const auto& input : inputs) { out.push_back(ops::prepare_linear_weight(input).weight); }
    return out;
}

std::int64_t row_bytes(const Weight& w) {
    if (w.qtype == QType::BF16) { return std::int64_t(w.k) * 2; }
    const auto block = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / block.elements) * block.bytes;
}

// A context-sized cache plane: rows of `row_bytes`, `rows` of them for each owner (a sequence's
// KV heads; the prompt chunk's scratch has one owner), `position_bytes` a position. Owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as their
// owner has reached (Impl::back), so the expert cache holds the rest of the device until then.
struct KvArea {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    int rows = 0;
    std::vector<std::uint32_t> backed; // positions backed, by owner

    KvArea() = default;
    KvArea(std::size_t owners, int rows_per_owner, std::size_t row, std::size_t position,
           bool growing, int device, const KvPagePool* pool = nullptr)
        : bytes(owners * std::size_t(rows_per_owner) * row), row_bytes(row), position_bytes(position),
          rows(rows_per_owner), backed(owners, 0) {
        if (pool != nullptr) {
            // The shared KV page pool's granules, as far as each owner's grant reaches.
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else if (growing) {
            region = GrowableRegion(bytes, {.device = device});
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
};

struct LayerPlan : models::ExpertBankFormats {
    bool full    = false;
    int head_dim = 0, kv_heads = 0, qkv_rows = 0;
    std::vector<Weight> qkv; // one [Q; K (; V)] parent, or the parts of a mixed-format block
    std::vector<Weight> gate_up; // one [gate; up] parent, or gate and up of different formats
    Weight output, down;
    const float *input_norm = nullptr, *post_attention_norm = nullptr, *ffn_norm = nullptr,
                *post_ffn_norm = nullptr, *layer_scalar = nullptr, *q_norm = nullptr,
                *k_norm = nullptr;
    // MoE.
    bool moe = false;
    int delivery_layer = -1;
    const float *router = nullptr, *router_scale = nullptr, *expert_scale = nullptr,
                *pre_norm = nullptr, *post_norm = nullptr, *mlp_post_norm = nullptr;
    DeviceBuffer tables; // pointers: [E] gate, [E] up, [E] gate_up, [E] down
    bool gate_up_aligned16 = true, down_aligned16 = true;
    // Expert parallelism: rank r's tables (r > 0) in its device memory, entries of the experts it
    // holds (`tables` holds rank 0's); the other entries are null.
    std::vector<DeviceBuffer> peer_tables;
    // Expert parallelism: rank r's [E] INT32 flags of the experts it holds, on its device, and
    // their count.
    std::vector<DeviceBuffer> expert_held;
    std::vector<int> expert_held_count;
    // The F16 K/V cache: [sequences][kv heads][slots][D]. A full-attention block (K = V) keeps
    // V only, and its keys are derived from it where they are read.
    DeviceBuffer k;
    KvArea v;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0; // elements of an F16 cache (and of its staging)
    // A quantized cache (kv_format.h) in place of k and v: the key plane (sliding blocks) and the
    // value plane, codes and scales [sequences][kv heads][slots][row bytes].
    DeviceBuffer k_codes, k_scales;
    KvArea v_codes, v_scales;
    kernels::KvPlaneView kq, vq;
    // A sliding block's checkpoint of every sequence's rings (snapshot()), allocated with the cache:
    // one buffer per ring buffer above (F16: K, V; quantized: K codes, K scales, V codes, V scales).
    std::vector<DeviceBuffer> checkpoint;
    // A sliding block's rows that the decode steps of a held sequence overwrote (hold()), one
    // buffer per ring buffer: [sequences][kHoldRows][kv heads][row bytes].
    std::vector<DeviceBuffer> held;
};

// Bytes of one cache row of a plane: head_dim / 256 blocks.
std::size_t plane_row_bytes(KvPlane plane, int head_dim) {
    return std::size_t(head_dim / kKvBlockDims) *
           std::size_t(kv_code_bytes(plane.coding) + kv_scale_bytes(plane.coding));
}

// A block of the assistant: its queries attend over the caches of the target block `target`.
struct DraftLayer {
    bool full = false;
    int head_dim = 0, target = 0;
    Weight query, output, down;
    std::vector<Weight> gate_up; // as LayerPlan's
    const float *input_norm = nullptr, *post_attention_norm = nullptr, *ffn_norm = nullptr,
                *post_ffn_norm = nullptr, *layer_scalar = nullptr, *q_norm = nullptr;
};

// Keys of the decode graphs: the batch size.
struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed = false; // ran once eagerly, so every kernel is loaded before the capture
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    const TextConfig& config;
    cudaStream_t stream = nullptr;
    int hidden = 0, query_heads = 0, vocab = 0, ring = 0, global_slots = 0;
    // A prompt chunk's sliding-window attention needs the window before it and the chunk itself:
    // a ring of prefill_ring slots that every sequence's chunks share, one block at a time
    // (staging_k/v), while each sequence keeps only its last `ring` (the window) positions.
    int prefill_ring = 0;
    // The most drafts a verification takes per sequence: the drafter's or a context lookup's.
    std::uint32_t verify_drafts = 0;
    DeviceBuffer staging_k, staging_v;
    KvArea derived_keys; // a prompt chunk's full-attention keys: [kv heads][slots][D]
    // A quantized cache: the format; a prompt chunk's full-attention values in F16 (as derived_keys);
    // a decode step's F16 K and V rows before they are stored ([kv heads][kKvRows][D] each, a row
    // for each of up to ops::kMaximumDecodeRows sequences).
    KvFormat kv;
    KvArea full_values;
    DeviceBuffer kv_rows_k, kv_rows_v;
    KvArea mask_full; // a prompt chunk's full-attention mask, [rows][full_slots]
    // Beside an elastic expert cache, the full blocks' value planes (a row per sequence and KV head)
    // and the prompt chunk's scratch above grow as far as the sequences reach: the expert cache
    // gives memory back when they need it and takes it again when a sequence is reset.
    bool growing = false;
    std::vector<KvArea*> sequence_areas, chunk_areas;
    std::atomic<std::uint64_t> kv_backed{0};
    std::uint64_t kv_fixed = 0; // the caches' bytes that do not grow
    // Where the sequences' full-attention value planes cannot all reach max_context, the device bytes
    // they share (ExecutorOptions::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    static constexpr int kKvRows = ops::kMaximumDecodeRows;
    float eps = 1e-6f;
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the full blocks' value
    // planes, which give their granules back to it before it goes. It takes the place of growing
    // caches: an expert cache beside it keeps its size.
    std::unique_ptr<KvPagePool> pages;
    std::vector<LayerPlan> layers;
    bool bf16_rows = false; // a matrix or an expert bank is BF16 (q8_rows())
    // The CPU's share of missing experts; it outlives the delivery that calls it.
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    // This rank's experts over every delivered layer.
    std::uint64_t delivered_experts = 0;

    // Expert parallelism (model.expert_parallel()): every rank holds a range of each MoE block's
    // routed experts and rank 0 everything else. A MoE call's input goes to every other rank, which
    // runs its part on its own stream and workspace and sends it back (experts_parallel()).
    struct ExpertPeer {
        cudaStream_t stream = nullptr;
        std::unique_ptr<WorkspaceArena> workspace;
        DeviceBuffer grouped; // as Impl::grouped
    };

    std::vector<ExpertPeer> expert_peers; // by rank; rank 0's is unused
    DeviceBuffer grouped; // the decode kernels' state (gguf::MoeGroupedCall) on rank 0
    std::unique_ptr<ExpertParallelExchange> expert_exchange;
    DeviceBuffer expert_pack; // a call's packed input, on rank 0
    // The head and the assistant's head divided over the ranks for calls of up to
    // kMaxVectorColumns columns (divide_heads()); null keeps a head whole on rank 0.
    std::unique_ptr<models::DividedHead> divided_head, divided_draft_head;
    mutable std::mutex expert_stats_mutex;
    ExpertDeliveryStats expert_startup_stats;
    Weight head; // tied token table
    const float* final_norm = nullptr;
    DeviceBuffer inv_freq_sliding, inv_freq_full;
    // The full-attention rotations of every position, (cos, sin) [slots][rotary pairs]: the keys a
    // full block derives from its values turn by them.
    DeviceBuffer rope_full;
    // What the full-attention blocks' rotated queries are multiplied by: the square of YaRN's
    // attention factor, one without YaRN.
    float full_query_scale = 1.0f;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came from a prompt, a checkpoint or an
    // image: they hold the window before it and what the sequence wrote since (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    // Rings no wider than the window keep no position's window once a decode step writes past
    // it. A sequence that may return to a position (hold()) saves the rows its next kHoldRows
    // decode steps overwrite; hold_base is that position, kNoHold without one.
    static constexpr std::uint32_t kHoldRows = 32;
    static constexpr std::uint32_t kNoHold   = ~std::uint32_t{0};
    std::uint32_t hold_rows = 0;
    std::vector<std::uint32_t> hold_base;
    // Device staging: tokens, positions, sequences for up to max(prefill_chunk, sequences) rows.
    // d_keys: the assistant's last visible key position per row. d_blocks: a prompt chunk row's
    // media unit (-1: text), d_unit_rows: each unit's first row, for the chunk's media. A branch
    // pass's rows: d_slots, the position whose cache slot each takes; d_starts, its branch's first
    // row.
    DeviceBuffer d_tokens, d_positions, d_sequences, d_keys, d_blocks, d_unit_rows, d_slots,
        d_starts;
    // The vision tower (prompt chunks with media), and events around the last chunk's media.
    std::optional<VisionTower> vision;
    bool vision_media = false;
    cudaEvent_t media_begin = nullptr, media_end = nullptr;
    // A decode call's dense MLP runs on branch_stream beside its routed experts (experts()).
    cudaStream_t branch_stream = nullptr;
    cudaEvent_t branch_fork = nullptr, branch_done = nullptr;
    // A one-row decode call's read-ahead of each MoE block's likely experts into L2
    // (ops/moe_expert_prefetch.h): the block before writes the block's router input guessed from
    // its output (FfnCombineArgs::guess_x); on guess_stream the block's router scores it, and once
    // the block's QKV product is done its guess_budget best experts are read beside its attention.
    // 0: off (host or disk experts, expert parallelism, or an L2 that holds fewer than two).
    int guess_budget = 0;
    cudaStream_t guess_stream = nullptr;
    cudaEvent_t guess_fork = nullptr, guess_done = nullptr;
    DeviceBuffer guess_x, guess_logits, guess_ids;
    // A guess runs on guess_stream that the main stream has not joined; guess_scale: the next
    // block's router scale while block_tail writes its guess.
    bool guess_pending       = false;
    const float* guess_scale = nullptr;
    // A decode call of up to its columns() rows reads each block's weights into the L2 cache ahead
    // of the kernels that take them (models/weight_read_ahead.h). Null with host or disk experts,
    // with expert parallelism, and on a device whose L2 cache is too small for it.
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool media_timed = false;
    // The blocks run a prompt chunk (forward), not a decode or verification pass, whose routers
    // take the route bias (ExecutorOptions::expert_route_bias).
    bool prompt_pass = false;
    // Block-by-block prompt spans (forward_span): with host or disk experts, every chunk of a span
    // passes a block before any passes the next, so the block's missing experts cross the bus once
    // for the span instead of once a chunk. span_capacity: the most tokens the staging takes for
    // one (0: spans off); span_tokens: the planned span (0: off). Beside an elastic expert cache a
    // span borrows its rows from the cache (span_borrow) and gives them back after it; a fixed
    // cache leaves them in the workspace.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_capacity = 0, span_tokens = 0;
    bool span_borrow = false;
    std::unique_ptr<PinnedHostBuffer> h_staging;
    // Recorded after the staging copies: the next stage() rewrites the pinned buffer only once
    // the previous copies have read it (a prompt chunk that keeps no logits is not synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    std::unique_ptr<WorkspaceArena> workspace;
    std::size_t workspace_bytes = 0;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    // Decode graphs by row count, verification graphs (which leave the anchors alone) by 16 + rows.
    std::map<std::uint32_t, GraphEntry> graphs;

    // The assistant (options.draft_tokens > 0); `draft_bf16`: one of its matrices is BF16.
    std::vector<DraftLayer> draft_layers;
    bool draft_bf16 = false;
    Weight draft_head, pre_projection, post_projection;
    const float* draft_final_norm = nullptr;
    int draft_hidden = 0, draft_width = 0, draft_domain = 0;
    float draft_eps = 1e-6f;
    // The target's final-normed hidden state after each sequence's last fed token (BF16 [S][H]),
    // whether it follows the sequence, and the rows of the last decode or verification ([8][H]).
    DeviceBuffer anchor_hidden, row_hidden;
    std::vector<char> anchored;
    // A chain's drafts [steps][rows] (the device feeds each step the last one) and the host copy.
    DeviceBuffer d_drafts;
    std::unique_ptr<PinnedHostBuffer> h_drafts;
    // Log probabilities of the proposed tokens that can have a successor, [steps - 1][rows].
    DeviceBuffer draft_logprobs;
    std::unique_ptr<PinnedHostBuffer> host_draft_logprobs;
    // A sampled chain's configs [rows] and keys [steps][rows], and their host staging.
    DeviceBuffer d_draft_configs, d_draft_keys;
    std::unique_ptr<PinnedHostBuffer> h_draft_sampling;
    // Rows per sequence of the last verify() and each sequence's first row.
    std::vector<std::uint32_t> verify_widths;
    std::vector<int> verify_starts;
    std::map<std::uint32_t, GraphEntry> draft_graphs; // by rows << 8 | steps
    // A standalone DSpine drafter (ExecutorOptions::dspine): its ring, table and features, and the
    // FP32 rows its token embeddings pass through to be scaled as the target's are.
    std::unique_ptr<dspine::Runtime> spine;
    DeviceBuffer spine_embed;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o)
        : model(m), device(d), options(o), config(m.config()) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("gemma4 executor: invalid options");
        }
        if (device.size() != 1 && !model.expert_parallel()) {
            throw std::invalid_argument("Gemma 4 runs on one device, or divides its experts over "
                                        "several");
        }
        stream      = device.stream;
        kv          = kv_format(options.kv_cache);
        // Beside an automatic cache of host or disk experts, the full-attention caches grow with
        // their sequences and the cache is elastic (ExpertDeliveryOptions::elastic).
        const int device_id = device.rank(0).device;
        growing = !model.expert_banks().empty() && !options.expert_cache_bytes &&
                  !options.kv_page_budget_bytes && vmm::granularity(device_id) != 0;
        hidden      = int(config.hidden_size);
        query_heads = int(config.num_attention_heads);
        vocab       = int(config.vocab_size);
        eps         = config.rms_norm_eps;
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        if (!model.expert_banks().empty() && !options.dspine &&
            options.prefill_chunk > std::uint32_t(gguf::kMaxVectorColumns)) {
            span_capacity = std::uint32_t(std::min<std::uint64_t>(
                options.max_context, std::uint64_t(kSpanChunks) * options.prefill_chunk));
            if (span_capacity <= options.prefill_chunk) { span_capacity = 0; }
        }
        if (options.draft_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1 ||
            options.lookup_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1) {
            throw std::invalid_argument("gemma4 executor: at most 7 drafts a round");
        }
        if (!(options.draft_min_p >= 0.0F && options.draft_min_p <= 1.0F)) {
            throw std::invalid_argument("gemma4 executor: draft_min_p must be in [0,1]");
        }
        if (options.lookup_tokens != 0 && options.draft_tokens == 0) {
            throw std::invalid_argument("gemma4 executor: a context lookup drafts beside a drafter");
        }
        verify_drafts = std::max(options.draft_tokens, options.lookup_tokens);
        if (options.draft_tokens > 0 && !options.dspine && !model.assistant()) {
            throw std::invalid_argument("gemma4 executor: drafting needs the model's assistant");
        }
        if (options.dspine &&
            ((model.dspine() == nullptr) == (model.dflash() == nullptr) || model.assistant() ||
             options.draft_tokens == 0 || options.draft_tokens + 1 > spine_block())) {
            throw std::invalid_argument("gemma4 executor: masked-block drafting needs the model's "
                                        "DSpine or DFlash drafter alone and 1 to its block less "
                                        "one drafts a round");
        }
        // A verification writes a round's drafts past the window before keeping only some: the
        // ring holds them without overwriting a key the window still needs.
        ring         = int(round_up(config.sliding_window + verify_drafts, 256));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        positions.assign(options.sequences, 0);
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        hold_rows = options.draft_tokens == 0 &&
                            ring - int(config.sliding_window) < int(kHoldRows)
                        ? kHoldRows
                        : 0;
        hold_base.assign(options.sequences, kNoHold);
        const auto& w = model.weights();
        head          = matrix(model, {w.output_head});
        if (!ops::detail::gguf_or_bf16(head.qtype)) {
            throw std::invalid_argument("Gemma 4 runs GGUF block and BF16 matrices");
        }
        bf16_rows = head.qtype == QType::BF16;
        final_norm    = fp32(model, w.final_norm, hidden);
        // RoPE frequencies, as the reference computes them in FP32. Under YaRN the full-attention
        // blocks' proportional schedule (over the whole head, its first rotary_pairs_full pairs
        // rotated) takes YaRN's frequencies, and their queries the square of its attention factor.
        {
            std::vector<float> sliding(config.head_dim / 2), full(config.global_head_dim / 2, 0.0f);
            for (std::size_t i = 0; i < sliding.size(); ++i) {
                sliding[i] = float(1.0 / std::pow(double(config.rope_theta_sliding),
                                                  double(2 * i) / double(config.head_dim)));
            }
            if (options.rope_yarn.factor > 1.0f) {
                const ops::RopeYarnFrequencies yarn = ops::rope_yarn_frequencies(
                    int(config.global_head_dim), int(config.rotary_pairs_full),
                    config.rope_theta_full, options.rope_yarn);
                std::copy_n(yarn.inverse_frequency, config.rotary_pairs_full, full.begin());
                full_query_scale = yarn.attention_factor * yarn.attention_factor;
            } else {
                for (std::uint32_t i = 0; i < config.rotary_pairs_full; ++i) {
                    full[i] = float(1.0 / std::pow(double(config.rope_theta_full),
                                                   double(2 * i) / double(config.global_head_dim)));
                }
            }
            inv_freq_sliding = DeviceBuffer(sliding.size() * 4);
            inv_freq_sliding.copy_from_host(sliding.data(), sliding.size() * 4);
            inv_freq_full = DeviceBuffer(full.size() * 4);
            inv_freq_full.copy_from_host(full.data(), full.size() * 4);
            rope_full = DeviceBuffer(std::size_t(global_slots) * config.rotary_pairs_full * 8);
            kernels::rope_table(static_cast<const float*>(inv_freq_full.p),
                                int(config.rotary_pairs_full), global_slots,
                                static_cast<float2*>(rope_full.p), stream);
        }
        const int sequences = int(options.sequences);
        {
            // The caches are sized up front for every sequence's whole context: refuse with the
            // numbers rather than fail inside an allocation. Counted here: what grows with the
            // context or the sequences; the reserve covers the rest of the workspace, the CUDA
            // graphs (some captured while serving) and a margin. The narrower prompt chunks a card
            // without that room falls back to (gemma4_core.cpp) keep less, and their planned
            // workspace is checked against what is left once it is known (below).
            std::size_t needed = 0, staging = 0, chunk_bytes = 0;
            const bool pooled         = options.kv_page_budget_bytes != 0;
            const std::size_t granule = pooled ? vmm::granularity(device_id) : 0;
            if (pooled && granule != 0) {
                needed += options.kv_page_budget_bytes / granule * granule;
            }
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const bool full         = config.full_attention[i];
                const std::size_t slots = full ? global_slots : ring;
                const int d             = int(config.layer_head_dim(i));
                const std::size_t heads = config.layer_kv_heads(i);
                // Sliding rings also hold a checkpoint each; a full block stores V only.
                if (full) {
                    // Sequences that share their value planes' room need one whole context of
                    // them (ExecutorOptions::share_context).
                    needed += pooled ? 0
                                     : slots * heads * plane_row_bytes(kv.full, d) *
                                           std::size_t(sharing() ? 1 : sequences);
                    // A prompt chunk's derived keys, and with a quantized cache its values, in F16.
                    chunk_bytes = std::max(chunk_bytes, (kv.quantized() ? 2 : 1) * slots * heads * d * 2);
                } else {
                    needed += ((options.checkpoints ? 2 : 1) * slots + hold_rows) * heads *
                              (plane_row_bytes(kv.key, d) + plane_row_bytes(kv.value, d)) *
                              std::size_t(sequences);
                    staging = std::max(staging, std::size_t(prefill_ring) * 2 * heads * d * 2);
                }
            }
            // The prompt chunk's full-attention mask (plan_workspace()).
            needed += staging + chunk_bytes + std::size_t(options.prefill_chunk) * global_slots * 2;
            if (options.dspine) {
                needed += (model.dflash() != nullptr
                               ? dspine::Runtime::planned_bytes(model.dflash()->config,
                                                                model.dflash()->operands,
                                                                DType::FP32, spine_options())
                               : dspine::Runtime::planned_bytes(*model.dspine(), DType::FP32,
                                                                spine_options())) +
                          spine_embed_bytes();
            }
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t reserve = start_reserve();
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Gemma 4: the KV cache, checkpoints and prompt buffers of " +
                    std::to_string(sequences) + " sequence(s) of " +
                    std::to_string(options.max_context) + " tokens need " +
                    std::to_string(needed >> 20) + " MiB beside " + std::to_string(reserve >> 20) +
                    " MiB for the workspace and CUDA graphs, and " +
                    std::to_string(free_bytes >> 20) +
                    " MiB are free after the weights; lower --max-concurrency, --max-context or "
                    "--kv-page-budget");
            }
            if (pooled) {
                pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes, device_id,
                                                     options.sequences, 256);
            }
        }
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const LayerWeights& lw = w.layers[i];
            LayerPlan p;
            p.full     = config.full_attention[i];
            p.head_dim = int(config.layer_head_dim(i));
            p.kv_heads = int(config.layer_kv_heads(i));
            p.qkv = lw.attention.value
                        ? matrices(model, {lw.attention.query, lw.attention.key, *lw.attention.value})
                        : matrices(model, {lw.attention.query, lw.attention.key});
            p.qkv_rows = 0;
            for (const Weight& part : p.qkv) { p.qkv_rows += part.n; }
            p.output   = matrix(model, {lw.attention.output});
            p.gate_up  = matrices(model, {lw.mlp_gate, lw.mlp_up});
            p.down     = matrix(model, {lw.mlp_down});
            p.input_norm          = fp32(model, lw.input_norm, hidden);
            p.post_attention_norm = fp32(model, lw.post_attention_norm, hidden);
            p.ffn_norm            = fp32(model, lw.ffn_norm, hidden);
            p.post_ffn_norm       = fp32(model, lw.post_ffn_norm, hidden);
            p.layer_scalar        = fp32(model, lw.layer_scalar, 1);
            p.q_norm              = fp32(model, lw.attention.query_norm, p.head_dim);
            p.k_norm              = fp32(model, lw.attention.key_norm, p.head_dim);
            std::vector<const Weight*> block{&p.output, &p.down};
            for (const Weight& m : p.qkv) { block.push_back(&m); }
            for (const Weight& m : p.gate_up) { block.push_back(&m); }
            for (const Weight* m : block) {
                if (!ops::detail::gguf_or_bf16(m->qtype)) {
                    throw std::invalid_argument("Gemma 4 runs GGUF block and BF16 matrices");
                }
                bf16_rows = bf16_rows || m->qtype == QType::BF16;
            }
            if (lw.moe) {
                const MoeWeights& mw = *lw.moe;
                const int e = int(config.num_experts), width = int(config.moe_intermediate_size);
                p.moe           = true;
                p.router        = fp32(model, mw.router, e * hidden);
                p.router_scale  = fp32(model, mw.router_scale, hidden);
                p.expert_scale  = fp32(model, mw.expert_scale, e);
                p.pre_norm      = fp32(model, mw.pre_norm, hidden);
                p.post_norm     = fp32(model, mw.post_norm, hidden);
                p.mlp_post_norm = fp32(model, mw.mlp_post_norm, hidden);
                if (model.expert_residency() == ExpertResidency::Device) {
                    // The tables of the rank's experts `held` (ascending ids), in that order in the two banks.
                    const auto bank_tables = [&](WeightId gate_up_id, WeightId down_id,
                                                 std::span<const std::uint32_t> held) {
                        const Weight gate_up = matrix(model, {gate_up_id});
                        const Weight down    = matrix(model, {down_id});
                        if (p.gate_up_row_bytes == 0) {
                            p.set_formats(gate_up.qtype, down.qtype);
                            p.gate_up_row_bytes = row_bytes(gate_up);
                            p.down_row_bytes    = row_bytes(down);
                        } else if (gate_up.qtype != p.gate_up_format ||
                                   down.qtype != p.down_format) {
                            throw std::invalid_argument("Gemma 4: one block's experts in "
                                                        "different formats");
                        }
                        std::vector<const void*> table(4 * std::size_t(e), nullptr);
                        for (std::size_t local = 0; local < held.size(); ++local) {
                            const std::uint32_t x = held[local];
                            const auto* gu =
                                static_cast<const std::byte*>(gate_up.qdata) +
                                std::int64_t(local) * 2 * width * p.gate_up_row_bytes;
                            table[x]         = gu;
                            table[e + x]     = gu + std::int64_t(width) * p.gate_up_row_bytes;
                            table[2 * e + x] = gu;
                            table[3 * e + x] = static_cast<const std::byte*>(down.qdata) +
                                               std::int64_t(local) * hidden * p.down_row_bytes;
                        }
                        bool gate_up_aligned = true;
                        bool down_aligned    = true;
                        for (std::size_t i = 0; i < table.size(); ++i) {
                            const auto address = reinterpret_cast<std::uintptr_t>(table[i]);
                            const bool aligned = table[i] == nullptr || address % 16 == 0;
                            (i < 3 * std::size_t(e) ? gate_up_aligned : down_aligned) &=
                                aligned;
                        }
                        p.gate_up_aligned16 = p.gate_up_aligned16 && gate_up_aligned;
                        p.down_aligned16    = p.down_aligned16 && down_aligned;
                        DeviceBuffer buffer(table.size() * sizeof(void*));
                        buffer.copy_from_host(table.data(), table.size() * sizeof(void*));
                        return buffer;
                    };
                    if (!model.expert_parallel()) {
                        std::vector<std::uint32_t> all(static_cast<std::size_t>(e), 0U);
                        std::iota(all.begin(), all.end(), 0U);
                        p.tables = bank_tables(*mw.gate_up, *mw.down, all);
                    } else {
                        p.peer_tables.resize(device.size());
                        p.expert_held.resize(device.size());
                        p.expert_held_count.resize(device.size());
                        for (std::size_t r = 0; r < device.size(); ++r) {
                            const auto held = model.experts_held(i, r);
                            RankBinding bind(device, r);
                            (r == 0 ? p.tables : p.peer_tables[r]) =
                                bank_tables(mw.gate_up_shares.at(r), mw.down_shares.at(r), held);
                            std::vector<std::int32_t> flags(std::size_t(e), 0);
                            for (const std::uint32_t x : held) { flags[x] = 1; }
                            p.expert_held[r] = DeviceBuffer(flags.size() * sizeof(std::int32_t));
                            p.expert_held[r].copy_from_host(flags.data(),
                                                     flags.size() * sizeof(std::int32_t));
                            p.expert_held_count[r] = int(held.size());
                        }
                    }
                } else {
                    const auto& bank = model.expert_banks()[i];
                    p.delivery_layer = int(i);
                    p.set_formats(bank.gate_up_type, bank.down_type);
                    p.gate_up_row_bytes = bank.gate_up_row_bytes;
                    p.down_row_bytes = bank.down_row_bytes;
                }
                bf16_rows = bf16_rows || p.bf16_experts();
                if (!p.experts_supported(width, hidden, options.nvfp4_a4)) {
                    throw std::invalid_argument(
                        "Gemma 4: no integer expert kernel for these expert formats");
                }
            }
            p.slots       = p.full ? global_slots : ring;
            p.ring        = p.full ? 0 : ring;
            p.head_stride = std::int64_t(p.slots) * p.head_dim;
            p.seq_stride  = p.head_stride * p.kv_heads;
            if (!kv.quantized()) {
                const std::size_t bytes = std::size_t(p.seq_stride) * sequences * sizeof(__half);
                if (!p.full) {
                    p.k = DeviceBuffer(bytes);
                    p.k.fill(0);
                    kv_bytes += bytes;
                }
                p.v = KvArea(std::size_t(sequences), p.kv_heads, std::size_t(p.head_stride) * sizeof(__half),
                             std::size_t(p.head_dim) * sizeof(__half), growing && p.full, device_id,
                             p.full ? pages.get() : nullptr);
                kv_bytes += bytes;
            } else {
                const auto plane = [&](KvPlane format, auto& codes, auto& scales) {
                    kernels::KvPlaneView view;
                    view.coding     = format.coding;
                    view.rotated    = format.rotated;
                    view.blocks     = p.head_dim / kKvBlockDims;
                    view.code_row   = std::int64_t(view.blocks) * kv_code_bytes(format.coding);
                    view.scale_row  = std::int64_t(view.blocks) * kv_scale_bytes(format.coding);
                    view.code_head  = view.code_row * p.slots;
                    view.scale_head = view.scale_row * p.slots;
                    view.code_seq   = view.code_head * p.kv_heads;
                    view.scale_seq  = view.scale_head * p.kv_heads;
                    if constexpr (std::is_same_v<std::decay_t<decltype(codes)>, KvArea>) {
                        const bool grows = growing && p.full;
                        const KvPagePool* pooled = p.full ? pages.get() : nullptr;
                        codes  = KvArea(std::size_t(sequences), p.kv_heads, std::size_t(view.code_head),
                                        std::size_t(view.code_row), grows, device_id, pooled);
                        scales = KvArea(std::size_t(sequences), p.kv_heads, std::size_t(view.scale_head),
                                        std::size_t(view.scale_row), grows, device_id, pooled);
                    } else {
                        codes  = DeviceBuffer(std::size_t(view.code_seq) * sequences);
                        scales = DeviceBuffer(std::size_t(view.scale_seq) * sequences);
                        codes.fill(0);
                        scales.fill(0);
                    }
                    view.codes  = static_cast<std::uint8_t*>(codes.p);
                    view.scales = static_cast<std::uint8_t*>(scales.p);
                    kv_bytes += codes.bytes + scales.bytes;
                    return view;
                };
                if (!p.full) { p.kq = plane(kv.key, p.k_codes, p.k_scales); }
                p.vq = plane(p.full ? kv.full : kv.value, p.v_codes, p.v_scales);
            }
            if (!p.full && options.checkpoints) {
                // Sized up front with the cache, so a configuration that cannot hold them is refused
                // at startup instead of failing a request's first checkpoint.
                for (const auto& [ring, bytes] : ring_buffers(p, 0)) {
                    (void)ring;
                    p.checkpoint.emplace_back(bytes * sequences);
                    kv_bytes += bytes * sequences;
                }
            }
            if (!p.full && hold_rows != 0) {
                for (const auto& [start, bytes] : ring_buffers(p, 0)) {
                    (void)start;
                    const std::size_t rows = bytes / std::size_t(p.ring) * hold_rows * sequences;
                    if (rows != 0) {
                        p.held.emplace_back(rows);
                    } else {
                        p.held.emplace_back();
                    }
                    kv_bytes += rows;
                }
            }
            layers.push_back(std::move(p));
        }
        {
            std::size_t staging = 0;
            for (const LayerPlan& p : layers) {
                if (!p.full) {
                    staging = std::max(staging, std::size_t(prefill_ring) * p.kv_heads *
                                                    p.head_dim * sizeof(__half));
                }
            }
            // A prompt chunk's full-attention keys, derived from one sequence's values. Zeroed (or
            // zeroed as they are backed): the slots past a chunk are masked, and a masked score must
            // stay finite.
            const LayerPlan* full = nullptr;
            for (const LayerPlan& p : layers) {
                if (!p.full) { continue; }
                if (full != nullptr && (p.kv_heads != full->kv_heads || p.head_dim != full->head_dim)) {
                    throw std::invalid_argument("Gemma 4: full-attention blocks of different shapes");
                }
                full = &p;
            }
            if (full != nullptr) {
                const std::size_t row = std::size_t(full->head_stride) * sizeof(__half);
                const std::size_t position = std::size_t(full->head_dim) * sizeof(__half);
                derived_keys = KvArea(1, full->kv_heads, row, position, growing, device_id);
                kv_bytes += derived_keys.bytes;
                if (kv.quantized()) {
                    full_values = KvArea(1, full->kv_heads, row, position, growing, device_id);
                    kv_bytes += full_values.bytes;
                }
            }
            mask_full = KvArea(1, 1, std::size_t(options.prefill_chunk) * global_slots * 2,
                               std::size_t(options.prefill_chunk) * 2, growing, device_id);
            if (kv.quantized()) {
                // A decode step's rows: at most 8 (a batch or a verification) of every block.
                std::size_t row_bytes = 0;
                for (const LayerPlan& p : layers) {
                    row_bytes = std::max(row_bytes, std::size_t(p.kv_heads) * p.head_dim * 2);
                }
                kv_rows_k = DeviceBuffer(row_bytes * kKvRows);
                kv_rows_v = DeviceBuffer(row_bytes * kKvRows);
                kv_bytes += 2 * row_bytes * kKvRows;
            }
            if (staging != 0) {
                staging_k = DeviceBuffer(staging);
                staging_v = DeviceBuffer(staging);
                staging_k.fill(0);
                staging_v.fill(0);
                kv_bytes += 2 * staging;
            }
        }
        const int sms = device.multiprocessor_count();
        // Upper bounds: a step uses as many as its keys fill (a tile each), so the sliding
        // window's 1024 keys take 16 and a long full-attention context fills one wave of the
        // eight-warp kernel (two blocks per SM).
        decode_splits_full    = std::clamp(2 * sms / std::max(1, int(config.num_global_key_value_heads)), 1, 128);
        decode_splits_sliding = 16;
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        d_keys      = DeviceBuffer(rows * 4);
        d_blocks    = DeviceBuffer(rows * 4);
        d_unit_rows = DeviceBuffer(rows * 4);
        d_slots                = DeviceBuffer(rows * 4);
        d_starts               = DeviceBuffer(rows * 4);
        if (config.num_experts > 0) { grouped = grouped_state(); }
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        CUDA_CHECK(cudaStreamCreateWithFlags(&branch_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&branch_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&branch_done, cudaEventDisableTiming));
        if (options.vision_max_patches > 0) {
            if (!model.vision_config()) {
                throw std::invalid_argument("gemma4 executor: media needs the model's vision tower");
            }
            vision_media = true;
            CUDA_CHECK(cudaEventCreate(&media_begin));
            CUDA_CHECK(cudaEventCreate(&media_end));
            if (model.vision_placement() == VisionPlacement::Device ||
                model.vision_placement() == VisionPlacement::Pinned) {
                // One batch holds the largest unit, or as many smaller ones (video frames).
                vision.emplace(model, options.vision_max_patches);
            }
        }
        if (drafting()) { plan_assistant(); }
        staged      = std::make_unique<CudaCompletionEvent>(device);
        logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2);
        for (LayerPlan& p : layers) {
            if (!p.full) { continue; }
            if (kv.quantized()) {
                sequence_areas.push_back(&p.v_codes);
                sequence_areas.push_back(&p.v_scales);
            } else {
                sequence_areas.push_back(&p.v);
            }
        }
        for (KvArea* area : {&derived_keys, &full_values, &mask_full}) {
            if (area->bytes != 0) { chunk_areas.push_back(area); }
        }
        kv_fixed = kv_bytes;
        if (growing) {
            for (KvArea* area : sequence_areas) { kv_fixed -= area->bytes; }
            kv_fixed -= derived_keys.bytes + full_values.bytes;
        }
        if (pages) {
            // Each sequence's rows of every full block's value planes, now that they hold their
            // places.
            for (KvArea* area : sequence_areas) {
                kv_fixed -= area->bytes;
                for (std::uint32_t o = 0; o < options.sequences; ++o) {
                    pages->add(o, area->region, std::size_t(o) * area->rows * area->row_bytes,
                               std::uint32_t(area->rows), area->row_bytes, area->position_bytes,
                               std::uint32_t(area->row_bytes / area->position_bytes));
                }
            }
            pages->require_sequence("Gemma 4");
            kv_fixed += std::uint64_t(pages->pages()) * pages->page_bytes();
            kv_bytes = kv_fixed;
        }
        kv_backed = kv_fixed;
        span_tokens     = plan_span();
        span_borrow     = growing && span_tokens != 0;
        workspace_bytes = plan_workspace() +
                          (span_tokens != 0 && !span_borrow ? span_buffers(span_tokens) : 0);
        {
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (options.prefill_chunk < kFullChunk &&
                workspace_bytes + launch_reserve() + growable() > free_bytes) {
                // The destructor does not run for a constructor that throws.
                if (media_begin != nullptr) { cudaEventDestroy(media_begin); }
                if (media_end != nullptr) { cudaEventDestroy(media_end); }
                throw InsufficientMemory(
                    "Gemma 4: the workspace of " + std::to_string(workspace_bytes >> 20) +
                    " MiB, " + std::to_string(growable() >> 20) +
                    " MiB for the growing caches and " + std::to_string(launch_reserve() >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading need more than the " +
                    std::to_string(free_bytes >> 20) +
                    " MiB free after the caches; lower --max-concurrency or --max-context");
            }
        }
        workspace = std::make_unique<WorkspaceArena>(workspace_bytes);
        if (options.dspine) { make_spine(); }
        allocate_expert_peers();
        plan_guess();
        plan_ahead();
        if (!model.expert_banks().empty()) {
            std::vector<ExpertDeliveryLayer> sources;
            for (const auto& bank : model.expert_banks()) { sources.push_back(bank.delivery); }
            // One whole-layer bank at least (the transport adds a second where memory allows).
            const auto bank     = expert_bank_bytes();
            const auto metadata = delivery_metadata();
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const auto cache = options.expert_cache_bytes.value_or(0);
            // The caches that grow later need their memory too: the elastic cache gives it back.
            // Where the sequences' value planes cannot all reach max_context, they share the room
            // there is beside the headroom, the prompt chunk's areas and a span's borrowed rows,
            // when it holds one sequence's whole context: the Engine core admits a request when the
            // rows of its prompt and output fit beside the running requests'
            // (runtime/engine/shared_context.h).
            if (bank + metadata + cache + unbacked() + launch_reserve() > free) {
                const std::uint64_t kept = bank + metadata + cache + launch_reserve() +
                                           kKvHeadroom + chunk_unbacked() +
                                           (span_borrow ? span_buffers(span_tokens) : 0);
                if (sharing() && free > kept &&
                    context_bytes(std::uint32_t(global_slots)) <= free - kept) {
                    shared   = free - kept;
                    kv_bytes = kv_fixed + derived_keys.bytes + full_values.bytes + shared;
                } else {
                    throw InsufficientMemory("Gemma 4: expert delivery needs " +
                        std::to_string((bank + metadata + cache) >> 20) + " MiB beside " +
                        std::to_string(growable() >> 20) + " MiB for the growing caches and " +
                        std::to_string(launch_reserve() >> 20) +
                        " MiB kept free for CUDA graphs and kernel loading after workspace "
                        "allocation; lower --max-concurrency or --max-context");
                }
            }
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * config.top_k_experts;
            transport.top_k         = config.top_k_experts;
            transport.cache_bytes = options.expert_cache_bytes;
            // A growing cache's next positions come from the headroom before the expert cache
            // has to give memory back.
            transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
            transport.elastic = growing;
            transport.disk            = options.expert_disk;
            transport.map             = options.expert_map;
            transport.device_waits    = options.cuda_graphs;
            const float dma_share = options.expert_dma_share.value_or(0.0F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument("Gemma 4: the DMA share must be 0..1 and CPU threads 0..256");
            }
            std::vector<CpuExpertLayer> cpu_layers;
            bool computes = false;
            for (const auto& bank : model.expert_banks()) {
                cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                      std::int64_t(bank.gate_up_row_bytes),
                                      std::int64_t(bank.down_row_bytes)});
                computes = computes || CpuExperts::computes(cpu_layers.back(), hidden,
                                                            int(config.moe_intermediate_size));
            }
            if (computes && options.expert_dma_share.value_or(0.0F) < 1) {
                cpu_experts = std::make_unique<CpuExperts>(std::move(cpu_layers), hidden,
                    int(config.moe_intermediate_size), int(config.top_k_experts));
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = cpu_experts->input_bytes();
                transport.cpu.product_bytes = cpu_experts->product_bytes();
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = options.expert_cpu_threads;
            }
            for (const auto& source : sources) { delivered_experts += source.experts.size(); }
            transport.residents = expert_residents(model.storage_stats().device_bytes(0));
            delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                        std::move(sources), transport);
            // Aliases 0 to 2 (gate, up, gate_up) point into the gate/up blob, 3 into the down blob.
            for (auto& p : layers) {
                if (p.delivery_layer < 0) { continue; }
                const auto l       = std::size_t(p.delivery_layer);
                const auto aligned = [&](std::size_t alias) {
                    return delivery->alias_aligned(l, alias, 16);
                };
                p.gate_up_aligned16 = aligned(0) && aligned(1) && aligned(2);
                p.down_aligned16    = aligned(3);
            }
        }
    }

    // The startup check's room for the workspace and the CUDA graphs: 1.5 GiB at the full
    // 2048-token chunk (measured to leave 0.35-0.46 GiB for the graphs captured while serving
    // eight sequences); a narrower chunk keeps the least its workspace takes and then checks the
    // planned workspace with launch_reserve() beside it.
    static constexpr std::uint32_t kFullChunk  = 2048;
    static constexpr std::size_t kGraphReserve = std::size_t(320) << 20;
    // Without graphs the device still keeps room for the kernels CUDA loads at their first
    // launch (lazy module loading): a prompt or reply reaches kernels that startup never
    // launched, and with every byte given to the expert cache that load fails ("out of memory").
    // Inkling 2's first 2048-token prompt loaded 72 MiB of them on an RTX 5070 (sm_120a).
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;

    // What the device keeps free beside the planned memory: the CUDA graphs' reserve where this run
    // captures them (graphs are off for --no-cuda-graph), else the kernels' reserve.
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    static constexpr std::size_t kKvHeadroom   = std::size_t(256) << 20;

    // ---- Growing caches -------------------------------------------------------------------------

    // Device bytes the growing caches may still take.
    [[nodiscard]] std::size_t unbacked() const {
        std::size_t bytes = 0;
        for (const auto* list : {&sequence_areas, &chunk_areas}) {
            for (const KvArea* area : *list) {
                if (area->region) { bytes += area->region.bytes() - area->region.mapped_bytes(); }
            }
        }
        return bytes;
    }

    // Beside an elastic expert cache, whether the sequences may share their value planes' room
    // (ExecutorOptions::share_context).
    [[nodiscard]] bool sharing() const {
        return growing && options.share_context && options.sequences > 1;
    }

    // Device bytes the prompt chunk's growing areas may still take.
    [[nodiscard]] std::size_t chunk_unbacked() const {
        std::size_t bytes = 0;
        for (const KvArea* area : chunk_areas) {
            if (area->region) { bytes += area->region.bytes() - area->region.mapped_bytes(); }
        }
        return bytes;
    }

    // Device bytes the growing caches may still take beside the expert cache: all of them, or where
    // the sequences share their room, the chunk's areas and one sequence's whole context.
    [[nodiscard]] std::size_t growable() const {
        if (!sharing()) { return unbacked(); }
        return std::min<std::size_t>(unbacked(),
                                     chunk_unbacked() + context_bytes(std::uint32_t(global_slots)));
    }

    // The device bytes a sequence's value planes take backed to `positions`, to the 256-position
    // tile that holds them as back() maps them (all global_slots at most): the granules its rows reach, each once, for the
    // sequence whose rows reach the most.
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const {
        if (!growing || positions == 0) { return 0; }
        const auto tile =
            std::min<std::uint32_t>(std::uint32_t(global_slots), std::uint32_t(round_up(positions, 256)));
        std::uint64_t most = 0;
        for (std::uint32_t o = 0; o < options.sequences; ++o) {
            std::uint64_t bytes = 0;
            for (const KvArea* area : sequence_areas) { bytes += reach(*area, o, tile); }
            most = std::max(most, bytes);
        }
        return most;
    }

    // The granules of `a` that `owner`'s rows reach up to `positions`, as bytes.
    [[nodiscard]] static std::uint64_t reach(const KvArea& a, std::size_t owner,
                                             std::uint32_t positions) {
        if (!a.region) { return 0; }
        const std::size_t g = a.region.granule(), n = std::size_t(positions) * a.position_bytes;
        std::uint64_t granules = 0;
        std::size_t next       = 0; // the first granule not counted yet
        for (int r = 0; r < a.rows; ++r) {
            const std::size_t lo = (owner * a.rows + r) * a.row_bytes;
            const std::size_t first = std::max(lo / g, next), last = (lo + n + g - 1) / g;
            if (last > first) {
                granules += last - first;
                next = last;
            }
        }
        return granules * g;
    }

    // One position of one sequence in every full block's value planes.
    [[nodiscard]] std::uint64_t context_position_bytes() const {
        std::uint64_t bytes = 0;
        for (const KvArea* area : sequence_areas) {
            bytes += std::uint64_t(area->rows) * area->position_bytes;
        }
        return bytes;
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        for (const KvArea* area : sequence_areas) { bytes += area->region.mapped_bytes(); }
        for (const KvArea* area : {&derived_keys, &full_values}) {
            if (area->region) { bytes += area->region.mapped_bytes(); }
        }
        kv_backed.store(bytes, std::memory_order_relaxed);
    }

    // A growing area's rows of `owner` up to `positions`: the bytes still to back, and backing them
    // (each newly backed granule zeroed on the stream). False when the device has no room.
    [[nodiscard]] std::size_t missing(const KvArea& a, std::size_t owner, std::uint32_t positions) const {
        if (!a.region || positions <= a.backed[owner]) { return 0; }
        std::size_t bytes = 0;
        for (int r = 0; r < a.rows; ++r) {
            bytes += a.region.unmapped_bytes((owner * a.rows + r) * a.row_bytes,
                                             std::size_t(positions) * a.position_bytes);
        }
        return bytes;
    }
    [[nodiscard]] bool extend(KvArea& a, std::size_t owner, std::uint32_t positions) {
        if (!a.region || positions <= a.backed[owner]) { return true; }
        for (int r = 0; r < a.rows; ++r) {
            if (!a.region.map((owner * a.rows + r) * a.row_bytes,
                              std::size_t(positions) * a.position_bytes, stream)) {
                return false;
            }
        }
        a.backed[owner] = positions;
        return true;
    }

    // Unbacks `owner`'s rows past `positions`, except granules another row still reaches into.
    // The stream has finished with them.
    void trim(KvArea& a, std::size_t owner, std::uint32_t positions) {
        if (!a.region || a.backed[owner] <= positions) { return; }
        const std::size_t g   = a.region.granule();
        const std::uint32_t was = a.backed[owner];
        a.backed[owner]       = positions;
        const auto reached = [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = 0; o < a.backed.size(); ++o) {
                for (int r = 0; r < a.rows; ++r) {
                    const std::size_t row = (o * a.rows + r) * a.row_bytes;
                    if (row < hi && lo < row + std::size_t(a.backed[o]) * a.position_bytes) { return true; }
                }
            }
            return false;
        };
        for (int r = 0; r < a.rows; ++r) {
            const std::size_t row = (owner * a.rows + r) * a.row_bytes;
            const std::size_t hi  = row + std::size_t(was) * a.position_bytes;
            for (std::size_t at = (row + std::size_t(positions) * a.position_bytes) / g * g; at < hi; at += g) {
                if (!reached(at, at + g)) { a.region.unmap(at, g); }
            }
        }
    }

    // Before a call that writes or reads `sequence`'s positions below `end`: its full-attention
    // rows (and with `chunk`, the prompt chunk's scratch) are backed up to the 256-slot tile that
    // holds `end`, the expert cache giving memory back when the device keeps less than
    // launch_reserve() beside them. Outside capture.
    void back(std::uint32_t sequence, std::uint32_t end, bool chunk) {
        if (pages) {
            if (!pages->reserve(sequence, end, stream)) {
                throw InsufficientMemory("Gemma 4: the KV page pool has no pages left for " +
                                         std::to_string(end) + " positions of sequence " +
                                         std::to_string(sequence) + "; raise --kv-page-budget");
            }
            return;
        }
        if (!growing) { return; }
        const auto positions = std::uint32_t(round_up(end, 256));
        std::size_t need = 0;
        for (const KvArea* area : sequence_areas) { need += missing(*area, sequence, positions); }
        if (chunk) {
            for (const KvArea* area : chunk_areas) { need += missing(*area, 0, positions); }
        }
        const auto apply = [&] {
            bool ok = true;
            for (KvArea* area : sequence_areas) { ok = ok && extend(*area, sequence, positions); }
            if (chunk) {
                for (KvArea* area : chunk_areas) { ok = ok && extend(*area, 0, positions); }
            }
            return ok;
        };
        if (need == 0) {
            (void)apply();
            return;
        }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < need + launch_reserve()) {
            delivery->shrink_cache(need + launch_reserve() - free);
        }
        while (!apply()) {
            if (delivery->shrink_cache(std::max(need, std::size_t(64) << 20)) == 0) {
                count_backed();
                throw InsufficientMemory("Gemma 4: no device memory left to grow the KV cache to " +
                                         std::to_string(positions) + " positions");
            }
        }
        count_backed();
    }

    // A reset sequence's rows go back to the device, the prompt scratch to what the longest
    // remaining sequence reaches, and the expert cache takes what is free beyond its headroom.
    void release(std::uint32_t sequence) {
        if (pages) {
            trim_pages(sequence, 0);
            return;
        }
        if (!growing || sequence_areas.empty() || sequence_areas.front()->backed[sequence] == 0) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (KvArea* area : sequence_areas) { trim(*area, sequence, 0); }
        std::uint32_t longest = 0;
        for (const std::uint32_t backed : sequence_areas.front()->backed) { longest = std::max(longest, backed); }
        for (KvArea* area : chunk_areas) { trim(*area, 0, longest); }
        count_backed();
        delivery->grow_cache();
    }

    // The pages of `sequence` past `tokens` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
    }

    // One whole-layer bank of host or disk experts: each expert's blobs at their largest sizes.
    [[nodiscard]] std::uint64_t expert_bank_bytes() const {
        std::vector<std::uint64_t> sizes;
        for (const auto& bank : model.expert_banks()) {
            for (const auto& expert : bank.delivery.experts) {
                sizes.resize(std::max(sizes.size(), expert.size()), 0);
                for (std::size_t b = 0; b < expert.size(); ++b) {
                    sizes[b] = std::max(sizes[b], std::uint64_t(round_up(
                        expert[b].bytes + expert[b].zero_tail, kAlign)));
                }
            }
        }
        std::uint64_t slot = 0;
        for (const auto bytes : sizes) { slot += bytes; }
        return slot * config.num_experts;
    }

    // The delivery's routing metadata: a prompt chunk's pairs and every layer's pointer tables.
    [[nodiscard]] std::uint64_t delivery_metadata() const {
        return std::uint64_t(options.prefill_chunk) * config.top_k_experts * 8 +
               std::uint64_t(config.num_hidden_layers) * config.num_experts * 4 * sizeof(void*) +
               config.num_experts * 4;
    }

    // Rows the staging buffers hold: a prompt step's tokens (a span's) or one row per sequence.
    [[nodiscard]] std::size_t staging_rows() const {
        return std::max<std::size_t>({options.prefill_chunk, span_capacity, options.sequences});
    }

    // A span of `n` tokens' residual rows (FP32) and normalized inputs (BF16), as forward_span
    // allocates them.
    [[nodiscard]] std::size_t span_buffers(std::size_t n) const {
        return round_up(n * std::size_t(hidden) * 4, kAlign) +
               round_up(n * std::size_t(hidden) * 2, kAlign);
    }

    // The bytes a cache needs to hold every routed expert, each layer's in slots of its own
    // largest expert's room.
    [[nodiscard]] std::uint64_t all_expert_bytes() const {
        std::uint64_t all = 0;
        for (const auto& bank : model.expert_banks()) {
            std::vector<std::uint64_t> sizes;
            for (const auto& expert : bank.delivery.experts) {
                sizes.resize(std::max(sizes.size(), expert.size()), 0);
                for (std::size_t b = 0; b < expert.size(); ++b) {
                    sizes[b] = std::max(sizes[b], std::uint64_t(round_up(
                        expert[b].bytes + expert[b].zero_tail, kAlign)));
                }
            }
            std::uint64_t slot = 0;
            for (const auto bytes : sizes) { slot += bytes; }
            all += slot * bank.delivery.experts.size();
        }
        return all;
    }

    // The tokens of a prompt span (0: spans off): with host or disk experts, the most chunks
    // (kSpanChunks, 4 or 2, within max_context) whose rows fit the device: beside an automatic
    // cache, which lends them, at most an eighth of the memory the cache would get and the two
    // whole-layer banks together, so the cache keeps most of its slots while a span runs; beside
    // a fixed cache, half the memory left. None when the cache would hold every expert, or when
    // the span's other chunks would copy no more than its rows displace from an automatic cache.
    [[nodiscard]] std::uint32_t plan_span() const {
        if (span_capacity == 0) { return 0; }
        const std::uint64_t bank = expert_bank_bytes();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = plan_workspace() + launch_reserve() + growable() +
                                    (growing ? kKvHeadroom : 0) + delivery_metadata() +
                                    options.expert_cache_bytes.value_or(0);
        if (free <= fixed + 2 * bank) { return 0; }
        const std::uint64_t room = free - fixed - 2 * bank;
        // A chunk routes to nearly every expert of every layer, so it copies or reads about what
        // the cache lacks of them. Beside a cache that holds them all a span saves nothing and
        // costs its rows; beside an automatic cache its rows displace as many bytes of experts,
        // which the span then copies once, so it pays only where its other chunks would copy more.
        const std::uint64_t all   = all_expert_bytes();
        const std::uint64_t cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return 0; }
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const auto tokens = std::uint32_t(std::min<std::uint64_t>(
                span_capacity, std::uint64_t(chunks) * options.prefill_chunk));
            if (tokens <= options.prefill_chunk) { continue; }
            const std::uint64_t extra = span_buffers(tokens);
            const std::uint64_t displaced = options.expert_cache_bytes ? 0 : extra;
            const std::uint64_t others =
                (tokens + options.prefill_chunk - 1) / options.prefill_chunk - 1;
            const bool fits = options.expert_cache_bytes ? 2 * extra <= room
                                                         : 8 * extra <= room + 2 * bank;
            if (extra <= room && fits && others * (all - cache) > displaced) {
                return tokens;
            }
        }
        return 0;
    }

    // Beside an elastic expert cache, before a span of `n` tokens: its span_buffers, the cache
    // giving memory back when the device keeps less than them and launch_reserve(). Empty when the
    // cache has no more to give. Outside capture.
    DeviceBuffer borrow_span(std::uint32_t n) {
        const std::size_t bytes = span_buffers(n), need = bytes + launch_reserve();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        while (free < need) {
            if (delivery->shrink_cache(std::max(need - free, std::size_t(64) << 20)) == 0) { return {}; }
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
        }
        try {
            return DeviceBuffer(bytes);
        } catch (const std::runtime_error&) {
            (void)cudaGetLastError(); // the failed allocation's error
            return {};
        }
    }

    // After the span: its rows back to the expert cache, once the span's work is done.
    void give_back(DeviceBuffer& borrowed) {
        if (!borrowed.p) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        borrowed = DeviceBuffer();
        delivery->grow_cache();
    }

    std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

    ~Impl() {
        if (delivery || growing) { ninfer::wait_for_stream(stream); }
        if (media_begin != nullptr) { cudaEventDestroy(media_begin); }
        if (media_end != nullptr) { cudaEventDestroy(media_end); }
        if (branch_stream != nullptr) {
            ninfer::wait_for_stream(branch_stream);
            cudaStreamDestroy(branch_stream);
            cudaEventDestroy(branch_fork);
            cudaEventDestroy(branch_done);
        }
        if (guess_stream != nullptr) {
            ninfer::wait_for_stream(guess_stream);
            cudaStreamDestroy(guess_stream);
            cudaEventDestroy(guess_fork);
            cudaEventDestroy(guess_done);
        }
        for (std::size_t r = 1; r < expert_peers.size(); ++r) {
            if (expert_peers[r].stream == nullptr) { continue; }
            RankBinding bind(device, r);
            ninfer::wait_for_stream(expert_peers[r].stream);
            expert_peers[r].workspace.reset();
            cudaStreamDestroy(expert_peers[r].stream);
        }
        divided_head.reset();
        divided_draft_head.reset();
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void plan_assistant() {
        const AssistantConfig& ac = *model.assistant_config();
        const AssistantWeights& aw = *model.assistant();
        draft_hidden     = int(ac.hidden_size);
        draft_width      = int(ac.intermediate_size);
        draft_eps        = ac.rms_norm_eps;
        draft_domain     = int(model.resources().public_token_count);
        draft_head       = matrix(model, {aw.output_head});
        pre_projection   = matrix(model, {aw.pre_projection});
        post_projection  = matrix(model, {aw.post_projection});
        draft_final_norm = fp32(model, aw.final_norm, draft_hidden);
        // The target's last block of each kind holds the keys the assistant reads.
        int last_full = -1, last_sliding = -1;
        for (int i = 0; i < int(layers.size()); ++i) { (layers[i].full ? last_full : last_sliding) = i; }
        for (std::size_t i = 0; i < aw.layers.size(); ++i) {
            const AssistantLayerWeights& lw = aw.layers[i];
            DraftLayer d;
            d.full     = ac.full_attention[i];
            d.head_dim = int(d.full ? config.global_head_dim : config.head_dim);
            d.target   = d.full ? last_full : last_sliding;
            d.query    = matrix(model, {lw.query});
            d.output   = matrix(model, {lw.output});
            d.gate_up  = matrices(model, {lw.mlp_gate, lw.mlp_up});
            d.down     = matrix(model, {lw.mlp_down});
            d.input_norm          = fp32(model, lw.input_norm, draft_hidden);
            d.post_attention_norm = fp32(model, lw.post_attention_norm, draft_hidden);
            d.ffn_norm            = fp32(model, lw.ffn_norm, draft_hidden);
            d.post_ffn_norm       = fp32(model, lw.post_ffn_norm, draft_hidden);
            d.layer_scalar        = fp32(model, lw.layer_scalar, 1);
            d.q_norm              = fp32(model, lw.query_norm, d.head_dim);
            std::vector<const Weight*> block{&d.query, &d.output, &d.down};
            for (const Weight& m : d.gate_up) { block.push_back(&m); }
            for (const Weight* m : block) {
                if (!ops::detail::gguf_or_bf16(m->qtype)) {
                    throw std::invalid_argument(
                        "the Gemma 4 assistant runs GGUF block and BF16 matrices");
                }
                draft_bf16 = draft_bf16 || m->qtype == QType::BF16;
            }
            draft_layers.push_back(std::move(d));
        }
        for (const Weight* m : {&draft_head, &pre_projection, &post_projection}) {
            if (!ops::detail::gguf_or_bf16(m->qtype)) {
                throw std::invalid_argument(
                    "the Gemma 4 assistant runs GGUF block and BF16 matrices");
            }
            draft_bf16 = draft_bf16 || m->qtype == QType::BF16;
        }
        anchor_hidden = DeviceBuffer(std::size_t(options.sequences) * hidden * 2);
        row_hidden    = DeviceBuffer(std::size_t(gguf::kMaxVectorColumns) * hidden * 2);
        anchored.assign(options.sequences, 0);
        d_drafts = DeviceBuffer(std::size_t(options.draft_tokens) * gguf::kMaxVectorColumns * 4);
        h_drafts = std::make_unique<PinnedHostBuffer>(std::size_t(options.draft_tokens) *
                                                      gguf::kMaxVectorColumns * 4);
        if (options.draft_min_p > 0 && options.draft_tokens > 1) {
            const std::size_t bytes =
                (options.draft_tokens - 1) * gguf::kMaxVectorColumns * sizeof(float);
            draft_logprobs      = DeviceBuffer(bytes);
            host_draft_logprobs = std::make_unique<PinnedHostBuffer>(bytes);
        }
        if (options.sampled_drafts) {
            const std::size_t config_bytes =
                gguf::kMaxVectorColumns * sizeof(ops::SamplingConfig);
            const std::size_t key_bytes =
                std::size_t(options.draft_tokens) * gguf::kMaxVectorColumns * 4;
            d_draft_configs  = DeviceBuffer(config_bytes);
            d_draft_keys     = DeviceBuffer(key_bytes);
            h_draft_sampling = std::make_unique<PinnedHostBuffer>(config_bytes + key_bytes);
        }
    }

    // ---- A DSpine drafter ----------------------------------------------------------------------

    // Its state: a lane per sequence and one per checkpoint; the taps of a prompt chunk's last
    // window of rows (with several sequences, of every row of a pass of their pieces) or of a
    // decode or verification call's rows; and proposals for up to eight sequences at once, which a
    // decode step of more rows commits eight at a time.
    static constexpr std::uint32_t kSpineRows = 8;
    // The drafter's trained block.
    [[nodiscard]] std::uint32_t spine_block() const {
        if (model.dflash() != nullptr) { return model.dflash()->config.block_size; }
        return model.dspine() != nullptr ? model.dspine()->config().block_size : 0;
    }

    // The widest ring the drafter reads: a DSpine drafter's ring capacity, or a DFlash drafter's
    // full window (its sliding window without full-attention layers).
    [[nodiscard]] std::uint32_t spine_window() const {
        if (model.dflash() != nullptr) {
            const dflash::Config& c = model.dflash()->config;
            return c.has_full_attention()
                       ? std::max(c.sliding_window,
                                  dflash::full_window(c, options.max_context,
                                                      options.draft_tokens + 1))
                       : c.sliding_window;
        }
        return dspine::ring_capacity(model.dspine()->config(), options.max_context);
    }

    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const std::uint32_t window = spine_window();
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk : std::min(options.prefill_chunk, window),
            std::uint32_t(gguf::kMaxVectorColumns));
        const ops::detail::GgufShape shape{head.qtype, head.n, head.k};
        o.head_bytes = ops::detail::gguf_project_workspace_bytes(
            {&shape, 1}, 1, static_cast<std::int32_t>(o.draft_tokens * o.draft_rows));
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // The FP32 token rows of a proposal's block: K + 1 columns a row.
    [[nodiscard]] std::size_t spine_embed_bytes() const {
        return std::size_t(hidden) * (options.draft_tokens + 1) *
               std::min(options.sequences, kSpineRows) * 4;
    }

    // The drafter reads the target's token rows (the tied table, scaled by the square root of the
    // width as the target's embeddings are) and its head without the final soft cap, as FP32
    // logits, on rank 0.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(vocab);
        target.layers = config.num_hidden_layers;
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            const int n   = ids.ne[0];
            auto* scratch = static_cast<float*>(spine_embed.p);
            if (std::size_t(n) * hidden * 4 > spine_embed.bytes) {
                throw std::logic_error("gemma4: a DSpine block wider than its token rows");
            }
            ops::detail::table_rows(head, static_cast<const std::int32_t*>(ids.data), n, scratch,
                                    hidden, on);
            kernels::scale(scratch, std::int64_t(n) * hidden, std::sqrt(float(hidden)), on);
            kernels::f32_to_bf16(scratch, static_cast<__nv_bfloat16*>(rows.data),
                                 std::int64_t(n) * hidden, on);
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            ops::detail::GgufProduct product;
            product.weight   = &head;
            product.f32      = static_cast<float*>(logits.data);
            product.f32_rows = vocab;
            ops::detail::gguf_project(x, {&product, 1}, work, on);
        };
        spine_embed = DeviceBuffer(spine_embed_bytes());
        if (model.dflash() != nullptr) {
            spine = std::make_unique<dspine::Runtime>(model.dflash()->config,
                                                      model.dflash()->operands, std::move(target),
                                                      spine_options());
        } else {
            spine = std::make_unique<dspine::Runtime>(*model.dspine(), std::move(target),
                                                      spine_options());
        }
    }

    // Whether the drafter reads the last block's output (a chunk without logit rows would not
    // compute it).
    [[nodiscard]] bool spine_taps_last() const {
        return spine && spine->tap_of(std::uint32_t(layers.size() - 1)) >= 0;
    }

    // Block `layer`'s output, the residual h ([T][H]), for rows [lo, hi) into feature columns
    // [lo - base, hi - base), when the drafter taps it.
    void spine_tap(std::size_t layer, const float* h, int lo, int hi, int base) {
        if (!spine || lo >= hi) { return; }
        const int tap = spine->tap_of(std::uint32_t(layer));
        if (tap < 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(h) + std::size_t(lo) * hidden, DType::FP32,
                                {hidden, hi - lo}),
                         std::uint32_t(lo - base), stream);
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {}) {
        if (!spine) { throw std::logic_error("gemma4: an executor without a DSpine drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("gemma4 draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream, samplers);
    }

    // ---- Workspace -----------------------------------------------------------------------------

    std::size_t plan_workspace() const {
        const std::size_t t     = options.prefill_chunk;
        const std::size_t h     = hidden;
        std::size_t qkv_rows    = 0, q_floats = 0;
        std::size_t gguf_scratch = 0;
        for (const LayerPlan& p : layers) {
            qkv_rows = std::max<std::size_t>(qkv_rows, p.qkv_rows);
            q_floats = std::max<std::size_t>(q_floats, std::size_t(query_heads) * p.head_dim);
            std::vector<const Weight*> products{&p.output, &p.down};
            for (const Weight& part : p.qkv) { products.push_back(&part); }
            for (const Weight* m : products) {
                const ops::detail::GgufShape shape{m->qtype, m->n, m->k};
                gguf_scratch = std::max(gguf_scratch, ops::detail::gguf_project_workspace_bytes(
                                                          {&shape, 1}, 1, int(t)));
            }
            // The MLP's [gate; up] plane: its parent's rows, or gate's and up's in one call.
            std::vector<ops::detail::GgufShape> gu;
            for (const Weight& part : p.gate_up) { gu.push_back({part.qtype, part.n, part.k}); }
            if (gu.size() == 1) {
                gguf_scratch = std::max(gguf_scratch, ops::detail::gguf_swiglu_workspace_bytes(
                                                          gu.front(), nullptr, 1, 8));
            }
            gguf_scratch = std::max(gguf_scratch,
                                    ops::detail::gguf_project_workspace_bytes(gu, 1, int(t)));
        }
        const ops::detail::GgufShape hs{head.qtype, std::min<int>(head.n, vocab), head.k};
        gguf_scratch = std::max(gguf_scratch,
                                ops::detail::gguf_project_workspace_bytes({&hs, 1}, 1, kHeadRows));
        std::size_t bytes = 0;
        const auto add    = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        add(t * h * 4);              // residual
        add(t * h * 2);              // normalized input
        add(t * qkv_rows * 2);       // qkv
        add(t * q_floats * 4);       // q
        add(t * q_floats * 4);       // attention out FP32
        add(t * q_floats * 2);       // attention out BF16
        add(t * h * 2);              // o
        add(t * h * 2 * 2);          // mlp / moe inputs
        add(t * config.intermediate_size * 2);
        add(t * config.intermediate_size * 2 * 4); // [gate; up] FP32 plane
        add(t * h * 2);              // dense out
        add(t * std::size_t(prefill_ring) * 2); // sliding-window mask
        add(t * 2 * 4);                          // its attention windows
        add(t * 2 * 4);                          // the full-attention mask's windows
        add(gguf::flash_attention_workspace_bytes(512, query_heads, 1, int(t)));
        add(gguf::flash_attention_workspace_bytes(256, query_heads, 1, int(t)));
        add(std::size_t(kHeadRows) * vocab * 4); // head FP32 plane
        add(kHeadRows * h * 2);
        std::size_t moe = 0;
        if (config.moe) {
            const std::size_t pairs = t * config.top_k_experts;
            const std::size_t w     = config.moe_intermediate_size;
            moe += round_up(t * config.top_k_experts * 8, kAlign) * 2; // ids, weights
            moe += round_up(t * (h + config.num_experts) * 4, kAlign);   // router input, logits
            moe += round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign);
            moe += round_up(gguf::moe_matrix_activation_bytes(int(h), int(pairs)), kAlign);
            moe += round_up(pairs * 2 * w * 4, kAlign);
            moe += round_up(pairs * w * 2, kAlign);
            moe += round_up(gguf::moe_matrix_activation_bytes(int(w), int(pairs)), kAlign);
            moe += round_up(pairs * h * 4, kAlign);
            moe += round_up(t * h * 8, kAlign);
            if (model.expert_parallel()) {
                // Rank 0's part: its pairs' ids and routing, and its fixed-point sum.
                moe +=
                    round_up(pairs * 4, kAlign) +
                    round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign) +
                    round_up(t * h * 8, kAlign);
            }
        }
        const std::size_t decode =
            kernels::decode_attention_workspace_floats(int(options.sequences), query_heads, 512,
                                                       decode_splits_full) * 4 +
            kernels::decode_attention_workspace_floats(int(options.sequences), query_heads, 256,
                                                       decode_splits_sliding) * 4;
        std::size_t total = bytes + moe + round_up(decode, kAlign) + gguf_scratch + (16u << 20);
        if (options.draft_min_p > 0 && options.draft_tokens > 1) {
            total += round_up(ops::argmax_logprobs_workspace_bytes(
                                  int(model.resources().public_token_count), gguf::kMaxVectorColumns),
                              kAlign);
        }
        if (options.draft_tokens > 0 && options.sampled_drafts) {
            // A sampled draft chain's sampler, beside the chain's few rows.
            total += round_up(ops::sampling_workspace_capacity_bytes(
                                  int(model.resources().public_token_count), 1,
                                  gguf::kMaxVectorColumns),
                              kAlign);
        }
        if (vision) {
            // A chunk's embeddings, then one tower batch at a time beside them.
            total = std::max(total, round_up(t * h * 4, kAlign) + vision->workspace_bytes());
        } else if (vision_media) {
            // Soft tokens computed on the host: one unit's at a time beside the embeddings.
            total = std::max(total, round_up(t * h * 4, kAlign) + round_up(t * h * 2, kAlign) +
                                        (std::size_t(4) << 20));
        }
        return total;
    }

    static constexpr int kHeadRows = 64; // LM-head columns per FP32 plane pass

    // ---- Expert parallelism
    // ----------------------------------------------------------------------

    // The most tokens one MoE call takes: a prompt chunk, or a decode or verification call.
    [[nodiscard]] int max_moe_tokens() const {
        return std::max({int(options.prefill_chunk), int(options.sequences),
                         gguf::kMaxVectorColumns});
    }

    // The byte layout of a MoE call's packed input: the activation the experts read (`quantized`,
    // up to 8 tokens of GGUF experts: their q8_1 vector form; else BF16 [T][H]), then the ids and weights, 256-aligned.
    struct ExpertInput {
        std::size_t activation = 0, ids = 0, weights = 0, bytes = 0;
    };

    [[nodiscard]] ExpertInput expert_input(int t, bool quantized) const {
        const std::size_t pairs = std::size_t(t) * config.top_k_experts;
        ExpertInput out;
        out.activation = quantized ? gguf::vector_activation_bytes(hidden, t)
                                   : std::size_t(t) * hidden * 2;
        out.ids        = round_up(out.activation, kAlign);
        out.weights    = out.ids + round_up(pairs * 4, kAlign);
        out.bytes      = out.weights + pairs * 4;
        return out;
    }

    // Workspace of one rank's part of a call of up to `t` tokens (expert_part()).
    [[nodiscard]] std::size_t expert_part_bytes(int t) const {
        const std::size_t pairs = std::size_t(t) * config.top_k_experts;
        // A vector call: up to 8 tokens, or a decode call of up to CpuExperts::kMaxTokens.
        const std::size_t vector_tokens =
            std::min<std::size_t>(std::size_t(t), std::size_t(CpuExperts::kMaxTokens));
        const std::size_t vector_pairs = vector_tokens * config.top_k_experts;
        const std::size_t h = hidden, w = config.moe_intermediate_size;
        std::size_t bytes =
            round_up(pairs * 4, kAlign) +
            round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign) +
            round_up(pairs * w * 2, kAlign);
        const std::size_t vector =
            round_up(gguf::vector_activation_bytes(int(h), int(vector_tokens)), kAlign) +
            round_up(gguf::vector_activation_bytes(int(w), int(vector_pairs)), kAlign);
        const std::size_t matrix =
            round_up(gguf::moe_matrix_activation_bytes(int(h), int(pairs)), kAlign) +
            round_up(pairs * 2 * w * 4, kAlign) +
            round_up(gguf::moe_matrix_activation_bytes(int(w), int(pairs)), kAlign) +
            round_up(pairs * h * 4, kAlign);
        return bytes + std::max(vector, matrix) + (std::size_t(1) << 20);
    }

    void allocate_expert_peers() {
        if (!model.expert_parallel()) { return; }
        const int t = max_moe_tokens();
        const std::size_t input =
            std::max(expert_input(t, false).bytes,
                     std::max(expert_input(gguf::kMaxVectorColumns, false).bytes,
                              expert_input(gguf::kMaxVectorColumns, true).bytes));
        const std::size_t part = std::size_t(t) * hidden * 8;
        expert_pack            = DeviceBuffer(input);
        expert_exchange        = std::make_unique<ExpertParallelExchange>(device, input, part);
        expert_peers.resize(device.size());
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(cudaStreamCreateWithFlags(&expert_peers[r].stream, cudaStreamNonBlocking));
            expert_peers[r].workspace = std::make_unique<WorkspaceArena>(expert_part_bytes(t));
            expert_peers[r].grouped   = grouped_state();
        }
        divide_heads();
    }

    // Decode, verification and draft calls of up to kMaxVectorColumns columns project the head
    // (and the assistant's) divided over the ranks, which otherwise wait for rank 0: each rank a
    // range of its rows in proportion to its copy bandwidth, where every other rank has room for
    // its range beside a margin for the CUDA graphs.
    void divide_heads() {
        const int columns = gguf::kMaxVectorColumns;
        const auto speed  = rank_copy_bandwidth(device);
        const auto free   = rank_free_bytes(device);
        double speeds = 0;
        for (const double v : speed) { speeds += v; }
        // A rank's rows, an FP32 plane and two BF16 copies of them per column, and the input.
        const auto fits = [&](const Weight& w, std::size_t input) {
            if (!models::DividedHead::divides(w, device.size())) { return false; }
            for (std::size_t r = 1; r < device.size(); ++r) {
                const double rows = double(w.n) * speed[r] / speeds;
                const double need = rows * double(row_bytes(w) + 8 * columns) + double(input) +
                                    double(kHeadRoom);
                if (double(free[r]) < need) { return false; }
            }
            return true;
        };
        const std::size_t input = gguf::vector_activation_bytes(hidden, columns);
        if (!bf16_rows && fits(head, input)) {
            divided_head = std::make_unique<models::DividedHead>(device, head, row_bytes(head),
                                                                 speed, input, columns);
        }
        if (drafting()) {
            const std::size_t draft_input = gguf::vector_activation_bytes(draft_hidden, columns);
            if (!draft_bf16 && fits(draft_head, draft_input)) {
                divided_draft_head = std::make_unique<models::DividedHead>(
                    device, draft_head, row_bytes(draft_head), speed, draft_input, columns);
            }
        }
    }
    static constexpr std::size_t kHeadRoom = std::size_t(512) << 20;

    [[nodiscard]] std::vector<cudaStream_t> rank_streams() const {
        std::vector<cudaStream_t> out{stream};
        for (std::size_t r = 1; r < expert_peers.size(); ++r) { out.push_back(expert_peers[r].stream); }
        return out;
    }

    // Whether a call of t tokens runs block p's experts through the decode kernels.
    [[nodiscard]] bool grouped_experts(const LayerPlan& p, int t) const {
        return gguf::moe_grouped_supported(p.gate_up_type, p.down_type, hidden,
                                           int(config.moe_intermediate_size), t,
                                           int(config.top_k_experts), gguf::GateActivation::GeluTanh);
    }
    [[nodiscard]] DeviceBuffer grouped_state() const {
        DeviceBuffer state(gguf::moe_grouped_state_bytes(int(config.top_k_experts),
                                                         int(config.moe_intermediate_size)));
        state.fill();
        return state;
    }

    // The FP32 product rows ([pairs][H], from `space`) of the pairs `routing` groups, x their
    // tokens' BF16 rows and `middle` room for the pairs' BF16 middles: each product by the integer
    // matrix kernel of its block type, or over BF16 rows (ops::bf16_expert_rows).
    float* expert_rows(const LayerPlan& p, const void* const* tables, const gguf::MoeTable& gate_up,
                       const gguf::MoeTable& down, const gguf::MoeRouting& routing, int max_active,
                       const __nv_bfloat16* x, int pairs, __nv_bfloat16* middle,
                       WorkspaceArena& space, cudaStream_t on) {
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        void* act       = p.gate_up_format == QType::BF16
                              ? nullptr
                              : space.alloc_bytes(gguf::moe_matrix_activation_bytes(hidden, pairs)).data;
        auto* gu = static_cast<float*>(space.alloc_bytes(std::size_t(pairs) * 2 * width * 4).data);
        if (act == nullptr) {
            ops::bf16_expert_rows(tables + 2 * e, 2 * width, hidden, routing.bounds, routing.sorted,
                                  routing.active, routing.active_count, max_active, pairs, x, k, gu,
                                  on);
        } else {
            gguf::quantize_moe_matrix_activation(
                gguf::moe_matrix_activation(p.gate_up_type, hidden, options.nvfp4_a4), x, routing,
                pairs, k, act, on);
            gguf::moe_matrix_product(p.gate_up_type, gate_up, routing, max_active, pairs, true, act,
                                     gu, on);
        }
        if (p.down_format == QType::BF16) {
            auto* rows =
                static_cast<float*>(space.alloc_bytes(std::size_t(pairs) * hidden * 4).data);
            kernels::geglu_rows(gu, pairs, width, middle, on);
            ops::bf16_expert_rows(tables + 3 * e, hidden, width, routing.bounds, routing.sorted,
                                  routing.active, routing.active_count, max_active, pairs, middle, 1,
                                  rows, on);
            return rows;
        }
        void* act2 = space.alloc_bytes(gguf::moe_matrix_activation_bytes(width, pairs)).data;
        kernels::geglu_matrix(gu, pairs, width,
                              gguf::moe_matrix_activation(p.down_type, width, options.nvfp4_a4),
                              routing, act2, on);
        auto* rows = static_cast<float*>(space.alloc_bytes(std::size_t(pairs) * hidden * 4).data);
        gguf::moe_matrix_product(p.down_type, down, routing, max_active, pairs, true, act2, rows, on);
        return rows;
    }

    // One rank's part of a MoE call of block `p`: the call's pairs routed to the experts the rank
    // holds (rank `rank` of LayerPlan::expert_held), through its `tables`, weighted into the
    // 2^-32 fixed-point sum `fixed` ([T][H]). Up to 8 tokens read the call's q8_1 activation
    // `act`, wider calls its BF16 rows `x` (a wide vector call, vector_call(), quantizes them as
    // rank 0 does). Each contribution is the one a single device computes and rounds, so the parts
    // add up to its sum exactly, whichever experts each rank holds.
    void expert_part(const LayerPlan& p, std::size_t rank, const void* const* tables,
                     const void* act, const __nv_bfloat16* x, const std::int32_t* ids,
                     const float* weights, int t, unsigned long long* fixed, void* state,
                     WorkspaceArena& space, cudaStream_t on) {
        auto scope  = space.scope();
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        const int pairs = t * k;
        auto* mine = static_cast<std::int32_t*>(space.alloc_bytes(std::size_t(pairs) * 4).data);
        gguf::moe_keep_experts(ids, pairs, static_cast<const std::int32_t*>(p.expert_held[rank].p), mine,
                               on);
        const gguf::MoeRouting routing = gguf::moe_sort_routes(
            mine, pairs, e, space.alloc_bytes(gguf::moe_routing_bytes(e, pairs)).data, on);
        const bool gate_up_aligned = p.gate_up_aligned16, down_aligned = p.down_aligned16;
        const gguf::MoeTable gate{tables, p.gate_up_row_bytes, width, hidden, gate_up_aligned,
                                  options.nvfp4_a4};
        const gguf::MoeTable up{tables + e, p.gate_up_row_bytes, width, hidden, gate_up_aligned,
                                options.nvfp4_a4};
        const gguf::MoeTable gate_up{tables + 2 * e, p.gate_up_row_bytes, 2 * width, hidden,
                                     gate_up_aligned, options.nvfp4_a4};
        const gguf::MoeTable down{tables + 3 * e, p.down_row_bytes, hidden, width, down_aligned,
                                  options.nvfp4_a4};
        const int max_active = std::max(1, std::min(pairs, p.expert_held_count[rank]));
        auto* middle =
            static_cast<__nv_bfloat16*>(space.alloc_bytes(std::size_t(pairs) * width * 2).data);
        if (vector_call(p, t)) {
            if (t > gguf::kMaxVectorColumns) {
                void* own = space.alloc_bytes(gguf::vector_activation_bytes(hidden, t)).data;
                gguf::quantize_vector_activation(x, hidden, t, nullptr, own, on);
                act = own;
            }
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
            void* act2      = space.alloc_bytes(gguf::vector_activation_bytes(width, pairs)).data;
            CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, on));
            if (grouped_experts(p, t)) {
                const gguf::MoeGroupedCall call{p.gate_up_type, p.down_type, gate, up, down, routing,
                                                t, k, act, middle, act2, state, weights, fixed};
                gguf::moe_grouped_up(call, true, on);
                gguf::moe_grouped_down(call, on);
                return;
            }
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            gguf::moe_vector_swiglu(p.gate_up_type, gate, up, routing, max_active, k, k, act, t,
                                    middle, chunk, on, gguf::GateActivation::GeluTanh);
            // Every pair's middle is quantized; another rank's pairs are never read.
            gguf::quantize_vector_activation(middle, width, pairs, nullptr, act2, on);
            gguf::moe_vector_product(p.down_type, down, routing, max_active, 1, k, act2, pairs, out,
                                     chunk, on);
            return;
        }
        auto* rows = expert_rows(p, tables, gate_up, down, routing, max_active, x, pairs, middle, space,
                                 on);
        gguf::moe_weighted_rows(rows, mine, weights, t, k, hidden, fixed, on);
    }

    // Expert parallelism's MoE call after rank 0 has routed it: the input goes to every other
    // rank, each runs its part while rank 0 runs its own and the dense MLP (`mlp`), and the parts'
    // sum lands where `combine` reads it. Up to 8 tokens this is the sum one device stores, bit for
    // bit; a wider call sums in the same fixed point where one device weighs FP32 rows in
    // ffn_combine.
    template <typename Mlp>
    void experts_parallel(const LayerPlan& p, const __nv_bfloat16* x, const void* act,
                          const std::int32_t* ids, const float* weights, int t,
                          kernels::FfnCombineArgs& combine, Mlp&& mlp) {
        const std::size_t pairs  = std::size_t(t) * config.top_k_experts;
        const std::size_t part   = std::size_t(t) * hidden * 8;
        const ExpertInput layout = expert_input(t, act != nullptr);
        auto* pack               = static_cast<std::byte*>(expert_pack.p);
        CUDA_CHECK(cudaMemcpyAsync(pack, act != nullptr ? act : x, layout.activation,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(pack + layout.ids, ids, pairs * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(pack + layout.weights, weights, pairs * 4,
                                   cudaMemcpyDeviceToDevice, stream));
        const std::size_t slot = expert_exchange->send(pack, layout.bytes, stream);
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding bind(device, r);
            ExpertPeer& peer = expert_peers[r];
            auto* input      = static_cast<std::byte*>(
                expert_exchange->receive(r, layout.bytes, slot, peer.stream));
            expert_part(p, r, static_cast<const void* const*>(p.peer_tables[r].p), input, reinterpret_cast<const __nv_bfloat16*>(input),
                        reinterpret_cast<const std::int32_t*>(input + layout.ids),
                        reinterpret_cast<const float*>(input + layout.weights), t,
                        static_cast<unsigned long long*>(expert_exchange->part(r)), peer.grouped.p,
                        *peer.workspace, peer.stream);
            expert_exchange->reply(r, part, slot, peer.stream);
        }
        auto* fixed = static_cast<unsigned long long*>(workspace->alloc_bytes(part).data);
        expert_part(p, 0, static_cast<const void* const*>(p.tables.p), act, x,
                    ids, weights, t, fixed, grouped.p, *workspace, stream);
        mlp();
        std::vector<const unsigned long long*> parts;
        for (void* received : expert_exchange->collect(part, slot, stream)) {
            parts.push_back(static_cast<const unsigned long long*>(received));
        }
        gguf::add_fixed_parts(fixed, parts.data(), int(parts.size()), std::int64_t(t) * hidden,
                              stream);
        combine.moe_fixed = fixed;
    }

    // ---- Shared pieces ---------------------------------------------------------------------------

    void project(const Tensor& x, const Weight& w, Tensor& out) {
        ops::linear(x, w, out, ops::LinearPolicy::AllowA8, *workspace, stream);
    }

    // Up to kMaxVectorColumns rows of width k in the vector kernels' q8_1 form, written by the
    // kernel that produces them instead of a BF16 row and a separate quantization.
    struct Q8Act {
        void* base = nullptr;
        kernels::Q8Rows rows;
    };
    Q8Act alloc_q8(int k, int t) {
        Q8Act q;
        q.base    = workspace->alloc_bytes(gguf::vector_activation_bytes(k, t)).data;
        q.rows.qs = static_cast<std::int8_t*>(q.base);
        q.rows.ds = reinterpret_cast<half2*>(static_cast<std::uint8_t*>(q.base) +
                                             gguf::vector_activation_scales_offset(k, t));
        return q;
    }
    // Whether a call of t rows holds its activations in q8_1 for the vector kernels. A model with a
    // BF16 matrix keeps BF16 rows at every width: its GGUF matrices quantize them themselves
    // (ops::detail::gguf_project) into the same bytes.
    [[nodiscard]] bool q8_rows(int t) const { return t <= gguf::kMaxVectorColumns && !bf16_rows; }

    void project_q8(const Q8Act& x, const Weight& w, int t, Tensor& out, int row = 0,
                    int rows = 0) {
        gguf::VectorOutput o;
        o.bf16          = static_cast<__nv_bfloat16*>(out.data) + row;
        o.column_stride = rows != 0 ? rows : w.n;
        gguf::vector_product(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), w.n, w.k,
                             x.base, t, o, stream);
    }

    // A block's Q, K (and V) rows from q8_1 inputs, part by part when they are not one parent
    // (the parts of one block type and row size in one launch).
    void project_qkv_q8(const Q8Act& x, const LayerPlan& p, int t, Tensor& out) {
        std::vector<ops::detail::GgufVectorProduct> parts(p.qkv.size());
        for (std::size_t i = 0, row = 0; i < parts.size(); row += p.qkv[i].n, ++i) {
            parts[i].weight            = &p.qkv[i];
            parts[i].activation        = x.base;
            parts[i].out.bf16          = static_cast<__nv_bfloat16*>(out.data) + row;
            parts[i].out.column_stride = p.qkv_rows;
        }
        ops::detail::gguf_vector_project(parts, t, stream);
    }

    // The same rows from BF16 inputs x [H][T], through the matrix kernels.
    void project_qkv(const Tensor& x, const LayerPlan& p, Tensor& out) {
        if (p.qkv.size() == 1) {
            project(x, p.qkv.front(), out);
            return;
        }
        std::vector<ops::detail::GgufProduct> parts(p.qkv.size());
        for (std::size_t i = 0, row = 0; i < parts.size(); row += p.qkv[i].n, ++i) {
            parts[i].weight = &p.qkv[i];
            parts[i].out    = &out;
            parts[i].row    = std::int32_t(row);
        }
        ops::detail::gguf_project(x, parts, *workspace, stream);
    }

    // An MLP's middles [width][T], gelu(gate x) * (up x), from q8_1 inputs: the [gate; up] parent's
    // fused kernel, or, gate and up apart, gate's rows into an FP32 plane and up's rows times their
    // GELU, each by its format's vector kernel.
    void geglu_q8(const Q8Act& x, const std::vector<Weight>& gate_up, int t, Tensor& middle) {
        const int width = int(middle.ne[0]);
        auto* out       = static_cast<__nv_bfloat16*>(middle.data);
        if (gate_up.size() == 1) {
            const Weight& w = gate_up.front();
            gguf::vector_swiglu(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), width, w.k,
                                x.base, t, out, width, stream, gguf::GateActivation::GeluTanh);
            return;
        }
        auto* gate = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * width * sizeof(float)).data);
        ops::detail::GgufVectorProduct parts[2];
        parts[0].weight                 = &gate_up[0];
        parts[0].activation             = x.base;
        parts[0].out.f32                = gate;
        parts[0].out.column_stride      = width;
        parts[1].weight                 = &gate_up[1];
        parts[1].activation             = x.base;
        parts[1].out.bf16               = out;
        parts[1].out.column_stride      = width;
        parts[1].out.epilogue           = gguf::Epilogue::GateProduct;
        parts[1].out.gate               = gate;
        parts[1].out.gate_column_stride = width;
        parts[1].out.activation         = gguf::GateActivation::GeluTanh;
        ops::detail::gguf_vector_project(parts, t, stream);
    }

    // The same middles from BF16 inputs x [H][T]. The integer matrix kernel takes whole 128-row
    // tiles: the [gate; up] parent at once (2 x 2112 rows), or gate and up each into its rows of
    // the plane, then GeGLU over the FP32 rows.
    void geglu(const Tensor& x, const std::vector<Weight>& gate_up, Tensor& middle) {
        const int width = int(middle.ne[0]), t = int(middle.ne[1]);
        auto* plane     = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * 2 * width * sizeof(float)).data);
        std::vector<ops::detail::GgufProduct> parts(gate_up.size());
        for (std::size_t i = 0, row = 0; i < parts.size(); row += gate_up[i].n, ++i) {
            parts[i].weight   = &gate_up[i];
            parts[i].f32      = plane;
            parts[i].f32_rows = 2 * width;
            parts[i].row      = std::int32_t(row);
        }
        ops::detail::gguf_project(x, parts, *workspace, stream);
        kernels::geglu_rows(plane, t, width, static_cast<__nv_bfloat16*>(middle.data), stream);
    }

    static constexpr std::size_t kStagingRegions = 8;

    // Tokens, positions, and when given sequences, key positions, a chunk's media unit per row and
    // its units' first rows, and a branch pass's slots and branch starts, to the device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> d = {},
               std::span<const std::int32_t> e = {}, std::span<const std::int32_t> f = {},
               std::span<const std::int32_t> g = {}, std::span<const std::int32_t> k = {}) {
        staged->synchronize();
        auto* host = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (e.size() > rows || f.size() > rows || g.size() > rows || k.size() > rows) {
            throw std::invalid_argument("gemma4 executor: staging overflow");
        }
        std::copy(g.begin(), g.end(), host + 6 * rows);
        std::copy(k.begin(), k.end(), host + 7 * rows);
        if (!g.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_slots.p, host + 6 * rows, g.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!k.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_starts.p, host + 7 * rows, k.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        std::copy(a.begin(), a.end(), host);
        std::copy(b.begin(), b.end(), host + rows);
        std::copy(c.begin(), c.end(), host + 2 * rows);
        std::copy(d.begin(), d.end(), host + 3 * rows);
        std::copy(e.begin(), e.end(), host + 4 * rows);
        std::copy(f.begin(), f.end(), host + 5 * rows);
        if (!e.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_blocks.p, host + 4 * rows, e.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!f.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_unit_rows.p, host + 5 * rows, f.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_tokens.p, host, a.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_positions.p, host + rows, b.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        if (!c.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_sequences.p, host + 2 * rows, c.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!d.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_keys.p, host + 3 * rows, d.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        staged->record(stream);
    }

    // The embeddings of `tokens` ids (the staged tokens by default), scaled, into FP32 h [T][H].
    void embed(int tokens, float* h, const std::int32_t* ids = nullptr) {
        ops::detail::table_rows(
            head, ids != nullptr ? ids : static_cast<const std::int32_t*>(d_tokens.p), tokens, h,
            hidden, stream);
        kernels::scale(h, std::int64_t(tokens) * hidden, std::sqrt(float(hidden)), stream);
    }

    // The weight read-ahead of narrow decode calls, with device experts on one device.
    // Gemma 4 26B-A4B (QAT Q4_0), one request without drafts: 448.9 -> 468.7 tok/s on an RTX 5090
    // and 276.3 -> 303.8 on an RTX 4090; an RTX 3090's L2 cache admits no launch
    // (ops::weight_read_ahead_budget). The output projection and the next block's QKV rows alone
    // gave 463.4 on the RTX 5090.
    void plan_ahead() {
        if (model.expert_residency() != ExpertResidency::Device || model.expert_parallel()) {
            return;
        }
        ahead = std::make_unique<models::WeightReadAhead>();
        if (!ahead->active()) { ahead.reset(); }
    }

    // Block li's launch, at its start: the weights its kernels come to after the QKV product,
    // in their order, then the next block's QKV rows.
    void read_weights_ahead(std::size_t li) {
        const LayerPlan& p = layers[li];
        models::WeightSpans spans;
        spans.add(p.output);
        for (const Weight& w : p.gate_up) { spans.add(w); }
        spans.add(p.down);
        if (p.moe) { spans.add(p.router, std::int64_t(config.num_experts) * hidden * 4); }
        if (li + 1 < layers.size()) {
            for (const Weight& w : layers[li + 1].qkv) { spans.add(w); }
        }
        ahead->launch(spans, stream);
    }

    void plan_guess() {
        if (model.expert_residency() != ExpertResidency::Device || model.expert_parallel()) {
            return;
        }
        const int width = int(config.moe_intermediate_size);
        std::size_t largest = 0;
        for (const LayerPlan& p : layers) {
            if (!p.moe) { continue; }
            largest = std::max(largest, std::size_t(2 * width) * std::size_t(p.gate_up_row_bytes) +
                                            std::size_t(hidden) * std::size_t(p.down_row_bytes));
        }
        // The guess's best five of the eight: its lower ranks miss more often than their reads
        // pay for. On an RTX 5090, a quarter of whose L2 holds seven of the 26B's experts, greedy
        // decode ran 432.3, 434.2, 436.9, 434.9, 432.4 and 430.4 tok/s reading 3, 4, 5, 6, 7 and 8.
        guess_budget = std::min(ops::moe_prefetch_budget(device.rank(0).device, largest),
                                std::min(5, int(config.top_k_experts)));
        if (guess_budget == 0) { return; }
        CUDA_CHECK(cudaStreamCreateWithFlags(&guess_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&guess_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&guess_done, cudaEventDisableTiming));
        guess_x      = DeviceBuffer(std::size_t(hidden) * 4);
        guess_logits = DeviceBuffer(std::size_t(config.num_experts) * 4);
        guess_ids    = DeviceBuffer(std::size_t(guess_budget) * 4);
    }

    // Block p's router on the input the block before guessed (guess_x): its guess_budget best
    // experts, on guess_stream.
    void guess(const LayerPlan& p) {
        const int e = int(config.num_experts);
        CUDA_CHECK(cudaEventRecord(guess_fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(guess_stream, guess_fork, 0));
        auto* logits = static_cast<float*>(guess_logits.p);
        kernels::route_logits(static_cast<const float*>(guess_x.p), hidden, 1, p.router, e, logits,
                              guess_stream);
        ops::moe_guess_experts(logits, nullptr, 1, e, guess_budget,
                               static_cast<std::int32_t*>(guess_ids.p), guess_stream);
        CUDA_CHECK(cudaEventRecord(guess_done, guess_stream));
        guess_pending = true;
    }

    // Block p's guessed experts into L2 on guess_stream, beside the main stream's attention.
    void read_ahead(const LayerPlan& p) {
        const int e = int(config.num_experts), width = int(config.moe_intermediate_size);
        CUDA_CHECK(cudaEventRecord(guess_fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(guess_stream, guess_fork, 0));
        const auto* const* tables = static_cast<const void* const*>(p.tables.p);
        ops::ExpertPrefetch pf;
        pf.tables[0]   = tables + 2 * e;
        pf.bytes[0]    = std::int64_t(2 * width) * p.gate_up_row_bytes;
        pf.tables[1]   = tables + 3 * e;
        pf.bytes[1]    = std::int64_t(hidden) * p.down_row_bytes;
        pf.projections = 2;
        pf.experts     = e;
        pf.ids         = static_cast<const std::int32_t*>(guess_ids.p);
        pf.count       = guess_budget;
        ops::moe_expert_prefetch(pf, guess_stream);
    }

    // The rest of block `p` after its attention output o (BF16 [T][H]): the attention residual,
    // the dense MLP and the routed experts into the residual h, and the normalized input of what
    // follows (`next_norm`: the next block's input norm, or the final norm) into `next`.
    void block_tail(const LayerPlan& p, float* h, int t, const Tensor& o, const float* next_norm,
                    __nv_bfloat16* next, const Q8Act* next_q) {
        auto scope    = workspace->scope();
        const bool q8 = q8_rows(t);
        Tensor mlp_in = workspace->alloc(DType::BF16, {hidden, t});
        Q8Act mlp_q, moe_q;
        kernels::AttnResidualArgs residual;
        residual.h        = h;
        residual.o        = static_cast<const __nv_bfloat16*>(o.data);
        residual.w_post   = p.post_attention_norm;
        residual.hidden   = hidden;
        residual.tokens   = t;
        residual.eps      = eps;
        residual.ffn_norm = p.ffn_norm;
        if (q8) {
            mlp_q          = alloc_q8(hidden, t);
            residual.mlp_q = mlp_q.rows;
        } else {
            residual.mlp_in = static_cast<__nv_bfloat16*>(mlp_in.data);
        }
        if (p.moe) {
            residual.pre_norm = p.pre_norm;
            if (q8) {
                moe_q          = alloc_q8(hidden, t);
                residual.moe_q = moe_q.rows;
            } else {
                residual.moe_in = static_cast<__nv_bfloat16*>(
                    workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
            }
            residual.router_scale = p.router_scale;
            residual.router_x     = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        }
        kernels::attn_residual(residual, stream);
        const int width = int(config.intermediate_size);
        Tensor middle   = workspace->alloc(DType::BF16, {width, t});
        Tensor dense    = workspace->alloc(DType::BF16, {hidden, t});
        // The dense MLP reads only the attention residual: a MoE block runs it while other ranks
        // run their experts or missing experts are copied in (experts()).
        const auto mlp = [&] {
            if (q8) {
                geglu_q8(mlp_q, p.gate_up, t, middle);
            } else {
                geglu(mlp_in, p.gate_up, middle);
            }
            project(middle, p.down, dense);
        };
        kernels::FfnCombineArgs combine;
        combine.h         = h;
        combine.hidden    = hidden;
        combine.tokens    = t;
        combine.eps       = eps;
        combine.dense     = static_cast<const __nv_bfloat16*>(dense.data);
        combine.w_post    = p.post_ffn_norm;
        combine.scalar    = p.layer_scalar;
        combine.next_norm = next_norm;
        combine.next_out  = next;
        if (next_q != nullptr) { combine.next_q = next_q->rows; }
        if (guess_scale != nullptr) {
            combine.guess_scale = guess_scale;
            combine.guess_x     = static_cast<float*>(guess_x.p);
        }
        if (p.moe) {
            combine.w_dense = p.mlp_post_norm;
            combine.w_moe   = p.post_norm;
            experts(p, residual.moe_in, q8 ? &moe_q : nullptr, residual.router_x, t, combine, mlp);
        } else {
            mlp();
        }
        if (guess_pending) {
            // The guess of this block read guess_x, which ffn_combine may rewrite.
            CUDA_CHECK(cudaStreamWaitEvent(stream, guess_done, 0));
            guess_pending = false;
        }
        kernels::ffn_combine(combine, stream);
    }

    // Whether block p's decode calls can miss experts: host or disk experts while the device cache
    // holds fewer slots than this rank's experts of every delivered layer. A cache that holds them
    // all serves calls as resident experts do. Its slots change only between calls, so every rank
    // and step of one call reads the same answer.
    [[nodiscard]] bool experts_can_miss(const LayerPlan& p) const {
        return p.delivery_layer >= 0 && delivery &&
               std::uint64_t(delivery->memory().cache_slots) < delivered_experts;
    }

    // Whether a call of t tokens runs block p's routed experts on the vector kernels into the exact
    // fixed-point sum, the cached experts while the missing ones arrive and the CPU's share beside
    // them: up to 8 tokens always, a wider decode call where the layer's experts can miss
    // (experts_can_miss) when the CPU computes the layer's share (its misses then go to the CPU and
    // the bus, not as the whole layer: Gemma 4 26B on an RTX 3090 with a 4,096 MiB cache decoded
    // 64 requests at 321.9 tok/s against 185.0 on the matrix kernel), or else where the vector
    // kernels are no slower than both products on the matrix kernel (gguf::moe_vector_call_pays).
    // Resident or wholly cached experts take the matrix kernel past 8 tokens: on an A40 the vector
    // kernels' rounds of 16 to 64 requests were up to a quarter slower there end to end, against
    // the route table's op measurements.
    [[nodiscard]] bool vector_call(const LayerPlan& p, int t) const {
        if (p.bf16_experts()) { return false; }
        if (t <= gguf::kMaxVectorColumns) { return true; }
        if (prompt_pass || t > CpuExperts::kMaxTokens || !experts_can_miss(p)) { return false; }
        if (cpu_experts && cpu_experts->supports(std::size_t(p.delivery_layer))) { return true; }
        const std::int64_t pairs   = std::int64_t(t) * config.top_k_experts;
        const std::int64_t experts = config.num_experts;
        return gguf::moe_vector_call_pays(p.gate_up_type, p.up_type, p.down_type, hidden,
                                          int(config.moe_intermediate_size), pairs, experts);
    }

    // The routed experts of block `p` (their output lands where `combine` reads it) and `mlp`, the
    // dense MLP, run while other ranks run their experts or missing experts are copied in.
    template <typename Mlp>
    void experts(const LayerPlan& p, const __nv_bfloat16* x, const Q8Act* xq, const float* router_x,
                 int t, kernels::FfnCombineArgs& combine, Mlp&& mlp) {
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        const int pairs = t * k;
        auto* ids      = static_cast<std::int32_t*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* weights  = static_cast<float*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* logits   = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * e * 4).data);
        void* routing_space = workspace->alloc_bytes(gguf::moe_routing_bytes(e, pairs)).data;
        const ExpertRouteBias held =
            delivery && p.delivery_layer >= 0 && options.expert_route_bias > 0 &&
                    (!prompt_pass || options.expert_route_bias_prompts)
                ? delivery->route_bias(std::size_t(p.delivery_layer), options.expert_route_bias)
                : ExpertRouteBias{};
        const bool narrow = t <= gguf::kMaxVectorColumns;
        const bool vector = vector_call(p, t);
        const int width_pairs = pairs * width;
        auto* middle = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(width_pairs) * 2).data);
        void* middle_q = nullptr;
        unsigned long long* fixed = nullptr;
        if (vector) {
            middle_q = workspace->alloc_bytes(gguf::vector_activation_bytes(width, pairs)).data;
            fixed = static_cast<unsigned long long*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 8).data);
        }
        // A decode call of device experts runs the dense MLP on branch_stream while the router and
        // the routed experts run here: both read only the attention residual's rows and write
        // their own outputs, which ffn_combine reads after the join. Every buffer of this call is
        // allocated above, so the MLP's own scratch overlaps none of them.
        const bool branch = narrow && vector && !delivery && !model.expert_parallel();
        if (branch) {
            CUDA_CHECK(cudaEventRecord(branch_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(branch_stream, branch_fork, 0));
            std::swap(stream, branch_stream);
            mlp();
            std::swap(stream, branch_stream);
            CUDA_CHECK(cudaEventRecord(branch_done, branch_stream));
        }
        gguf::MoeRouting routing;
        if (narrow) {
            auto* base = static_cast<std::int32_t*>(routing_space);
            routing.bounds       = base;
            routing.sorted       = base + e + 1;
            routing.active       = base + e + 1 + pairs;
            routing.active_count = base + e + 1 + pairs + e;
            kernels::route_select(router_x, hidden, t, p.router, p.expert_scale, e, k, logits, ids,
                                  weights, base, base + e + 1, base + e + 1 + pairs,
                                  base + e + 1 + pairs + e, stream, held, fixed);
        } else {
            kernels::route(router_x, hidden, t, p.router, p.expert_scale, e, k, logits, ids,
                           weights, stream, held, !prompt_pass);
            if (!model.expert_parallel()) {
                routing = gguf::moe_sort_routes(ids, pairs, e, routing_space, stream);
            }
        }
        // A decode or verification call may leave misses to the CPU, which reads the quantized
        // activation and the route weights.
        const bool cpu = cpu_experts && t <= CpuExperts::kMaxTokens && vector;
        void* act = nullptr;
        // A wide vector call quantizes its BF16 rows here, or under expert parallelism in
        // expert_part on every rank.
        if (vector && (narrow || !model.expert_parallel())) {
            act = narrow && xq != nullptr ? xq->base : nullptr;
            if (act == nullptr) {
                act = workspace->alloc_bytes(gguf::vector_activation_bytes(hidden, t)).data;
                gguf::quantize_vector_activation(x, hidden, t, nullptr, act, stream);
            }
        }
        if (model.expert_parallel()) {
            experts_parallel(p, x, act, ids, weights, t, combine, mlp);
            return;
        }
        std::optional<ExpertDelivery::Call> call;
        if (delivery) {
            const std::array<ExpertDelivery::Input, 2> inputs{
                ExpertDelivery::Input{act, cpu ? cpu_experts->activation_bytes(t) : 0},
                ExpertDelivery::Input{weights, cpu ? cpu_experts->weight_bytes(t) : 0}};
            call = delivery->begin(std::size_t(p.delivery_layer), ids, std::uint32_t(pairs), stream,
                                   cpu ? std::span<const ExpertDelivery::Input>(inputs)
                                       : std::span<const ExpertDelivery::Input>());
        }
        const auto* tables = delivery ? delivery->tables(std::size_t(p.delivery_layer))
                                      : static_cast<const void* const*>(p.tables.p);
        const bool gate_up_aligned = p.gate_up_aligned16, down_aligned = p.down_aligned16;
        const gguf::MoeTable gate{tables, p.gate_up_row_bytes, width, hidden, gate_up_aligned,
                                  options.nvfp4_a4};
        const gguf::MoeTable up{tables + e, p.gate_up_row_bytes, width, hidden, gate_up_aligned,
                                options.nvfp4_a4};
        const gguf::MoeTable gate_up{tables + 2 * e, p.gate_up_row_bytes, 2 * width, hidden,
                                     gate_up_aligned, options.nvfp4_a4};
        const gguf::MoeTable down{tables + 3 * e, p.down_row_bytes, hidden, width, down_aligned,
                                  options.nvfp4_a4};
        const int max_active = std::min(pairs, e);
        if (vector) {
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
            // route_select cleared the sum of a narrow call.
            if (!narrow) { CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, stream)); }
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights = weights;
            const bool decode  = grouped_experts(p, t);
            const auto compute = [&](const gguf::MoeRouting& part) {
                if (decode) {
                    const gguf::MoeGroupedCall grouped_call{
                        p.gate_up_type, p.down_type, gate, up, down, part, t, k, act, middle,
                        middle_q, grouped.p, weights, fixed};
                    gguf::moe_grouped_up(grouped_call, true, stream);
                    gguf::moe_grouped_down(grouped_call, stream);
                    return;
                }
                gguf::moe_vector_swiglu(p.gate_up_type, gate, up, part, max_active, k, k, act, t,
                                        middle, chunk, stream, gguf::GateActivation::GeluTanh);
                gguf::quantize_vector_activation(middle, width, pairs, nullptr, middle_q, stream);
                gguf::moe_vector_product(p.down_type, down, part, max_active, 1, k, middle_q, pairs,
                                         out, chunk, stream);
            };
            if (call) {
                // Both stages add to the same exact fixed-point sum, zeroed once above, each over
                // its experts of the call's sorted routes; the dense MLP runs between them, while
                // the missing experts arrive. Quantization reads every pair (the decode kernels
                // only a stage's own): the cached stage finds the other pairs cleared, the missing
                // stage the cached pairs' middles.
                const auto stage = [&](const std::int32_t* set) {
                    gguf::MoeRouting part = routing;
                    part.active_count     = set;
                    part.active           = set + 1;
                    return part;
                };
                if (!decode) {
                    CUDA_CHECK(cudaMemsetAsync(middle, 0, std::size_t(pairs) * width * 2, stream));
                }
                compute(stage(call->cached_experts));
                mlp();
                delivery->await(stream);
                compute(stage(call->missing_experts));
                if (call->cpu != nullptr) {
                    kernels::add_fixed(fixed, call->products, call->cpu, std::int64_t(t) * hidden, stream);
                }
            } else if (branch) {
                compute(routing);
                CUDA_CHECK(cudaStreamWaitEvent(stream, branch_done, 0));
            } else {
                compute(routing);
                mlp();
            }
            combine.moe_fixed = fixed;
            return;
        }
        mlp();
        if (delivery) { delivery->await(stream); }
        combine.moe_rows    = expert_rows(p, tables, gate_up, down, routing, max_active, x, pairs, middle,
                                          *workspace, stream);
        combine.moe_weights = weights;
        combine.top_k       = k;
    }

    // The head of `rows` final-normed rows x into logits_bf16 columns [first, first + rows).
    void head_logits(const __nv_bfloat16* rows_x, int rows, int first) {
        for (int at = 0; at < rows; at += kHeadRows) {
            const int n  = std::min(kHeadRows, rows - at);
            auto scope   = workspace->scope();
            Tensor x(const_cast<__nv_bfloat16*>(rows_x) + std::int64_t(at) * hidden, DType::BF16,
                     {hidden, n});
            auto* plane = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(n) * vocab * 4).data);
            ops::detail::GgufProduct product;
            product.weight   = &head;
            product.f32      = plane;
            product.f32_rows = vocab;
            ops::detail::gguf_project(x, {&product, 1}, *workspace, stream);
            kernels::softcap(plane, std::int64_t(n) * vocab, config.final_logit_softcapping,
                             static_cast<__nv_bfloat16*>(logits_bf16.p) +
                                 std::int64_t(first + at) * vocab,
                             stream);
        }
    }

    // The head of the last `rows` of t <= kMaxVectorColumns final-normed q8_1 rows into
    // logits_bf16 columns [0, rows).
    void head_logits_q8(const Q8Act& x, int t, int rows) {
        if (divided_head) {
            const float cap = config.final_logit_softcapping;
            divided_head->project(
                x.base, gguf::vector_activation_bytes(hidden, t), rows,
                static_cast<__nv_bfloat16*>(logits_bf16.p), rank_streams(),
                [&](std::size_t, const void* input, const Weight& piece, int, float* plane,
                    __nv_bfloat16* out, cudaStream_t on) {
                    gguf::VectorOutput o;
                    o.f32           = plane;
                    o.column_stride = piece.n;
                    gguf::vector_product(ops::detail::gguf_type(piece.qtype), piece.qdata,
                                         row_bytes(piece), piece.n, piece.k, input, t, o, on);
                    kernels::softcap(plane + std::int64_t(t - rows) * piece.n,
                                     std::int64_t(rows) * piece.n, cap, out, on);
                });
            return;
        }
        auto scope  = workspace->scope();
        auto* plane = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * vocab * 4).data);
        gguf::VectorOutput o;
        o.f32           = plane;
        o.column_stride = vocab;
        gguf::vector_product(ops::detail::gguf_type(head.qtype), head.qdata, row_bytes(head), vocab,
                             head.k, x.base, t, o, stream);
        kernels::softcap(plane + std::int64_t(t - rows) * vocab, std::int64_t(rows) * vocab,
                         config.final_logit_softcapping,
                         static_cast<__nv_bfloat16*>(logits_bf16.p), stream);
    }

    // ---- Prompt chunks -----------------------------------------------------------------------------

    // The soft tokens of a chunk's media into its FP32 embeddings h, item by item; the device
    // tower encodes as many of an item's units at once as its capacity holds.
    void place_media(std::span<const ChunkMedia> media, float* h,
                     runtime::VisionEmbeddingCache* cache) {
        const VisionConfig& vc = *model.vision_config();
        const int pooling      = int(vc.pooling_kernel_size);
        std::size_t unit_row   = 0; // this item's first entry of d_unit_rows
        for (const ChunkMedia& item : media) {
            const int per_unit = item.grid_w * item.grid_h;
            const int tokens   = (item.grid_w / pooling) * (item.grid_h / pooling);
            const int units    = int(item.rows.size());
            const int* rows    = static_cast<const std::int32_t*>(d_unit_rows.p) + unit_row;
            unit_row += item.rows.size();
            if (!item.embeddings.empty()) {
                if (item.embeddings.size() != std::size_t(units) * tokens * hidden) {
                    throw std::invalid_argument("gemma4 forward: media embeddings do not match");
                }
                for (int u = 0; u < units; ++u) {
                    auto unit_scope = workspace->scope();
                    auto* soft      = static_cast<__nv_bfloat16*>(
                        workspace->alloc_bytes(std::size_t(tokens) * hidden * 2).data);
                    CUDA_CHECK(cudaMemcpyAsync(
                        soft, item.embeddings.data() + std::size_t(u) * tokens * hidden,
                        std::size_t(tokens) * hidden * 2, cudaMemcpyHostToDevice, stream));
                    vision_kernels::scatter_rows(soft, tokens, tokens, hidden, rows + u, h,
                                                 stream);
                }
                continue;
            }
            if (!vision) { throw std::logic_error("gemma4 forward: no device vision tower"); }
            if (item.patches.size() != std::size_t(units) * per_unit * vc.patch_features() ||
                per_unit <= 0 || std::uint32_t(per_unit) > vision->max_patches()) {
                throw std::invalid_argument("gemma4 forward: media patches do not match");
            }
            const int batch = int(vision->max_patches()) / per_unit;
            for (int u = 0; u < units; u += batch) {
                const int n     = std::min(batch, units - u);
                auto batch_scope = workspace->scope();
                const std::size_t values = std::size_t(n) * per_unit * vc.patch_features();
                const std::size_t each   = std::size_t(tokens) * hidden;
                auto* soft               = static_cast<__nv_bfloat16*>(
                    workspace->alloc_bytes(std::max(values, std::size_t(n) * each) * 2).data);
                CUDA_CHECK(cudaMemcpyAsync(
                    soft, item.patches.data() + std::size_t(u) * per_unit * vc.patch_features(),
                    values * 2, cudaMemcpyHostToDevice, stream));
                vision->encode(soft, n, item.grid_w, item.grid_h, soft, *workspace, stream);
                for (int k = 0; cache != nullptr && k < n; ++k) {
                    if (std::size_t(u + k) >= item.keys.size() ||
                        item.keys[u + k].elements() != each) {
                        continue;
                    }
                    cache->capture(item.keys[u + k], [&](std::span<std::uint16_t> unit) {
                        CUDA_CHECK(cudaMemcpyAsync(unit.data(), soft + k * each, unit.size_bytes(),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                    });
                }
                vision_kernels::scatter_rows(soft, n * tokens, tokens, hidden, rows + u, h,
                                             stream);
            }
        }
    }

    // With `branches` (forward_branches): the chunk is those branches' tokens one after another,
    // each continuing the sequence at its position, and `logit_rows` is their count.
    // One sequence's rows in a prompt pass: its first position, its first row and its rows in the
    // pass, the logit rows its last rows leave, and (set by pass()) its full-attention slots and
    // where its rows of the full-attention mask begin, in halves.
    struct PassPiece {
        std::uint32_t sequence = 0;
        std::uint32_t first    = 0;
        int row                = 0;
        int t                  = 0;
        int logit_rows         = 0;
        int full_slots         = 0;
        std::size_t mask_at    = 0;
        std::uint32_t state_at = 0;
    };

    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const ChunkMedia> media = {},
                 std::span<const std::uint32_t> branches = {}, std::uint32_t state_at = 0,
                 runtime::VisionEmbeddingCache* media_cache = nullptr) {
        const int t = int(tokens.size());
        if (std::uint32_t(t) > options.prefill_chunk && media.empty() && branches.empty()) {
            forward_span(sequence, tokens, logit_rows);
            return;
        }
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("gemma4 forward: invalid call");
        }
        if (!branches.empty() &&
            (!media.empty() || logit_rows != branches.size() ||
             std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                 std::uint64_t(t) ||
             std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("gemma4 forward_branches: invalid branches");
        }
        if (!media.empty() && !vision_media) {
            throw std::invalid_argument("gemma4 forward: media needs an executor with vision");
        }
        std::vector<PassPiece> pieces{PassPiece{.sequence   = sequence,
                                                .first      = positions[sequence],
                                                .t          = t,
                                                .logit_rows = int(logit_rows),
                                                .state_at   = state_at}};
        pass(pieces, tokens, media, branches, media_cache);
    }

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("gemma4 forward_pieces: invalid call");
        }
        std::vector<PassPiece> pieces;
        std::vector<std::int32_t> tokens;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("gemma4 forward_pieces: invalid piece");
            }
            seen[piece.sequence] = 1;
            pieces.push_back(PassPiece{.sequence   = piece.sequence,
                                       .first      = positions[piece.sequence],
                                       .row        = int(tokens.size()),
                                       .t          = int(piece.tokens.size()),
                                       .logit_rows = piece.logits ? 1 : 0});
            tokens.insert(tokens.end(), piece.tokens.begin(), piece.tokens.end());
        }
        if (tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument("gemma4 forward_pieces: more tokens than a prompt chunk");
        }
        pass(pieces, tokens, {}, {});
    }

    // A prompt span of several chunks, block by block (prompt_step()): every chunk passes a block
    // before any passes the next, so the block's wide expert calls bring the experts the cache
    // lacks into one layer bank for every chunk of the span while the delivery fetches the next
    // block's. The span's residual rows and normalized inputs stay between blocks, in memory
    // borrowed from an elastic expert cache (borrow_span) or else in the workspace. Each chunk's
    // arithmetic is pass()'s for that chunk alone, so a span computes the bits its chunks would one
    // after another; the logit rows are the last chunk's.
    void forward_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, const ScoreRows& score = {}) {
        const int n = int(tokens.size());
        const int c = int(score.chunk(options.prefill_chunk, kMaxLogitRows));
        const int last_t = n - (n - 1) / c * c;
        if (sequence >= options.sequences || std::uint32_t(n) > span_tokens ||
            logit_rows > std::min<std::uint32_t>(std::uint32_t(last_t), kMaxLogitRows)) {
            throw std::invalid_argument("gemma4 forward: invalid prompt span");
        }
        const std::uint32_t start = positions[sequence];
        if (start + std::uint32_t(n) > options.max_context) {
            throw std::invalid_argument("gemma4 forward: context capacity exceeded");
        }
        back(sequence, start + std::uint32_t(n), true);
        DeviceBuffer borrowed;
        if (span_borrow) {
            borrowed = borrow_span(std::uint32_t(n));
            if (!borrowed.p) {
                // The cache cannot lend the span's rows now: its chunks one after another, which
                // compute the same bits.
                if (score.take != nullptr) {
                    score_chunks(sequence, tokens, score);
                    return;
                }
                for (int row = 0; row < n; row += c) {
                    const int t = std::min(c, n - row);
                    forward(sequence, tokens.subspan(std::size_t(row), std::size_t(t)),
                            row + t == n ? logit_rows : 0);
                }
                return;
            }
        }
        prompt_pass = true;
        media_timed = false;
        std::vector<std::int32_t> pos(n);
        for (int i = 0; i < n; ++i) { pos[i] = std::int32_t(start) + i; }
        stage(tokens, pos, {});
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope        = workspace->scope();
        std::size_t taken = 0;
        const auto span_alloc = [&](std::size_t bytes) -> void* {
            if (!borrowed.p) { return workspace->alloc_bytes(bytes).data; }
            void* at = static_cast<std::byte*>(borrowed.p) + taken;
            taken += round_up(bytes, kAlign);
            return at;
        };
        auto* h    = static_cast<float*>(span_alloc(std::size_t(n) * hidden * 4));
        auto* rows = static_cast<__nv_bfloat16*>(span_alloc(std::size_t(n) * hidden * 2));
        embed(n, h);
        // A last chunk of vector width keeps its normalized rows in q8_1, as pass() would.
        const bool tail_q8 = q8_rows(last_t);
        Q8Act tail_q;
        if (tail_q8) { tail_q = alloc_q8(hidden, last_t); }
        for (int row = 0; row < n; row += c) {
            const int t   = std::min(c, n - row);
            const bool q8 = q8_rows(t);
            kernels::rms_norm(h + std::size_t(row) * hidden, layers.front().input_norm, hidden, t,
                              eps, q8 ? nullptr : rows + std::size_t(row) * hidden, stream,
                              q8 ? tail_q.rows : kernels::Q8Rows{});
        }
        const int window = int(config.sliding_window);
        auto* mask_full  = static_cast<__half*>(this->mask_full.p);
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (int row = 0; row < n; row += c) {
                const int t      = std::min(c, n - row);
                const bool q8    = q8_rows(t);
                const bool ends  = row + t == n;
                auto chunk_scope = workspace->scope();
                PassPiece piece{.sequence   = sequence,
                                .first      = start + std::uint32_t(row),
                                .t          = t,
                                .logit_rows = ends ? int(logit_rows) : 0};
                piece.full_slots = int(round_up(piece.first + std::uint32_t(t), 256));
                auto* mask_ring  = static_cast<__half*>(
                    workspace->alloc_bytes(std::size_t(t) * prefill_ring * 2).data);
                kernels::build_mask(mask_ring, t, prefill_ring, int(piece.first), prefill_ring,
                                    window, stream, nullptr, nullptr);
                kernels::build_mask(mask_full, t, piece.full_slots, int(piece.first), 0, 0, stream,
                                    nullptr, nullptr);
                const Windows windows = attention_windows(std::span<const PassPiece>(&piece, 1),
                                                          t, mask_ring, mask_full);
                Tensor x(rows + std::size_t(row) * hidden, DType::BF16, {hidden, t});
                Q8Act none;
                (void)run_block(li, std::span<const PassPiece>(&piece, 1), t,
                                h + std::size_t(row) * hidden, x, q8 ? tail_q : none, q8,
                                mask_ring, mask_full, windows, t, d_pos + row,
                                piece.logit_rows == 0 && !score.before(std::size_t(row + t)),
                                false, false, t);
            }
        }
        if (drafting()) {
            anchored[sequence] = logit_rows > 0 ? 1 : 0;
            if (logit_rows > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<__nv_bfloat16*>(anchor_hidden.p) + std::int64_t(sequence) * hidden,
                    rows + std::int64_t(n - 1) * hidden, std::size_t(hidden) * 2,
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (logit_rows > 0) {
            if (tail_q8) {
                head_logits_q8(tail_q, last_t, int(logit_rows));
            } else {
                head_logits(rows + std::int64_t(n - int(logit_rows)) * hidden, int(logit_rows), 0);
            }
        }
        for (int row = 0; row < n; row += c) {
            const int t = std::min(c, n - row);
            if (!score.before(std::size_t(row + t))) { continue; }
            if (q8_rows(t)) {
                head_logits_q8(tail_q, t, t);
            } else {
                head_logits(rows + std::int64_t(row) * hidden, t, 0);
            }
            score.hand(std::size_t(row), row_logits(std::size_t(t)));
        }
        give_back(borrowed);
        positions[sequence]  = start + std::uint32_t(n);
        ring_floor[sequence] = start + std::uint32_t(n);
        hold_base[sequence]  = kNoHold;
    }

    // Executor::score.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        const ScoreRows rows{.take = &take, .first = first_row};
        const std::size_t step = span_tokens != 0 ? span_tokens : tokens.size();
        for (std::size_t at = 0; at < tokens.size(); at += step) {
            const auto part = tokens.subspan(at, std::min(step, tokens.size() - at));
            if (span_tokens != 0) {
                forward_span(sequence, part, 0, rows.from(at));
            } else {
                score_chunks(sequence, part, rows.from(at));
            }
        }
    }

    // score() in chunks of one head call's rows.
    void score_chunks(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      const ScoreRows& rows) {
        models::score_chunks(tokens, std::min(options.prefill_chunk, kMaxLogitRows), rows,
                             [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                                 forward(sequence, part, logit_rows);
                                 return row_logits(part.size());
                             });
    }

    // The first `rows` logit rows.
    [[nodiscard]] Tensor row_logits(std::size_t rows) const {
        return Tensor(logits_bf16.p, DType::BF16, {vocab, static_cast<std::int32_t>(rows)});
    }

    // Block `li` of a prompt pass over the rows of `pieces` (t in all, at h and x, or xq when q8),
    // with the masks and positions pass() staged for them: its keys, values and attention piece by
    // piece, then the rest over every row (block_tail). False when it was a last full block that
    // only wrote its keys and values (`kv_only`, no logits).
    // The attention windows of a pass's masks (gguf::flash_attention_windows), each piece's at
    // twice its first row: the sliding ring's at the sliding head width, the full-attention
    // prefix's at the full one.
    struct Windows {
        int* ring = nullptr;
        int* full = nullptr;
    };

    Windows attention_windows(std::span<const PassPiece> pieces, int t, const __half* mask_ring,
                              const __half* mask_full) {
        Windows w;
        w.ring = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        w.full = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        for (const PassPiece& pc : pieces) {
            gguf::flash_attention_windows(int(config.head_dim),
                                          mask_ring + std::size_t(pc.row) * prefill_ring,
                                          prefill_ring, pc.t, prefill_ring,
                                          w.ring + 2 * std::size_t(pc.row), stream);
            gguf::flash_attention_windows(int(config.global_head_dim), mask_full + pc.mask_at,
                                          pc.full_slots, pc.t, pc.full_slots,
                                          w.full + 2 * std::size_t(pc.row), stream);
        }
        return w;
    }

    bool run_block(std::size_t li, std::span<const PassPiece> pieces, int t, float* h, Tensor& x,
                   Q8Act& xq, bool q8, __half* mask_ring, __half* mask_full,
                   const Windows& windows, int widest,
                   const std::int32_t* d_pos, bool kv_only, bool branching, bool several,
                   int spine_row) {
        const int window   = int(config.sliding_window);
        const LayerPlan& p = layers[li];
        auto layer_scope   = workspace->scope();
        Tensor qkv = workspace->alloc(DType::BF16, {p.qkv_rows, t});
        if (q8) {
            project_qkv_q8(xq, p, t, qkv);
        } else {
            project_qkv(x, p, qkv);
        }
        const int q_floats = query_heads * p.head_dim;
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * p.head_dim;
        const bool quantized            = kv.quantized();
        // A quantized full block's chunk values land in F16 first (full_values, linear).
        __half* full_v = quantized ? static_cast<__half*>(full_values.p) : static_cast<__half*>(p.v.p);
        const bool kv_only_block =
            kv_only && p.full && li + 1 == layers.size() && !(spine_taps_last() && spine_row < t);
        float* attn       = nullptr;
        void* fa_space    = nullptr;
        std::size_t fa_bytes = 0;
        if (!kv_only_block) {
            attn = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
            fa_bytes = gguf::flash_attention_workspace_bytes(p.head_dim, query_heads,
                                                             p.kv_heads, widest);
            // Pascal's flash attention keeps no stream-k partials: its workspace is empty.
            if (fa_bytes != 0) { fa_space = workspace->alloc_bytes(fa_bytes).data; }
        }
        for (const PassPiece& pc : pieces) {
            const int first = int(pc.first);
            kernels::QkvArgs qa;
            qa.qkv = static_cast<const __nv_bfloat16*>(qkv.data) +
                     std::int64_t(pc.row) * p.qkv_rows;
            qa.tokens      = pc.t;
            qa.query_heads = query_heads;
            qa.kv_heads    = p.kv_heads;
            qa.head_dim    = p.head_dim;
            qa.has_v       = !p.full;
            qa.q_norm      = p.q_norm;
            qa.k_norm      = p.k_norm;
            qa.eps         = eps;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq =
                static_cast<const float*>(p.full ? inv_freq_full.p : inv_freq_sliding.p);
            qa.q_scale = p.full ? full_query_scale : 1.0f;
            qa.q_out   = q + std::int64_t(pc.row) * q_floats;
            qa.slots   = branching ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            // A sliding block attends over the staging ring: the window before the piece first
            // comes over from the sequence's ring, the piece's keys land there, and the window
            // that ends the piece goes back.
            const std::int64_t seq_offset = std::int64_t(pc.sequence) * p.seq_stride;
            kernels::RingCopyArgs keep;
            keep.kv_heads = p.kv_heads;
            keep.head_dim = p.head_dim;
            if (!p.full && quantized) {
                // The window before the piece, decoded from the sequence's quantized ring.
                for (const auto& [plane, dst] :
                     {std::pair{&p.kq, &staging_k}, std::pair{&p.vq, &staging_v}}) {
                    kernels::KvLoadArgs load;
                    load.src             = *plane;
                    load.src_ring        = p.ring;
                    load.sequence        = int(pc.sequence);
                    load.begin           = std::max(0, first - window);
                    load.end             = first;
                    load.heads           = p.kv_heads;
                    load.dst             = static_cast<__half*>(dst->p);
                    load.dst_head_stride = stage_stride;
                    load.dst_ring        = prefill_ring;
                    kernels::kv_load(load, stream);
                }
            } else if (!p.full) {
                keep.src_k           = static_cast<const __half*>(p.k.p) + seq_offset;
                keep.src_v           = static_cast<const __half*>(p.v.p) + seq_offset;
                keep.dst_k           = static_cast<__half*>(staging_k.p);
                keep.dst_v           = static_cast<__half*>(staging_v.p);
                keep.src_head_stride = p.head_stride;
                keep.dst_head_stride = stage_stride;
                keep.src_ring        = p.ring;
                keep.dst_ring        = prefill_ring;
                keep.begin           = std::max(0, first - window);
                keep.end             = first;
                kernels::ring_copy(keep, stream);
            }
            qa.k_cache     = p.full ? nullptr : static_cast<__half*>(staging_k.p);
            qa.v_cache     = p.full ? full_v : static_cast<__half*>(staging_v.p);
            qa.seq_stride  = p.full && !quantized ? p.seq_stride : 0;
            qa.head_stride = p.full ? p.head_stride : stage_stride;
            qa.sequence    = p.full && !quantized ? int(pc.sequence) : 0;
            qa.ring        = p.full ? 0 : prefill_ring;
            kernels::qkv_post(qa, stream);
            if (quantized) {
                // The piece's rows into the sequence's planes: a sliding block's into its ring
                // (the staging rows become the values they represent, which the piece then
                // attends to), a full block's at their positions, after which the block's
                // whole prefix comes back from the plane.
                for (const auto& [plane, src] :
                     {std::pair{&p.kq, &staging_k}, std::pair{&p.vq, &staging_v}}) {
                    if (p.full && plane == &p.kq) { continue; }
                    kernels::KvStoreArgs store;
                    store.src             = p.full ? full_v : static_cast<__half*>(src->p);
                    store.src_head_stride = p.full ? p.head_stride : stage_stride;
                    store.src_ring        = p.full ? global_slots : prefill_ring;
                    store.positions = branching ? static_cast<const std::int32_t*>(d_slots.p)
                                                : d_pos + pc.row;
                    store.sequence  = int(pc.sequence);
                    store.rows      = pc.t;
                    store.heads     = p.kv_heads;
                    store.dst       = *plane;
                    store.dst_ring  = p.ring;
                    // A branch pass keeps the sequence's window as it was: its rows go nowhere.
                    store.store_from = p.full      ? 0
                                       : branching ? std::numeric_limits<int>::max()
                                                   : first + pc.t - p.ring;
                    store.write_back = !p.full;
                    kernels::kv_store(store, stream);
                }
                if (p.full && !kv_only_block) {
                    kernels::KvLoadArgs load;
                    load.src             = p.vq;
                    load.sequence        = int(pc.sequence);
                    load.begin           = 0;
                    load.end             = first + pc.t;
                    load.heads           = p.kv_heads;
                    load.dst             = full_v;
                    load.dst_head_stride = p.head_stride;
                    kernels::kv_load(load, stream);
                }
            }
            if (kv_only_block) { continue; }
            if (p.full) {
                kernels::derive_keys(
                    full_v + (quantized ? 0 : seq_offset), p.head_stride, p.kv_heads,
                    p.head_dim, first + pc.t, p.k_norm,
                    static_cast<const float2*>(rope_full.p), int(config.rotary_pairs_full),
                    static_cast<__half*>(derived_keys.p), stream, branching ? d_pos : nullptr,
                    first);
            }
            gguf::FlashAttentionArgs fa;
            fa.head_dim       = p.head_dim;
            fa.query_heads    = query_heads;
            fa.kv_heads       = p.kv_heads;
            fa.tokens         = pc.t;
            fa.q              = q + std::int64_t(pc.row) * q_floats;
            fa.q_token_stride = q_floats;
            fa.k = p.full ? static_cast<const __half*>(derived_keys.p)
                          : static_cast<const __half*>(staging_k.p);
            fa.v = p.full ? full_v + (quantized ? 0 : seq_offset)
                          : static_cast<const __half*>(staging_v.p);
            fa.row_bytes  = std::int64_t(p.head_dim) * 2;
            fa.head_bytes = (p.full ? p.head_stride : stage_stride) * 2;
            fa.slots      = p.full ? pc.full_slots : prefill_ring;
            fa.mask       = p.full ? mask_full + pc.mask_at
                                   : mask_ring + std::size_t(pc.row) * prefill_ring;
            fa.first_position = first;
            fa.window         = p.full ? 0 : window;
            fa.mask_row_halves = fa.slots;
            fa.windows = (p.full ? windows.full : windows.ring) + 2 * std::size_t(pc.row);
            fa.out             = attn + std::int64_t(pc.row) * q_floats;
            fa.scale           = 1.0f;
            gguf::flash_attention(fa, fa_space, fa_bytes, stream);
            if (!p.full && !quantized && !branching) {
                kernels::RingCopyArgs back = keep;
                std::swap(back.src_head_stride, back.dst_head_stride);
                std::swap(back.src_ring, back.dst_ring);
                back.src_k = static_cast<const __half*>(staging_k.p);
                back.src_v = static_cast<const __half*>(staging_v.p);
                back.dst_k = static_cast<__half*>(p.k.p) + seq_offset;
                back.dst_v = static_cast<__half*>(p.v.p) + seq_offset;
                back.begin = std::max(0, first + pc.t - window);
                back.end   = first + pc.t;
                kernels::ring_copy(back, stream);
            }
        }
        if (kv_only_block) { return false; }
        Tensor attn_bf16 = workspace->alloc(DType::BF16, {q_floats, t});
        kernels::f32_to_bf16(attn, static_cast<__nv_bfloat16*>(attn_bf16.data),
                             std::int64_t(t) * q_floats, stream);
        Tensor o = workspace->alloc(DType::BF16, {hidden, t});
        project(attn_bf16, p.output, o);
        const bool last = li + 1 == layers.size();
        // The final rows in BF16 too when the assistant reads the last of them, or a branch
        // pass or a pass of several pieces gathers its last ones.
        block_tail(p, h, t, o, last ? final_norm : layers[li + 1].input_norm,
                   q8 && !(last && (drafting() || branching || several))
                       ? nullptr
                       : static_cast<__nv_bfloat16*>(x.data),
                   q8 ? &xq : nullptr);
        spine_tap(li, h, spine_row, t, spine_row);
        return true;
    }

    // A prompt pass over the rows of `pieces` (one sequence each, consecutive rows in `tokens`):
    // the products, norms, routers and experts run over all its rows at once, the keys, values and
    // attention of each piece over its own sequence. Media and branches come with one piece.
    void pass(std::vector<PassPiece>& pieces, std::span<const std::int32_t> tokens,
              std::span<const ChunkMedia> media, std::span<const std::uint32_t> branches,
              runtime::VisionEmbeddingCache* media_cache = nullptr) {
        const int t          = int(tokens.size());
        const bool branching = !branches.empty();
        const bool several   = pieces.size() > 1;
        // No logits: a full last block only writes its keys and values (Executor::forward).
        const bool kv_only = std::all_of(pieces.begin(), pieces.end(),
                                         [](const PassPiece& pc) { return pc.logit_rows == 0; });
        for (const PassPiece& pc : pieces) {
            if (pc.first + std::uint32_t(pc.t) > options.max_context) {
                throw std::invalid_argument("gemma4 forward: context capacity exceeded");
            }
        }
        for (const PassPiece& pc : pieces) { back(pc.sequence, pc.first + std::uint32_t(pc.t), true); }
        prompt_pass = true;
        std::vector<std::int32_t> pos(t);
        for (const PassPiece& pc : pieces) {
            for (int i = 0; i < pc.t; ++i) { pos[pc.row + i] = std::int32_t(pc.first) + i; }
        }
        // A branch pass: each row rotates at its branch's position, and takes the cache slot of
        // its place in the chunk (`slots`, the positions a plain chunk has); `starts` its branch's
        // first row, for the masks.
        std::vector<std::int32_t> slots, starts;
        if (branching) {
            const std::uint32_t first = pieces.front().first;
            slots = pos;
            starts.resize(t);
            for (std::size_t b = 0, row = 0; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        // Each row's media unit (-1 for text) and each unit's first row.
        std::vector<std::int32_t> blocks, unit_rows;
        if (!media.empty()) {
            const int pooling = int(model.vision_config()->pooling_kernel_size);
            blocks.assign(t, -1);
            for (const ChunkMedia& item : media) {
                const int tokens_per_unit = (item.grid_w / pooling) * (item.grid_h / pooling);
                if (item.grid_w <= 0 || item.grid_h <= 0 || item.grid_w % pooling != 0 ||
                    item.grid_h % pooling != 0) {
                    throw std::invalid_argument("gemma4 forward: invalid media grid");
                }
                for (const std::uint32_t row : item.rows) {
                    if (row + std::uint32_t(tokens_per_unit) > std::uint32_t(t)) {
                        throw std::invalid_argument("gemma4 forward: a media unit leaves the chunk");
                    }
                    const std::int32_t unit = std::int32_t(unit_rows.size());
                    for (int i = 0; i < tokens_per_unit; ++i) {
                        if (blocks[row + i] != -1) {
                            throw std::invalid_argument("gemma4 forward: media units overlap");
                        }
                        blocks[row + i] = unit;
                    }
                    unit_rows.push_back(std::int32_t(row));
                }
            }
        }
        stage(tokens, pos, {}, {}, blocks, unit_rows, slots, starts);
        const auto* d_branch_starts =
            branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        embed(t, h);
        media_timed = !media.empty();
        if (media_timed) {
            CUDA_CHECK(cudaEventRecord(media_begin, stream));
            place_media(media, h, media_cache);
            CUDA_CHECK(cudaEventRecord(media_end, stream));
        }
        // Masks: each piece's sliding ring (its rows of mask_ring) and full-attention prefix (its
        // rows of mask_full, one after another). With bidirectional vision attention, a media
        // unit's soft tokens see each other in the sliding ring.
        const bool bidirectional = !media.empty() && model.vision_config()->bidirectional_attention;
        const int window         = int(config.sliding_window);
        auto* mask_ring = static_cast<__half*>(
            workspace->alloc_bytes(std::size_t(t) * prefill_ring * 2).data);
        auto* mask_full = static_cast<__half*>(this->mask_full.p);
        std::size_t mask_at = 0;
        int widest          = 0;
        for (PassPiece& pc : pieces) {
            pc.full_slots = int(round_up(pc.first + std::uint32_t(pc.t), 256));
            pc.mask_at    = mask_at;
            mask_at += std::size_t(pc.t) * std::size_t(pc.full_slots);
            widest = std::max(widest, pc.t);
            kernels::build_mask(mask_ring + std::size_t(pc.row) * prefill_ring, pc.t, prefill_ring,
                                int(pc.first), prefill_ring, window, stream,
                                bidirectional ? static_cast<const std::int32_t*>(d_blocks.p)
                                              : nullptr,
                                d_branch_starts);
            kernels::build_mask(mask_full + pc.mask_at, pc.t, pc.full_slots, int(pc.first), 0, 0,
                                stream, nullptr, d_branch_starts);
        }
        const Windows windows = attention_windows(pieces, t, mask_ring, mask_full);
        // Each block's normalized input rows; after the last block, the final-normed rows (q8_1
        // for a vector-width chunk).
        const bool q8 = q8_rows(t);
        Tensor x      = workspace->alloc(DType::BF16, {hidden, t});
        Q8Act xq;
        if (q8) { xq = alloc_q8(hidden, t); }
        kernels::rms_norm(h, layers.front().input_norm, hidden, t, eps,
                          q8 ? nullptr : static_cast<__nv_bfloat16*>(x.data), stream, xq.rows);
        // A DSpine/DFlash drafter keeps only each piece's rows within its window before `state_at`
        // (or the piece's end); a branch pass's rows, none. The pass stores one run of rows, from
        // the first piece's first kept row on, and commits each piece's part to its lane.
        const auto spine_from = [&](const PassPiece& pc) {
            const std::int64_t end = pc.state_at == 0 ? std::int64_t(pc.first) + pc.t
                                                      : std::int64_t(pc.state_at);
            return int(std::clamp<std::int64_t>(
                end - std::int64_t(spine->window()) - std::int64_t(pc.first), 0, pc.t));
        };
        const int spine_row =
            !spine || branching ? t : pieces.front().row + spine_from(pieces.front());
        for (std::size_t li = 0; li < layers.size(); ++li) {
            if (!run_block(li, pieces, t, h, x, xq, q8, mask_ring, mask_full, windows, widest, d_pos,
                           kv_only, branching, several, spine_row)) {
                break;
            }
        }
        if (spine_row < t) {
            for (const PassPiece& pc : pieces) {
                const int from = spine_from(pc);
                spine->commit(spine->lane(pc.sequence), pc.first + std::uint32_t(from),
                              std::uint32_t(pc.row + from - spine_row), std::uint32_t(pc.t - from),
                              stream);
            }
        }
        auto* rows = static_cast<__nv_bfloat16*>(x.data);
        if (branching) {
            // Each branch's last row to the front, in branch order; a branch's last row lies at or
            // past its index, so no copy overwrites a later one's source. The sequence stays at
            // its position, its window untouched.
            const PassPiece& pc = pieces.front();
            std::size_t row     = 0;
            for (std::size_t b = 0; b < branches.size(); ++b) {
                row += branches[b];
                if (row - 1 == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(
                    rows + std::int64_t(b) * hidden, rows + std::int64_t(row - 1) * hidden,
                    std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, stream));
            }
            head_logits(rows, pc.logit_rows, 0);
            // The branches' rows took the rings' slots past the sequence's position.
            ring_floor[pc.sequence] = pc.first + std::uint32_t(t);
            hold_base[pc.sequence]  = kNoHold;
            return;
        }
        // The assistant's hidden is a logit piece's last token's; a piece without logits drafts
        // after its next prompt chunk.
        if (drafting()) {
            for (const PassPiece& pc : pieces) {
                anchored[pc.sequence] = pc.logit_rows > 0 ? 1 : 0;
                if (pc.logit_rows == 0) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<__nv_bfloat16*>(anchor_hidden.p) +
                        std::int64_t(pc.sequence) * hidden,
                    rows + std::int64_t(pc.row + pc.t - 1) * hidden, std::size_t(hidden) * 2,
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (!kv_only && !several) {
            const PassPiece& pc = pieces.front();
            if (q8) {
                head_logits_q8(xq, t, pc.logit_rows);
            } else {
                head_logits(rows + std::int64_t(t - pc.logit_rows) * hidden, pc.logit_rows, 0);
            }
        } else if (!kv_only) {
            // Each logit piece's last row to the front, in piece order; a piece's last row lies at
            // or past its index, so no copy overwrites a later one's source.
            int column = 0;
            for (const PassPiece& pc : pieces) {
                if (pc.logit_rows == 0) { continue; }
                const int row = pc.row + pc.t - 1;
                if (row != column) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        rows + std::int64_t(column) * hidden, rows + std::int64_t(row) * hidden,
                        std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, stream));
                }
                ++column;
            }
            head_logits(rows, column, 0);
        }
        for (const PassPiece& pc : pieces) {
            positions[pc.sequence]  = pc.first + std::uint32_t(pc.t);
            ring_floor[pc.sequence] = pc.first + std::uint32_t(pc.t);
            hold_base[pc.sequence]  = kNoHold;
        }
    }

    // ---- Decode ---------------------------------------------------------------------------------------

    // The assistant drafts (a DSpine drafter takes its place with ExecutorOptions::dspine).
    [[nodiscard]] bool drafting() const noexcept {
        return options.draft_tokens > 0 && !options.dspine;
    }

    // One token per row; tokens, positions and sequences already staged on the device. With the
    // assistant, the rows' final hidden states land in row_hidden, and a decode step (not a
    // verification, whose kept row commit() picks) makes them its sequences' anchors.
    // A quantized cache: the b decode rows' F16 K and V (kv_rows) into the block's planes at their
    // positions, and the rows' queries turned for a rotated key plane, in one launch.
    void store_rows(const LayerPlan& p, int b, float* q) {
        if (b > kKvRows) { throw std::invalid_argument("gemma4: too many decode rows"); }
        kernels::KvRowsArgs rows;
        rows.k           = static_cast<const __half*>(kv_rows_k.p);
        rows.v           = static_cast<const __half*>(kv_rows_v.p);
        rows.head_stride = std::int64_t(kKvRows) * p.head_dim;
        rows.positions   = static_cast<const std::int32_t*>(d_positions.p);
        rows.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        rows.rows        = b;
        rows.heads       = p.kv_heads;
        rows.ring        = p.ring;
        if (!p.full) { rows.k_plane = p.kq; }
        rows.v_plane = p.vq;
        if (!p.full && p.kq.rotated) {
            rows.q      = q;
            rows.q_rows = b * query_heads;
        }
        kernels::kv_store_rows(rows, stream);
    }

    // Queries meeting a sliding block's rotated key plane turn with it.
    void turn_queries(const LayerPlan& p, float* q, int rows) {
        if (!p.full && kv.quantized() && p.kq.rotated) {
            kernels::rotate_rows(q, rows * query_heads, stream);
        }
    }

    void set_caches(kernels::DecodeAttentionArgs& da, const LayerPlan& p) {
        if (kv.quantized()) {
            if (!p.full) { da.k_plane = p.kq; }
            da.v_plane = p.vq;
        } else {
            da.k_cache = p.full ? nullptr : static_cast<const __half*>(p.k.p);
            da.v_cache = static_cast<const __half*>(p.v.p);
        }
    }

    void decode_body(int b, bool verifying = false) {
        prompt_pass = false;
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        embed(b, h);
        // Each block's normalized input rows in q8_1 form for the vector kernels; after the last
        // block, the final-normed rows. An ordinary decode step of more rows (up to
        // ops::kMaximumDecodeRows) takes BF16 rows and a prompt chunk's matrix kernels.
        const bool q8 = q8_rows(b);
        // The final-normed BF16 rows: where commit() reads a call's rows for the assistant.
        const bool kept_rows = drafting() && b <= gguf::kMaxVectorColumns;
        Q8Act xq;
        Tensor x;
        if (q8) {
            xq = alloc_q8(hidden, b);
        } else {
            x = workspace->alloc(DType::BF16, {hidden, b});
        }
        kernels::rms_norm(h, layers.front().input_norm, hidden, b, eps,
                          q8 ? nullptr : static_cast<__nv_bfloat16*>(x.data), stream, xq.rows);
        // One row guesses each MoE block's experts from the block before (guess()).
        const bool guess_call = guess_budget > 0 && b == 1;
        bool guessed          = false;
        const bool ahead_call = ahead != nullptr && b <= ahead->columns();
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            auto layer_scope   = workspace->scope();
            if (ahead_call) { read_weights_ahead(li); }
            Tensor qkv = workspace->alloc(DType::BF16, {p.qkv_rows, b});
            if (q8) {
                project_qkv_q8(xq, p, b, qkv);
            } else {
                project_qkv(x, p, qkv);
            }
            if (guess_pending) { read_ahead(p); }
            const int q_floats = query_heads * p.head_dim;
            auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q_floats * 4).data);
            kernels::QkvArgs qa;
            qa.qkv         = static_cast<const __nv_bfloat16*>(qkv.data);
            qa.tokens      = b;
            qa.query_heads = query_heads;
            qa.kv_heads    = p.kv_heads;
            qa.head_dim    = p.head_dim;
            qa.has_v       = !p.full;
            qa.q_norm      = p.q_norm;
            qa.k_norm      = p.k_norm;
            qa.eps         = eps;
            qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
            qa.inv_freq    = static_cast<const float*>(p.full ? inv_freq_full.p : inv_freq_sliding.p);
            qa.q_scale     = p.full ? full_query_scale : 1.0f;
            qa.q_out       = q;
            qa.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            if (kv.quantized()) {
                // The rows in F16 first, then stored into the planes.
                qa.k_cache     = p.full ? nullptr : static_cast<__half*>(kv_rows_k.p);
                qa.v_cache     = static_cast<__half*>(kv_rows_v.p);
                qa.head_stride = std::int64_t(kKvRows) * p.head_dim;
                qa.row_slots   = true;
                kernels::qkv_post(qa, stream);
                store_rows(p, b, q);
            } else {
                qa.k_cache     = p.full ? nullptr : static_cast<__half*>(p.k.p);
                qa.v_cache     = static_cast<__half*>(p.v.p);
                qa.seq_stride  = p.seq_stride;
                qa.head_stride = p.head_stride;
                qa.ring        = p.ring;
                kernels::qkv_post(qa, stream);
            }
            const int splits = p.full ? decode_splits_full : decode_splits_sliding;
            auto* partial    = static_cast<float*>(
                workspace->alloc_bytes(kernels::decode_attention_workspace_floats(
                                           b, query_heads, p.head_dim, splits) * 4).data);
            Q8Act attn;
            Tensor attn_x;
            if (q8) {
                attn = alloc_q8(q_floats, b);
            } else {
                attn_x = workspace->alloc(DType::BF16, {q_floats, b});
            }
            kernels::DecodeAttentionArgs da;
            da.q           = q;
            set_caches(da, p);
            da.k_norm      = p.k_norm;
            da.rope        = static_cast<const float2*>(rope_full.p);
            da.rope_pairs  = int(config.rotary_pairs_full);
            da.seq_stride  = p.seq_stride;
            da.head_stride = p.head_stride;
            da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            da.positions   = static_cast<const std::int32_t*>(d_positions.p);
            da.batch       = b;
            da.query_heads = query_heads;
            da.kv_heads    = p.kv_heads;
            da.head_dim    = p.head_dim;
            da.ring        = p.ring;
            da.window      = int(config.sliding_window);
            da.splits      = splits;
            da.scale       = 1.0f;
            da.partial     = partial;
            if (q8) {
                da.out_q = attn.rows;
            } else {
                da.out = static_cast<__nv_bfloat16*>(attn_x.data);
            }
            kernels::decode_attention(da, stream);
            Tensor o = workspace->alloc(DType::BF16, {hidden, b});
            if (q8) {
                project_q8(attn, p.output, b, o);
            } else {
                project(attn_x, p.output, o);
            }
            const bool last = li + 1 == layers.size();
            __nv_bfloat16* next = nullptr;
            if (last && kept_rows) {
                next = static_cast<__nv_bfloat16*>(row_hidden.p);
            } else if (!q8) {
                next = static_cast<__nv_bfloat16*>(x.data);
            }
            const bool guess_next = guess_call && !last && layers[li + 1].moe;
            guess_scale           = guess_next ? layers[li + 1].router_scale : nullptr;
            block_tail(p, h, b, o, last ? final_norm : layers[li + 1].input_norm, next,
                       q8 ? &xq : nullptr);
            guess_scale = nullptr;
            if (guess_next) {
                guess(layers[li + 1]);
                guessed = true;
            }
            spine_tap(li, h, 0, b, 0);
        }
        if (ahead_call) { ahead->join(stream); }
        if (guessed) {
            // The last read-ahead joins the main stream (a captured graph ends joined).
            CUDA_CHECK(cudaEventRecord(guess_done, guess_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, guess_done, 0));
            guess_pending = false;
        }
        if (spine && !verifying) {
            // A decode step's rows continue their sequences' lanes (a verification's wait for
            // commit()), at most commit_rows a call.
            const int step = int(std::min(options.sequences, kSpineRows));
            for (int at = 0; at < b; at += step) {
                const int n = std::min(step, b - at);
                spine->commit_rows(
                    Tensor(static_cast<std::int32_t*>(d_sequences.p) + at, DType::I32, {n}),
                    Tensor(static_cast<std::int32_t*>(d_positions.p) + at, DType::I32, {n}),
                    std::uint32_t(at), stream);
            }
        }
        const auto* final_rows =
            static_cast<const __nv_bfloat16*>(kept_rows ? row_hidden.p : x.data);
        if (q8) {
            head_logits_q8(xq, b, b);
        } else {
            head_logits(final_rows, b, 0);
        }
        if (drafting() && !verifying) {
            kernels::copy_rows(final_rows, nullptr, static_cast<__nv_bfloat16*>(anchor_hidden.p),
                               static_cast<const std::int32_t*>(d_sequences.p), b, hidden, stream);
        }
    }

    // Runs `body` from the graph of `key`: eagerly the first time, so every kernel is loaded
    // before the capture, then captured and replayed.
    template <typename Body>
    void run_graph(std::map<std::uint32_t, GraphEntry>& table, std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = table[key];
        if (!entry.warmed) {
            body();
            entry.warmed = true;
            return;
        }
        if (!entry.executable.ready()) {
            // Its kernels release their dependents early (pdl::arch_enter_glue), so the captured
            // launches become programmatic dependents on an sm_90+ device.
            entry.definition.capture(stream, [&] {
                const pdl::ArchScope dependents;
                body();
            });
            entry.executable.instantiate(entry.definition);
        }
        entry.executable.launch(stream);
    }

    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens) {
        const int b = int(sequences.size());
        if (b <= 0 || std::uint32_t(b) > options.sequences || tokens.size() != sequences.size() ||
            b > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("gemma4 decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences) {
                throw std::invalid_argument("gemma4 decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("gemma4 decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1, false); }
        for (int i = 0; i < b; ++i) {
            // A held sequence keeps the rows this step overwrites.
            const std::uint32_t s = sequences[i];
            if (hold_base[s] == kNoHold) { continue; }
            const std::uint32_t index = positions[s] - hold_base[s];
            if (index < hold_rows) {
                copy_held(s, positions[s], index, true);
            } else {
                hold_base[s] = kNoHold;
            }
        }
        stage(tokens, pos, seq);
        // Steps of more rows than the vector kernels take launch without a graph: their kernels
        // run long enough for the launches to keep ahead.
        if (b <= gguf::kMaxVectorColumns) {
            run_graph(graphs, std::uint32_t(b), [&] { decode_body(b); });
        } else {
            decode_body(b);
        }
        for (int i = 0; i < b; ++i) {
            positions[sequences[i]] += 1;
            if (drafting()) { anchored[sequences[i]] = 1; }
        }
    }

    // ---- Speculative rounds ------------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}) {
        const int n = int(sequences.size());
        if (options.draft_tokens == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("gemma4 verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("gemma4 verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > gguf::kMaxVectorColumns) {
            throw std::invalid_argument("gemma4 verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        verify_starts.assign(n, 0);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            const std::uint32_t w = row_widths[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("gemma4 verify: invalid sequence");
            }
            if (positions[s] + w > options.max_context) {
                throw std::invalid_argument("gemma4 verify: context capacity exceeded");
            }
            verify_starts[j] = at;
            for (std::uint32_t i = 0; i < w; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        for (int j = 0; j < n; ++j) {
            back(sequences[j], positions[sequences[j]] + row_widths[j], false);
        }
        stage(tokens, pos, seq);
        run_graph(graphs, 16 + std::uint32_t(rows), [&] { decode_body(rows, true); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("gemma4 commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("gemma4 commit: invalid row");
            }
            positions[s] += kept[j];
            if (spine) {
                // The kept rows' taps (the sequence's from its first row) into its lane.
                spine->commit(spine->lane(s), positions[s] - kept[j],
                              std::uint32_t(verify_starts[j]), kept[j], stream);
                continue;
            }
            // The anchor's hidden state: the row of the last token kept.
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<__nv_bfloat16*>(anchor_hidden.p) + std::int64_t(s) * hidden,
                static_cast<const __nv_bfloat16*>(row_hidden.p) +
                    std::int64_t(verify_starts[j] + kept[j] - 1) * hidden,
                std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, stream));
            anchored[s] = 1;
        }
        verify_widths.clear();
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::span<std::int32_t> out, std::uint32_t steps,
               std::span<const ops::SamplingConfig> configs = {},
               std::span<const std::int32_t> lengths = {}, std::span<std::uint32_t> extents = {}) {
        const int n = int(sequences.size());
        if (!drafting() || n <= 0 || n > gguf::kMaxVectorColumns ||
            anchors.size() != sequences.size() || steps < 1 || steps > options.draft_tokens ||
            out.size() < std::size_t(n) * steps ||
            (!extents.empty() && extents.size() != sequences.size()) ||
            (!configs.empty() && (configs.size() != sequences.size() ||
                                  lengths.size() != sequences.size()))) {
            throw std::invalid_argument("gemma4 draft: invalid call");
        }
        // Sampled only when a row samples: an all-greedy chain keeps the argmax graphs.
        const bool sampled = options.sampled_drafts &&
                             std::any_of(configs.begin(), configs.end(),
                                         [](const ops::SamplingConfig& c) {
                                             return c.temperature > 0.0F;
                                         });
        if (sampled) {
            auto* host_configs = static_cast<ops::SamplingConfig*>(h_draft_sampling->data());
            auto* host_keys    = reinterpret_cast<std::int32_t*>(
                static_cast<std::byte*>(h_draft_sampling->data()) +
                gguf::kMaxVectorColumns * sizeof(ops::SamplingConfig));
            for (int j = 0; j < n; ++j) {
                ops::SamplingConfig c   = configs[j];
                c.presence_penalty      = 0.0F;
                c.frequency_penalty     = 0.0F;
                c.token_counts          = nullptr;
                c.token_mask            = nullptr;
                c.token_mask_stride     = 0;
                c.non_finite_token      = 0;
                host_configs[j]         = c;
                for (std::uint32_t i = 0; i < steps; ++i) {
                    host_keys[i * n + j] = lengths[j] + std::int32_t(i) + 1;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_draft_configs.p, host_configs,
                                       std::size_t(n) * sizeof(ops::SamplingConfig),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_draft_keys.p, host_keys, std::size_t(n) * steps * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        std::vector<std::int32_t> pos(n), seq(n), keys(n);
        for (int j = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || !anchored[s] || positions[s] == 0) {
                throw std::invalid_argument("gemma4 draft: the sequence has no anchor state");
            }
            // The chain runs at the anchor's position and sees the keys before it.
            pos[j]  = std::int32_t(positions[s]);
            keys[j] = std::int32_t(positions[s]) - 1;
            seq[j]  = std::int32_t(s);
        }
        stage(anchors, pos, seq, keys);
        const bool score = draft_logprobs.p && !extents.empty() && steps > 1;
        const float floor = score ? std::log(options.draft_min_p) : 0.0F;
        const std::uint32_t key = std::uint32_t(score) << 17 | std::uint32_t(sampled) << 16 |
                                  std::uint32_t(n) << 8 | steps;
        // A single-device chain for one row can skip each successor without a host round trip.
        // Capture each successor before the parent capture begins. Eager, multi-row and divided
        // heads score the same drafts and cut each row when the result reaches the host.
        std::vector<DecodeGraphDefinition> tails;
        if (score && n == 1 && !divided_draft_head && options.cuda_graphs) {
            GraphEntry& entry = draft_graphs[key];
            if (entry.warmed && !entry.executable.ready()) {
                tails.resize(steps - 1);
                for (std::uint32_t i = 1; i < steps; ++i) {
                    tails[i - 1].capture(stream, [&] {
                        const pdl::ArchScope dependents;
                        draft_body(n, steps, sampled, score, i, i + 1);
                    });
                }
            }
        }
        run_graph(draft_graphs, key, [&] {
            draft_body(n, steps, sampled, score, 0, tails.empty() ? steps : 1);
            for (std::size_t i = 0; i < tails.size(); ++i) {
                tails[i].append_if(stream, [&](cudaGraphConditionalHandle handle) {
                    ops::mtp_continue_if(Tensor(draft_logprobs.p, DType::FP32, {int(i + 1)}),
                                         floor, handle, stream);
                });
            }
        });
        auto* host = static_cast<std::int32_t*>(h_drafts->data());
        CUDA_CHECK(cudaMemcpyAsync(host, d_drafts.p, std::size_t(n) * steps * 4,
                                   cudaMemcpyDeviceToHost, stream));
        const float* confidence = nullptr;
        if (score) {
            CUDA_CHECK(cudaMemcpyAsync(host_draft_logprobs->data(), draft_logprobs.p,
                                       std::size_t(n) * (steps - 1) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            confidence = static_cast<const float*>(host_draft_logprobs->data());
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (int j = 0; j < n; ++j) {
            std::uint32_t length = steps;
            if (confidence) {
                for (std::uint32_t i = 0; i + 1 < steps; ++i) {
                    const float p = confidence[i * n + j];
                    if (!std::isfinite(p) || p <= floor) {
                        length = i + 1;
                        break;
                    }
                }
            }
            if (!extents.empty()) { extents[j] = length; }
            for (std::uint32_t i = 0; i < steps; ++i) {
                out[j * steps + i] = i < length ? host[i * n + j] : 0;
            }
        }
    }

    // The assistant's chain over n rows: anchors, positions, sequences and key limits staged, and
    // for a `sampled` chain its configs and keys.
    void draft_body(int n, int steps, bool sampled, bool score, int first_step, int past_step) {
        workspace->reset();
        auto scope        = workspace->scope();
        const int a       = draft_hidden;
        auto* hidden_in   = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(n) * hidden * 2).data);
        auto* embedding   = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * hidden * 4).data);
        auto* stem        = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(n) * 2 * hidden * 2).data);
        auto* h           = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * a * 4).data);
        const DraftRows x = alloc_draft_rows(a, n);
        auto* draft_logits = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(n) * vocab * 2).data);
        if (first_step == 0) {
            kernels::copy_rows(static_cast<const __nv_bfloat16*>(anchor_hidden.p),
                               static_cast<const std::int32_t*>(d_sequences.p), hidden_in, nullptr,
                               n, hidden, stream);
        }
        const auto* ids = first_step == 0 ? static_cast<const std::int32_t*>(d_tokens.p)
                                          : static_cast<const std::int32_t*>(d_drafts.p) +
                                                (first_step - 1) * n;
        for (int step = first_step; step < past_step; ++step) {
            embed(n, embedding, ids);
            kernels::stem_rows(embedding, hidden_in, n, hidden, stem, stream);
            Tensor stem_h(h, DType::FP32, {a, n});
            ops::detail::gguf_linear(Tensor(stem, DType::BF16, {2 * hidden, n}), pre_projection,
                                     stem_h, *workspace, stream);
            kernels::rms_norm(h, draft_layers.front().input_norm, a, n, draft_eps, x.bf16, stream,
                              x.q8.rows);
            for (std::size_t li = 0; li < draft_layers.size(); ++li) {
                draft_layer(li, n, h, x);
            }
            // x now holds the final-normed rows: the head's argmax is the draft.
            if (divided_draft_head) {
                divided_draft_head->project(
                    x.q8.base, gguf::vector_activation_bytes(a, n), n, draft_logits, rank_streams(),
                    [&](std::size_t, const void* input, const Weight& piece, int, float*,
                        __nv_bfloat16* out, cudaStream_t on) {
                        gguf::VectorOutput o;
                        o.bf16          = out;
                        o.column_stride = piece.n;
                        gguf::vector_product(ops::detail::gguf_type(piece.qtype), piece.qdata,
                                             row_bytes(piece), piece.n, a, input, n, o, on);
                    });
            } else {
                Tensor out(draft_logits, DType::BF16, {vocab, n});
                project_draft(x, draft_head, n, out);
            }
            auto* drafted = static_cast<std::int32_t*>(d_drafts.p) + std::int64_t(step) * n;
            const Tensor logits(draft_logits, DType::BF16, {vocab, n});
            Tensor tokens(drafted, DType::I32, {n});
            Tensor logprobs;
            if (score && step + 1 < steps) {
                logprobs = Tensor(static_cast<float*>(draft_logprobs.p) + step * n, DType::FP32, {n});
            }
            if (sampled) {
                const Tensor keys(static_cast<std::int32_t*>(d_draft_keys.p) +
                                      std::int64_t(step) * n,
                                  DType::I32, {n});
                ops::sample(logits, tokens, draft_domain,
                            static_cast<const ops::SamplingConfig*>(d_draft_configs.p), keys,
                            ops::kSamplePurposeDecode, *workspace, stream);
                if (logprobs.data) {
                    ops::target_logprobs(logits, tokens, draft_domain, logprobs, stream);
                }
            } else if (logprobs.data) {
                ops::argmax_logprobs(logits, nullptr, draft_domain, tokens, logprobs, *workspace, stream);
            } else {
                ops::argmax(logits, tokens, draft_domain, stream);
            }
            ids = drafted;
            if (step + 1 < steps) {
                Tensor next(hidden_in, DType::BF16, {hidden, n});
                project_draft(x, post_projection, n, next);
            }
        }
    }

    // Rows of width k that the assistant's matrices multiply: q8_1 for the vector kernels, or, with a
    // BF16 matrix, BF16 rows (as q8_rows()).
    struct DraftRows {
        Q8Act q8;
        __nv_bfloat16* bf16 = nullptr;
    };
    DraftRows alloc_draft_rows(int k, int n) {
        DraftRows x;
        if (draft_bf16) {
            x.bf16 =
                static_cast<__nv_bfloat16*>(workspace->alloc_bytes(std::size_t(n) * k * 2).data);
        } else {
            x.q8 = alloc_q8(k, n);
        }
        return x;
    }
    void project_draft(const DraftRows& x, const Weight& w, int n, Tensor& out) {
        if (x.bf16 == nullptr) {
            project_q8(x.q8, w, n, out);
        } else {
            project(Tensor(x.bf16, DType::BF16, {w.k, n}), w, out);
        }
    }

    // Block `li` of the assistant over its residual h; x holds the block's normalized input and
    // receives the next block's (after the last, the final-normed rows).
    void draft_layer(std::size_t li, int n, float* h, const DraftRows& x) {
        const DraftLayer& d = draft_layers[li];
        const LayerPlan& t  = layers[d.target];
        const int a         = draft_hidden;
        auto scope          = workspace->scope();
        const int q_floats  = query_heads * d.head_dim;
        Tensor qb           = workspace->alloc(DType::BF16, {q_floats, n});
        project_draft(x, d.query, n, qb);
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * q_floats * 4).data);
        kernels::QkvArgs qa;
        qa.qkv         = static_cast<const __nv_bfloat16*>(qb.data);
        qa.tokens      = n;
        qa.query_heads = query_heads;
        qa.kv_heads    = 0; // the queries only
        qa.head_dim    = d.head_dim;
        qa.q_norm      = d.q_norm;
        qa.eps         = draft_eps;
        qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
        qa.inv_freq    = static_cast<const float*>(d.full ? inv_freq_full.p : inv_freq_sliding.p);
        qa.q_scale     = d.full ? full_query_scale : 1.0f;
        qa.q_out       = q;
        kernels::qkv_post(qa, stream);
        turn_queries(t, q, n);
        const int splits = d.full ? decode_splits_full : decode_splits_sliding;
        auto* partial    = static_cast<float*>(
            workspace->alloc_bytes(kernels::decode_attention_workspace_floats(
                                       n, query_heads, d.head_dim, splits) * 4).data);
        const DraftRows attn = alloc_draft_rows(q_floats, n);
        kernels::DecodeAttentionArgs da;
        da.q           = q;
        set_caches(da, t);
        da.k_norm      = t.k_norm;
        da.rope        = static_cast<const float2*>(rope_full.p);
        da.rope_pairs  = int(config.rotary_pairs_full);
        da.seq_stride  = t.seq_stride;
        da.head_stride = t.head_stride;
        da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        da.positions   = static_cast<const std::int32_t*>(d_keys.p);
        da.batch       = n;
        da.query_heads = query_heads;
        da.kv_heads    = t.kv_heads;
        da.head_dim    = d.head_dim;
        da.ring        = t.ring;
        da.window      = int(config.sliding_window);
        da.splits      = splits;
        da.scale       = 1.0f;
        da.partial     = partial;
        da.out         = attn.bf16;
        da.out_q       = attn.q8.rows;
        kernels::decode_attention(da, stream);
        Tensor o = workspace->alloc(DType::BF16, {a, n});
        project_draft(attn, d.output, n, o);
        const DraftRows mlp_x = alloc_draft_rows(a, n);
        kernels::AttnResidualArgs residual;
        residual.h        = h;
        residual.o        = static_cast<const __nv_bfloat16*>(o.data);
        residual.w_post   = d.post_attention_norm;
        residual.hidden   = a;
        residual.tokens   = n;
        residual.eps      = draft_eps;
        residual.ffn_norm = d.ffn_norm;
        residual.mlp_in   = mlp_x.bf16;
        residual.mlp_q    = mlp_x.q8.rows;
        kernels::attn_residual(residual, stream);
        Tensor middle = workspace->alloc(DType::BF16, {draft_width, n});
        if (mlp_x.bf16 == nullptr) {
            geglu_q8(mlp_x.q8, d.gate_up, n, middle);
        } else {
            geglu(Tensor(mlp_x.bf16, DType::BF16, {a, n}), d.gate_up, middle);
        }
        Tensor dense = workspace->alloc(DType::BF16, {a, n});
        project(middle, d.down, dense);
        kernels::FfnCombineArgs combine;
        combine.h         = h;
        combine.hidden    = a;
        combine.tokens    = n;
        combine.eps       = draft_eps;
        combine.dense     = static_cast<const __nv_bfloat16*>(dense.data);
        combine.w_post    = d.post_ffn_norm;
        combine.scalar    = d.layer_scalar;
        combine.next_norm = li + 1 < draft_layers.size() ? draft_layers[li + 1].input_norm
                                                         : draft_final_norm;
        combine.next_out  = x.bf16;
        combine.next_q    = x.q8.rows;
        kernels::ffn_combine(combine, stream);
    }

    void warm_up() {
        // The prompt route once (kernels load at first launch), then each decode batch's graph. A
        // DSpine drafter derives its table first.
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16), 2);
        forward(0, prompt, 1);
        if (vision) {
            // The tower's routes on one unit of a 70-token image and on two (video frames).
            const int grid_w = 30, grid_h = 21, per_unit = grid_w * grid_h;
            const VisionConfig& vc = *model.vision_config();
            for (int units = 1; units <= 2 && std::uint32_t(units * per_unit) <= vision->max_patches();
                 ++units) {
                auto scope         = workspace->scope();
                const std::size_t values = std::size_t(units) * per_unit * vc.patch_features();
                const std::size_t tokens = std::size_t(units) * per_unit / vc.patches_per_token();
                auto* io                 = static_cast<__nv_bfloat16*>(
                    workspace->alloc_bytes(std::max(values, tokens * std::size_t(hidden)) * 2)
                        .data);
                CUDA_CHECK(cudaMemsetAsync(io, 0, values * 2, stream));
                vision->encode(io, units, grid_w, grid_h, io, *workspace, stream);
            }
        }
        if (drafting()) {
            // The assistant's (a greedy and a sampled chain) and the verification's kernels,
            // eagerly.
            const std::uint32_t s = 0;
            std::vector<std::int32_t> drafts(options.draft_tokens);
            std::uint32_t extent;
            draft({&s, 1}, std::vector<std::int32_t>{2}, drafts, options.draft_tokens, {}, {},
                  {&extent, 1});
            ops::SamplingConfig sampler;
            sampler.temperature       = 1.0F;
            const std::int32_t length = std::int32_t(positions[s]);
            draft({&s, 1}, std::vector<std::int32_t>{2}, drafts, options.draft_tokens, {&sampler, 1},
                  {&length, 1}, {&extent, 1});
            std::vector<std::int32_t> tokens(verify_drafts + 1, 2);
            verify({&s, 1}, tokens);
            const std::uint32_t one = 1;
            commit({&s, 1}, {&one, 1});
            anchored[0] = 0;
        }
        if (spine) {
            // The drafter at every width once, and the verification's kernels, eagerly.
            const std::uint32_t s     = 0;
            const std::int32_t anchor = 2;
            for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                std::vector<std::int32_t> drafts(k);
                std::vector<float> confidence(k);
                draft({&s, 1}, {&anchor, 1}, k, drafts, confidence);
            }
            std::vector<std::int32_t> tokens(verify_drafts + 1, 2);
            verify({&s, 1}, tokens);
            const std::uint32_t one = 1;
            commit({&s, 1}, {&one, 1});
        }
        positions[0] = 0;
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> tokens;
        for (std::uint32_t b = 1; b <= std::min<std::uint32_t>(options.sequences, 8); ++b) {
            // With the KV page pool, only the batches whose sequences it holds at once; the others
            // capture while serving.
            if (pages && !pages->reserve(b - 1, 1, stream)) { break; }
            sequences.push_back(b - 1);
            tokens.push_back(2);
            for (int pass = 0; pass < 2; ++pass) { // eagerly, then captured
                decode(sequences, tokens);
                for (const std::uint32_t s : sequences) { positions[s] = 0; }
            }
        }
        std::fill(anchored.begin(), anchored.end(), 0);
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        if (pages) {
            for (std::uint32_t s = 0; s < options.sequences; ++s) { pages->trim(s, 0); }
        }
        if (delivery) {
            // Drained, so warm-up deliveries and their asynchronous prefetches stay out of the
            // request counters, and the cache starts from the routing profile rather than the
            // warm-up's routes. Runtime readers use the same mutex and report request work only.
            delivery->drain();
            delivery->prime(options.expert_profile ? &*options.expert_profile : nullptr);
            std::lock_guard lock(expert_stats_mutex);
            expert_startup_stats = delivery->stats();
        }
    }

    // A sliding block's ring buffers of one sequence, (start, bytes): F16 K and V, or a quantized
    // cache's K codes, K scales, V codes and V scales.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const LayerPlan& p,
                                                                    std::uint32_t sequence) const {
        if (!kv.quantized()) {
            const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
            return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                    {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
        }
        const auto at = [&](const kernels::KvPlaneView& v, bool scales) {
            const std::int64_t seq = scales ? v.scale_seq : v.code_seq;
            return std::pair{(scales ? v.scales : v.codes) + sequence * seq, std::size_t(seq)};
        };
        return {at(p.kq, false), at(p.kq, true), at(p.vq, false), at(p.vq, true)};
    }

    // A held sequence's rows of `position`'s slot in every sliding block's rings: into the hold
    // buffers' row `index`, or back from it.
    void copy_held(std::uint32_t sequence, std::uint32_t position, std::uint32_t index, bool save) {
        for (const LayerPlan& p : layers) {
            if (p.full) { continue; }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                const std::size_t head = rings[i].second / std::size_t(p.kv_heads);
                const std::size_t row  = head / std::size_t(p.ring);
                if (row == 0) { continue; }
                auto* ring = rings[i].first + std::size_t(position % std::uint32_t(p.ring)) * row;
                auto* kept = static_cast<std::uint8_t*>(p.held[i].p) +
                             (std::size_t(sequence) * hold_rows + index) * p.kv_heads * row;
                if (save) {
                    CUDA_CHECK(cudaMemcpy2DAsync(kept, row, ring, head, row, std::size_t(p.kv_heads),
                                                 cudaMemcpyDeviceToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(ring, head, kept, row, row, std::size_t(p.kv_heads),
                                                 cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) { throw std::logic_error("gemma4: an executor without checkpoints"); }
        for (const LayerPlan& p : layers) {
            if (p.full) { continue; }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                auto* kept = static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second;
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first, save ? rings[i].first : kept,
                                           rings[i].second, cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (spine) {
            spine->copy_lane(spine->lane(sequence, save ? 0 : 1), spine->lane(sequence, save ? 1 : 0),
                             stream);
        }
    }

    // A full-attention block's row buffers of one sequence, (start, bytes per row, bytes between
    // heads): F16 values, or a quantized plane's codes and scales.
    struct FullRows {
        std::uint8_t* base;
        std::size_t row, head;
    };
    std::vector<FullRows> full_rows(const LayerPlan& p, std::uint32_t sequence) const {
        if (!kv.quantized()) {
            const std::size_t head = std::size_t(p.head_stride) * sizeof(__half);
            return {{static_cast<std::uint8_t*>(p.v.p) + sequence * head * p.kv_heads,
                     std::size_t(p.head_dim) * sizeof(__half), head}};
        }
        const kernels::KvPlaneView& v = p.vq;
        return {{v.codes + sequence * v.code_seq, std::size_t(v.code_row), std::size_t(v.code_head)},
                {v.scales + sequence * v.scale_seq, std::size_t(v.scale_row), std::size_t(v.scale_head)}};
    }

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The full-attention rows of `tokens` positions.
    [[nodiscard]] std::uint64_t full_bytes(std::uint32_t tokens) const {
        std::uint64_t bytes = 0;
        for (const LayerPlan& p : layers) {
            if (!p.full) { continue; }
            for (const FullRows& r : full_rows(p, 0)) {
                bytes += std::uint64_t(p.kv_heads) * tokens * r.row;
            }
        }
        return bytes;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        std::uint64_t bytes = full_bytes(position);
        for (const LayerPlan& p : layers) {
            if (p.full) { continue; }
            for (const auto& ring : ring_buffers(p, 0)) { bytes += ring.second; }
        }
        return bytes + (spine ? spine->image_bytes(position) : 0);
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, then the rings (from or to its checkpoint with `checkpoint`) and the
    // full-attention rows past them below `position`.
    void copy_image(std::uint32_t sequence, std::uint32_t position, std::span<std::byte* const> pages,
                    std::size_t page_bytes, bool save, bool checkpoint,
                    std::size_t first_page = 0) {
        if (page_bytes == 0 || pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("gemma4 image: pages do not hold the image");
        }
        std::size_t at = 0;
        const auto copy = [&](std::uint8_t* device, std::size_t bytes) {
            while (bytes > 0) {
                const std::size_t in_page = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host           = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else if (save) {
                    CUDA_CHECK(cudaMemcpyAsync(host, device, in_page, cudaMemcpyDeviceToHost, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(device, host, in_page, cudaMemcpyHostToDevice, stream));
                }
                device += in_page;
                bytes -= in_page;
                at += in_page;
            }
        };
        const auto full = [&](const LayerPlan& p, std::size_t begin, std::size_t end) {
            for (const FullRows& r : full_rows(p, sequence)) {
                for (int h = 0; h < p.kv_heads; ++h) {
                    copy(r.base + h * r.head + begin * r.row, (end - begin) * r.row);
                }
            }
        };
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            for (const LayerPlan& p : layers) {
                if (p.full) { full(p, begin, begin + kImageBlockTokens); }
            }
        }
        for (const LayerPlan& p : layers) {
            if (p.full) {
                full(p, whole, position);
                continue;
            }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                std::uint8_t* device =
                    checkpoint ? static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second
                               : rings[i].first;
                copy(device, rings[i].second);
            }
        }
        if (spine) { spine->copy_image(spine->lane(sequence, checkpoint ? 1 : 0), position, copy); }
    }

    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page) {
        const std::uint32_t position = at != nullptr ? at->position : positions.at(sequence);
        copy_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
        return {position};
    }

    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes) {
        if (image.position > options.max_context) {
            throw std::invalid_argument("gemma4 load_image: invalid image");
        }
        back(sequence, image.position, false);
        copy_image(sequence, image.position, pages, page_bytes, false, false);
        positions.at(sequence)  = image.position;
        image_floors.loaded(sequence);
        ring_floor.at(sequence) = image.position;
        hold_base.at(sequence)  = kNoHold;
        if (drafting()) { anchored[sequence] = 0; }
    }

    void snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
        copy_rings(sequence, true);
        out.position = positions[sequence];
    }

    void restore(std::uint32_t sequence, const SequenceSnapshot& from) {
        copy_rings(sequence, false);
        positions[sequence]  = from.position;
        image_floors.lower(sequence, from.position);
        ring_floor[sequence] = from.position;
        hold_base[sequence]  = kNoHold;
        if (drafting()) { anchored[sequence] = 0; }
    }

    // A position's window lies in the rings while the sequence has written fewer positions past
    // it than the rings hold beyond the window and a round's drafts, and the rings held the
    // window before it when they last came whole; rings without those slots get back the rows
    // that the decode steps since hold() overwrote. The full-attention rows are kept by position.
    // The assistant's hidden is the last token's, so it drafts again after the next prompt.
    bool rewind(std::uint32_t sequence, std::uint32_t tokens) {
        const std::uint32_t at = positions.at(sequence);
        const std::int64_t slack = std::int64_t(ring) - std::int64_t(config.sliding_window) -
                                   std::int64_t(verify_drafts);
        if (tokens > at || at - tokens < ring_floor[sequence]) { return false; }
        if (std::int64_t(tokens) > slack) {
            const std::uint32_t base = hold_base[sequence];
            if (base == kNoHold || at - tokens < base) { return false; }
            for (std::uint32_t p = at - tokens; p < at; ++p) {
                copy_held(sequence, p, p - base, false);
            }
        }
        positions[sequence] = at - tokens;
        image_floors.lower(sequence, at - tokens);
        hold_base[sequence] = kNoHold;
        if (drafting()) { anchored[sequence] = 0; }
        return true;
    }

    std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position, bool held) const {
        if (position < ring_floor.at(sequence) || position > positions.at(sequence)) { return 0; }
        const std::int64_t slack = std::int64_t(ring) - std::int64_t(config.sliding_window) -
                                   std::int64_t(verify_drafts);
        std::uint32_t reach = slack > 0 ? std::uint32_t(slack) : 0;
        const std::uint32_t base = held ? position : hold_base[sequence];
        if (hold_rows != 0 && base != kNoHold && position >= base &&
            position - base < hold_rows) {
            reach = std::max(reach, base + hold_rows - position);
        }
        return reach;
    }

    // The sequence may return to its current position (rewind()) for its next kHoldRows decode
    // steps; release_hold() ends that.
    void hold(std::uint32_t sequence) {
        if (hold_rows != 0) { hold_base.at(sequence) = positions.at(sequence); }
    }
    void release_hold(std::uint32_t sequence) { hold_base.at(sequence) = kNoHold; }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, options)) {}

Executor::~Executor() = default;

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    const auto& tower = impl_->vision;
    return ExecutorMemory{.kv_bytes            = impl_->kv_bytes,
                          .kv_backed_bytes     = impl_->kv_backed.load(std::memory_order_relaxed),
                          .kv_grows            = impl_->growing,
                          .kv_pages          = impl_->pages ? impl_->pages->pages() : 0,
                          .kv_page_bytes     = impl_->pages ? impl_->pages->page_bytes() : 0,
                          .kv_page_positions = impl_->pages ? impl_->pages->positions(0) : 0,
                          .workspace_bytes     = impl_->workspace_bytes + impl_->mask_full.bytes,
                          .vision_encode_bytes = tower ? tower->workspace_bytes() : 0,
                          .vision_owned_bytes  = tower ? tower->owned_bytes() : 0,
                          .dspine_bytes        = impl_->spine ? impl_->spine->device_bytes() +
                                                                    impl_->spine_embed.bytes
                                                              : 0,
                          .experts = impl_->delivery ? impl_->delivery->memory() : ExpertDeliveryMemory{}};
}

std::uint64_t Executor::shared_bytes() const noexcept { return impl_->shared; }

std::uint32_t Executor::shared_positions() const noexcept {
    const Impl& p = *impl_;
    if (p.shared == 0) { return 0; }
    const std::uint64_t whole = std::uint64_t(p.options.max_context) * p.options.sequences;
    const std::uint64_t held  = p.shared / p.context_position_bytes() / 256 * 256;
    return static_cast<std::uint32_t>(std::min(whole, held));
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return impl_->context_bytes(positions);
}

std::uint32_t Executor::backed_positions(std::uint32_t sequence) const {
    const auto& areas = impl_->sequence_areas;
    return areas.empty() ? 0 : areas.front()->backed.at(sequence);
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    return impl_->image_bytes(position);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    return impl_->save_image(sequence, at, pages, page_bytes, first_page);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->full_bytes(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    impl_->load_image(sequence, image, pages, page_bytes);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->rewind(sequence, tokens);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position,
                                     bool hold) const {
    return impl_->rewind_reach(sequence, position, hold);
}

void Executor::hold(std::uint32_t sequence) { impl_->hold(sequence); }

void Executor::release_hold(std::uint32_t sequence) { impl_->release_hold(sequence); }

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)  = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->ring_floor.at(sequence) = 0;
    impl_->hold_base.at(sequence)  = Impl::kNoHold;
    if (impl_->drafting()) { impl_->anchored.at(sequence) = 0; }
    if (!keep_pages) { impl_->release(sequence); }
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->pages->reserve(sequence, tokens, impl_->stream);
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    impl_->trim_pages(sequence, tokens);
}


std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::warm_up() { impl_->warm_up(); check_experts(); }

void Executor::check_experts() const { if (impl_->delivery) { impl_->delivery->check(); } }
ExpertDeliveryStats Executor::expert_stats() const {
    if (!impl_->delivery) { return {}; }
    std::lock_guard lock(impl_->expert_stats_mutex);
    return impl_->delivery->stats() - impl_->expert_startup_stats;
}
ExpertRouteCounts Executor::expert_totals() const {
    return impl_->delivery ? impl_->delivery->totals() : ExpertRouteCounts{};
}
std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string();
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::span<const ChunkMedia> media,
                       std::uint32_t state_at, runtime::VisionEmbeddingCache* media_cache) {
    impl_->forward(sequence, tokens, logit_rows, media, {}, state_at, media_cache);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    impl_->forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), {}, lengths);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) { impl_->forward_pieces(pieces); }

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    impl_->score(sequence, tokens, first_row, take);
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->span_tokens != 0 ? impl_->span_tokens : impl_->options.prefill_chunk;
}

bool Executor::vision() const noexcept { return impl_->vision_media; }

double Executor::last_media_seconds() const {
    if (!impl_->media_timed) { return 0.0; }
    CUDA_CHECK(ninfer::wait_for_event(impl_->media_end));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, impl_->media_begin, impl_->media_end));
    return double(ms) / 1000.0;
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    impl_->decode(sequences, tokens);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (rows == 0 || rows > kMaxLogitRows) {
        throw std::invalid_argument("gemma4 logits: invalid row count");
    }
    return Tensor(impl_->logits_bf16.p, DType::BF16,
                  {impl_->vocab, static_cast<std::int32_t>(rows)});
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts; }

bool Executor::can_draft(std::uint32_t sequence) const {
    if (impl_->spine) { return impl_->positions.at(sequence) > 0; }
    return impl_->drafting() && impl_->anchored.at(sequence) != 0 &&
           impl_->positions.at(sequence) > 0;
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::span<std::int32_t> drafts,
                     std::uint32_t steps, std::span<const ops::SamplingConfig> configs,
                     std::span<const std::int32_t> lengths, std::span<std::uint32_t> extents) {
    impl_->draft(sequences, anchors, drafts, steps, configs, lengths, extents);
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> samplers) {
    impl_->draft(sequences, anchors, k, drafts, confidence, samplers);
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    impl_->verify(sequences, tokens, widths);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    impl_->commit(sequences, kept);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    impl_->snapshot(sequence, out);
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    impl_->restore(sequence, from);
}

} // namespace ninfer::models::gemma4
