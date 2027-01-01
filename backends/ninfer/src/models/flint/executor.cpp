#include "models/flint/executor.h"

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
#include "models/flint/cpu_experts.h"
#include "models/divided_head.h"
#include "models/dspine/runtime.h"
#include "models/expert_bank_formats.h"
#include "models/expert_matrix_scratch.h"
#include "models/kv_page_pool.h"
#include "models/sealed_sequences.h"
#include "models/weight_read_ahead.h"
#include "models/flint/kernels.h"
#include "ops/kv_cache/row128_rotate.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear_policy.h"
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
#include <utility>
#include <vector>

namespace ninfer::models::flint {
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
        throw std::invalid_argument("flint: projection parts are not one stored parent");
    }
    return ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs)).weight;
}

// The matrices of `ids`: one when they are rows of one stored parent, else each on its own (a
// mixed-format GGUF stores a block's Q, K and V in different formats).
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
// KV heads), `position_bytes` a position. Owned whole, or, beside an elastic expert cache, a
// growable region whose rows are backed only as far as their owner has reached (Impl::back), so
// the expert cache holds the rest of the device until then.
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
    bool full = false, rope = false, moe = false;
    int qkv_rows = 0;
    std::vector<Weight> qkv; // one [Q; K; V] parent, or the parts of a mixed-format block
    // The dense MLP's, or a MoE block's shared expert's, [gate; up] parent and down rows.
    Weight output, gate_up, down;
    std::optional<Weight> up; // where a GGUF stores the gate and up rows in two formats
    int width = 0;
    const float *input_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *sinks = nullptr;
    // MoE.
    int delivery_layer = -1;
    const float* router = nullptr;
    DeviceBuffer tables; // pointers: [E] gate, [E] up, [E] gate_up, [E] down
    bool gate_up_aligned16 = true, down_aligned16 = true;
    // Expert parallelism: rank r's tables (r > 0) in its device memory, entries of the experts it
    // holds (`tables` holds rank 0's); the other entries are null.
    std::vector<DeviceBuffer> peer_tables;
    // Expert parallelism: rank r's [E] INT32 flags of the experts it holds, on its device, and
    // their count.
    std::vector<DeviceBuffer> expert_held;
    std::vector<int> expert_held_count;
    // The F16 K and V caches: [sequences][kv heads][slots][D]. A quantized run's full block
    // (kv_format.h) stores its rows' codes and scales instead, K then V, each [sequences][kv
    // heads][slots][bytes of a row], seen by the kernels through k_plane and v_plane. A sealed
    // run's keeps its pages in k_codes and v_codes, a row a sequence, beside its edge store
    // (models/sealed_sequences.h).
    KvArea k, v;
    KvArea k_codes, k_scales, v_codes, v_scales;
    KvPlaneView k_plane, v_plane;
    DeviceBuffer edges;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0; // elements of a cache (and of its staging)
    // The checkpoint of every sequence's rings, or of its edge store in a sealed full block
    // (snapshot()), allocated with the cache: K, then V.
    std::vector<DeviceBuffer> checkpoint;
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
    int hidden = 0, query_heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, ring = 0,
        global_slots = 0, window = 0;
    // A prompt chunk's sliding-window attention needs the window before it and the chunk itself:
    // a ring of prefill_ring slots that every sequence's chunks share, one block at a time
    // (staging_k/v), while each sequence keeps only its last `ring` (the window) positions.
    int prefill_ring = 0;
    // The most drafts a verification takes per sequence: the drafter's or a context lookup's.
    std::uint32_t verify_drafts = 0;
    DeviceBuffer staging_k, staging_v;
    KvArea mask_full; // a prompt chunk's full-attention mask, [rows][full_slots]
    // The full blocks' KV storage. A quantized one's prompt chunk attends over F16 rows: one
    // sequence's full-attention keys and values, [kv heads][global_slots][D], decoded from a
    // block's planes up to the chunk's end (the chunk's own rows after they are stored), the
    // staging that a block after it decodes into again. Decode rows go through the workspace.
    KvFormat kv;
    KvArea full_stage_k, full_stage_v;
    DeviceBuffer d_identity; // 0, 1, ...: a decode call's row r takes staging slot r
    // A sealed run's full blocks (kv.sealed()): their calls, and 0, kv_heads, 2 kv_heads, ...: the
    // slots that lay a call's staged keys and values out row by row.
    models::SealedSequences sealed;
    DeviceBuffer d_row_slots;
    // Beside an elastic expert cache, the full blocks' caches (a row per sequence and KV head) and
    // the prompt chunk's mask grow as far as the sequences reach: the expert cache gives memory
    // back when they need it and takes it again when a sequence is reset.
    bool growing = false;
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
    std::vector<KvArea*> sequence_areas, chunk_areas;
    std::atomic<std::uint64_t> kv_backed{0};
    std::uint64_t kv_fixed = 0; // the caches' bytes that do not grow
    // Where the sequences' full-attention caches cannot all reach max_context, the device bytes they
    // share (ExecutorOptions::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    float eps = 1e-6f;
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the full blocks'
    // areas, which give their granules back to it before it goes. It takes the place of growing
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
    // The head divided over the ranks for calls of up to kMaxVectorColumns columns
    // (divide_head()); null keeps it whole on rank 0.
    std::unique_ptr<models::DividedHead> divided_head;
    mutable std::mutex expert_stats_mutex;
    ExpertDeliveryStats expert_startup_stats;
    Weight embedding, head;
    const float* final_norm = nullptr;
    DeviceBuffer inv_freq;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came from a prompt, a checkpoint or an
    // image: they hold the window before it and what the sequence wrote since (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    // Device staging: tokens, positions, sequences for up to max(prefill_chunk, sequences) rows. A
    // branch pass's rows: d_slots, the position whose cache slot each takes; d_starts, its branch's
    // first row.
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots, d_starts;
    DeviceBuffer route_done; // kernels::route_select's block count
    // A decode call's shared expert runs on branch_stream beside its routed experts (experts()).
    cudaStream_t branch_stream = nullptr;
    cudaEvent_t branch_fork = nullptr, branch_done = nullptr;
    // A one-row decode call's read-ahead of each MoE block's likely experts into L2
    // (ops/moe_expert_prefetch.h): the block before writes the block's router input guessed from
    // its output (FfnCombineArgs::guess_x); on guess_stream the block's router scores it, and once
    // the block's QKV product is done its guess_budget best experts are read beside its attention.
    // 0: off (host or disk experts, expert parallelism, an L2 that holds fewer than two, or the
    // weight read-ahead below, which takes its place).
    int guess_budget = 0;
    cudaStream_t guess_stream = nullptr;
    cudaEvent_t guess_fork = nullptr, guess_done = nullptr;
    DeviceBuffer guess_x, guess_logits, guess_ids;
    // A guess runs on guess_stream that the main stream has not joined; guess_scale: the next
    // block's FFN norm while block_tail writes its guess.
    bool guess_pending       = false;
    const float* guess_scale = nullptr;
    // A decode call of up to its columns() rows reads each block's weights into the L2 cache ahead
    // of the kernels that take them (models/weight_read_ahead.h). Null with host or disk experts,
    // with expert parallelism, and on a device whose L2 cache is too small for it.
    std::unique_ptr<models::WeightReadAhead> ahead;
    std::unique_ptr<PinnedHostBuffer> h_staging;
    // Recorded after the staging copies: the next stage() rewrites the pinned buffer only once
    // the previous copies have read it (a prompt chunk that keeps no logits is not synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    std::unique_ptr<WorkspaceArena> workspace;
    std::size_t workspace_bytes = 0;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    // Decode graphs by row count, verification graphs by 16 + rows; a sealed run's of several
    // sequences, whose rows are calls of their own, by 32 + rows.
    std::map<std::uint32_t, GraphEntry> graphs;
    std::vector<std::uint32_t> verify_widths; // rows per sequence of the last verify()
    // The DSpine drafter's ring, table and features (ExecutorOptions::dspine): every pass stores
    // its taps of the rows it computes; a sequence's kept rows go into its lane.
    std::unique_ptr<dspine::Runtime> spine;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o)
        : model(m), device(d), options(o), config(m.config()) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("flint executor: invalid options");
        }
        if (device.size() != 1 && !model.expert_parallel()) {
            throw std::invalid_argument("Flint runs on one device, or divides its experts over "
                                        "several");
        }
        if (options.draft_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1 ||
            options.lookup_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1) {
            throw std::invalid_argument("flint executor: at most 7 drafts a round");
        }
        verify_drafts = std::max(options.draft_tokens, options.lookup_tokens);
        stream = device.stream;
        kv     = kv_format(options.kv_cache);
        // Beside an automatic cache of host or disk experts, the full-attention caches grow with
        // their sequences and the cache is elastic (ExpertDeliveryOptions::elastic).
        const int device_id = device.rank(0).device;
        growing = !model.expert_banks().empty() && !options.expert_cache_bytes &&
                  !options.kv_page_budget_bytes && vmm::granularity(device_id) != 0;
        hidden      = int(config.hidden_size);
        query_heads = int(config.num_attention_heads);
        kv_heads    = int(config.num_key_value_heads);
        head_dim    = int(config.head_dim);
        vocab       = int(config.vocab_size);
        window      = int(config.sliding_window);
        eps         = config.rms_norm_eps;
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        if (!model.expert_banks().empty() && !options.dspine &&
            options.prefill_chunk > std::uint32_t(gguf::kMaxVectorColumns)) {
            span_capacity = std::uint32_t(std::min<std::uint64_t>(
                options.max_context, std::uint64_t(kSpanChunks) * options.prefill_chunk));
            if (span_capacity <= options.prefill_chunk) { span_capacity = 0; }
        }
        // A verification writes a round's drafts past the window before keeping only some: the
        // ring holds them without overwriting a key the window still needs.
        ring         = int(round_up(config.sliding_window + verify_drafts, 256));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        positions.assign(options.sequences, 0);
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        const auto& w = model.weights();
        embedding     = native_weight(model.weight(w.token_embedding).view);
        head          = matrix(model, {w.output_head});
        final_norm    = fp32(model, w.final_norm, hidden);
        if (!ops::detail::gguf_or_bf16(embedding.qtype) || !ops::detail::gguf_or_bf16(head.qtype)) {
            throw std::invalid_argument("Flint runs GGUF block and BF16 matrices");
        }
        // The token table is only read row by row.
        bf16_rows = head.qtype == QType::BF16;
        if (options.dspine && (model.dspine() == nullptr || options.draft_tokens == 0 ||
                               options.draft_tokens + 1 > model.dspine()->config().block_size)) {
            throw std::invalid_argument("flint executor: DSpine drafting needs the model's drafter "
                                        "and 1 to its block less one drafts a round");
        }
        {
            // The rotation of the sliding-window blocks, as the reference computes it in FP32.
            std::vector<float> freq(head_dim / 2);
            for (std::size_t i = 0; i < freq.size(); ++i) {
                freq[i] = float(1.0 / std::pow(double(config.rope_theta),
                                               double(2 * i) / double(head_dim)));
            }
            inv_freq = DeviceBuffer(freq.size() * 4);
            inv_freq.copy_from_host(freq.data(), freq.size() * 4);
        }
        const int sequences = int(options.sequences);
        const std::size_t row_f16 = std::size_t(head_dim) * sizeof(__half);
        if (kv.sealed()) {
            sealed = models::SealedSequences(kv.storage, geometry(), sequences, global_slots);
        }
        {
            // The caches are sized up front for every sequence's whole context: refuse with the
            // numbers rather than fail inside an allocation. Counted here: what grows with the
            // context or the sequences; the reserve covers the rest of the workspace, the CUDA
            // graphs (some captured while serving) and a margin.
            std::size_t needed = 0;
            const std::size_t f16_row = 2 * row_f16, full_row = full_row_bytes();
            const bool pooled         = options.kv_page_budget_bytes != 0;
            const std::size_t granule = pooled ? vmm::granularity(device_id) : 0;
            if (pooled && granule != 0) {
                needed += options.kv_page_budget_bytes / granule * granule;
            }
            // Sequences that share their full-attention caches' room need one whole context of
            // them (ExecutorOptions::share_context).
            const std::size_t full_sequences = sharing() ? 1 : std::size_t(sequences);
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const std::size_t heads = std::size_t(kv_heads) * std::size_t(sequences);
                const std::size_t copies = options.checkpoints ? 2 : 1;
                needed += config.full_attention[i]
                              ? (pooled ? 0
                                        : std::size_t(global_slots) * full_row *
                                              std::size_t(kv_heads) * full_sequences)
                              : copies * std::size_t(ring) * f16_row * heads;
                if (config.full_attention[i] && kv.sealed()) {
                    needed += copies * models::SealedSequences::edge_bytes(geometry()) *
                              std::size_t(sequences);
                }
            }
            needed += std::size_t(prefill_ring) * 2 * kv_heads * row_f16;
            if (!kv.sealed()) { needed += std::size_t(options.prefill_chunk) * global_slots * 2; }
            if (kv.quantized()) { needed += std::size_t(global_slots) * kv_heads * f16_row; }
            if (options.dspine) {
                needed += dspine::Runtime::planned_bytes(*model.dspine(), DType::FP32,
                                                         spine_options());
            }
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t reserve = start_reserve();
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Flint: the KV cache, checkpoints, prompt buffers and drafter state of " +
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
            p.full = config.full_attention[i];
            p.rope = config.rope[i];
            p.moe  = lw.moe.has_value();
            p.qkv  = matrices(model, {lw.attention.query, lw.attention.key, lw.attention.value});
            for (const Weight& part : p.qkv) { p.qkv_rows += part.n; }
            p.output     = matrix(model, {lw.attention.output});
            p.input_norm = fp32(model, lw.input_norm, hidden);
            p.ffn_norm   = fp32(model, lw.ffn_norm, hidden);
            p.q_norm     = fp32(model, lw.attention.query_norm, head_dim);
            p.k_norm     = fp32(model, lw.attention.key_norm, head_dim);
            p.sinks      = fp32(model, lw.attention.sinks, query_heads);
            if (!p.moe) {
                set_gate_up(p, *lw.mlp_gate, *lw.mlp_up);
                p.down    = matrix(model, {*lw.mlp_down});
                p.width   = int(config.intermediate_size);
            } else {
                const MoeWeights& mw = *lw.moe;
                const int e = int(config.num_experts), width = int(config.moe_intermediate_size);
                set_gate_up(p, mw.shared_gate, mw.shared_up);
                p.down    = matrix(model, {mw.shared_down});
                p.width   = int(config.shared_intermediate_size);
                p.router  = fp32(model, mw.router, e * hidden);
                if (model.expert_residency() == ExpertResidency::Device) {
                    // The tables of the rank's experts `held` (ascending ids), in that order in the two banks.
                    const auto bank_tables = [&](WeightId gate_up_id, std::optional<WeightId> up_id,
                                                 WeightId down_id,
                                                 std::span<const std::uint32_t> held) {
                        const Weight gate_up = matrix(model, {gate_up_id});
                        const Weight down    = matrix(model, {down_id});
                        const std::optional<Weight> up =
                            up_id ? std::optional(matrix(model, {*up_id})) : std::nullopt;
                        p.set_banks(gate_up, up ? &*up : nullptr, down);
                        const auto table =
                            models::expert_table(p, gate_up.qdata, up ? up->qdata : nullptr,
                                                 down.qdata, e, width, hidden, held);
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
                        p.tables = bank_tables(*mw.gate_up, mw.up, *mw.down, all);
                    } else {
                        p.peer_tables.resize(device.size());
                        p.expert_held.resize(device.size());
                        p.expert_held_count.resize(device.size());
                        for (std::size_t r = 0; r < device.size(); ++r) {
                            const auto held = model.experts_held(i - config.dense_layers, r);
                            RankBinding bind(device, r);
                            (r == 0 ? p.tables : p.peer_tables[r]) = bank_tables(
                                mw.gate_up_shares.at(r),
                                mw.up_shares.empty() ? std::nullopt
                                                     : std::optional(mw.up_shares.at(r)),
                                mw.down_shares.at(r), held);
                            std::vector<std::int32_t> flags(std::size_t(e), 0);
                            for (const std::uint32_t x : held) { flags[x] = 1; }
                            p.expert_held[r] = DeviceBuffer(flags.size() * sizeof(std::int32_t));
                            p.expert_held[r].copy_from_host(flags.data(),
                                                     flags.size() * sizeof(std::int32_t));
                            p.expert_held_count[r] = int(held.size());
                        }
                    }
                } else {
                    p.delivery_layer    = int(i - config.dense_layers);
                    const auto& bank    = model.expert_banks()[std::size_t(p.delivery_layer)];
                    p.set_banks(bank);
                }
                bf16_rows = bf16_rows || p.bf16_experts();
                if (!p.experts_supported(width, hidden, options.nvfp4_a4)) {
                    throw std::invalid_argument(
                        "Flint: no integer expert kernel for these expert formats");
                }
            }
            std::vector<const Weight*> block{&p.output, &p.gate_up, &p.down};
            if (p.up) { block.push_back(&*p.up); }
            for (const Weight& m : p.qkv) { block.push_back(&m); }
            for (const Weight* m : block) {
                if (!ops::detail::gguf_or_bf16(m->qtype)) {
                    throw std::invalid_argument("Flint runs GGUF block and BF16 matrices");
                }
                bf16_rows = bf16_rows || m->qtype == QType::BF16;
            }
            p.slots       = p.full ? global_slots : ring;
            p.ring        = p.full ? 0 : ring;
            p.head_stride = std::int64_t(p.slots) * head_dim;
            p.seq_stride  = p.head_stride * kv_heads;
            const bool grows         = growing && p.full;
            const KvPagePool* pooled = p.full ? pages.get() : nullptr;
            if (p.full && kv.quantized()) {
                // A row per (sequence, KV head) in each of the four areas, as the F16 caches.
                const auto plane = [&](KvArea& codes, KvArea& scales, KvCoding coding,
                                       bool rotated) {
                    const std::size_t code = kv_code_bytes(coding), scale = kv_scale_bytes(coding);
                    codes  = KvArea(std::size_t(sequences), kv_heads, std::size_t(p.slots) * code,
                                    code, grows, device_id, pooled);
                    scales = KvArea(std::size_t(sequences), kv_heads, std::size_t(p.slots) * scale,
                                    scale, grows, device_id, pooled);
                    kv_bytes += codes.bytes + scales.bytes;
                    KvPlaneView view;
                    view.codes      = static_cast<std::uint8_t*>(codes.p);
                    view.scales     = static_cast<std::uint8_t*>(scales.p);
                    view.code_row   = std::int64_t(code);
                    view.scale_row  = std::int64_t(scale);
                    view.code_head  = std::int64_t(codes.row_bytes);
                    view.scale_head = std::int64_t(scales.row_bytes);
                    view.code_seq   = view.code_head * kv_heads;
                    view.scale_seq  = view.scale_head * kv_heads;
                    view.coding     = coding;
                    view.rotated    = rotated;
                    return view;
                };
                p.k_plane = plane(p.k_codes, p.k_scales, kv.key, kv.rotated_keys);
                p.v_plane = plane(p.v_codes, p.v_scales, kv.value, false);
            } else if (p.full && kv.sealed()) {
                for (const bool values : {false, true}) {
                    KvArea& area = values ? p.v_codes : p.k_codes;
                    area         = KvArea(std::size_t(sequences), 1, sealed.sequence_bytes(values),
                                          sealed.position_bytes(values), grows, device_id, pooled);
                    kv_bytes += area.bytes;
                }
                p.edges = DeviceBuffer(sealed.edge_bytes() * std::size_t(sequences));
                p.edges.fill(0);
                kv_bytes += p.edges.bytes;
            } else {
                for (KvArea* area : {&p.k, &p.v}) {
                    *area = KvArea(std::size_t(sequences), kv_heads,
                                   std::size_t(p.head_stride) * sizeof(__half), row_f16, grows,
                                   device_id, pooled);
                    kv_bytes += area->bytes;
                }
            }
            if (options.checkpoints) {
                // Sized up front with the cache, so a configuration that cannot hold them is refused
                // at startup instead of failing a request's first checkpoint.
                for (const auto& ring : ring_buffers(p, 0)) {
                    p.checkpoint.emplace_back(ring.second * std::size_t(sequences));
                    kv_bytes += p.checkpoint.back().bytes;
                }
            }
            layers.push_back(std::move(p));
        }
        {
            const std::size_t staging = std::size_t(prefill_ring) * kv_heads * row_f16;
            staging_k = DeviceBuffer(staging);
            staging_v = DeviceBuffer(staging);
            staging_k.fill(0);
            staging_v.fill(0);
            kv_bytes += 2 * staging;
            if (!kv.sealed()) {
                mask_full = KvArea(1, 1, std::size_t(options.prefill_chunk) * global_slots * 2,
                                   std::size_t(options.prefill_chunk) * 2, growing, device_id);
            }
            if (kv.quantized()) {
                for (KvArea* area : {&full_stage_k, &full_stage_v}) {
                    *area = KvArea(1, kv_heads, std::size_t(global_slots) * row_f16, row_f16,
                                   growing, device_id);
                }
            }
            std::vector<std::int32_t> identity(ops::kMaximumDecodeRows);
            std::iota(identity.begin(), identity.end(), 0);
            d_identity = DeviceBuffer(identity.size() * 4);
            d_identity.copy_from_host(identity.data(), identity.size() * 4);
            if (kv.sealed()) {
                std::vector<std::int32_t> slots(
                    std::max<std::size_t>(options.prefill_chunk, ops::kMaximumDecodeRows));
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    slots[i] = std::int32_t(i) * kv_heads;
                }
                d_row_slots = DeviceBuffer(slots.size() * 4);
                d_row_slots.copy_from_host(slots.data(), slots.size() * 4);
            }
        }
        const int sms = device.multiprocessor_count();
        // Upper bounds: a step uses as many as its keys fill (a tile of 16 each), so the sliding
        // window's 513 keys take 16 splits of two tiles and a long full-attention context fills a
        // wave of the kernel.
        decode_splits_full    = std::clamp(2 * sms / std::max(1, kv_heads), 1, 128);
        decode_splits_sliding = 16;
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        d_slots     = DeviceBuffer(rows * 4);
        d_starts    = DeviceBuffer(rows * 4);
        route_done             = DeviceBuffer(4);
        route_done.fill();
        grouped     = grouped_state();
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        CUDA_CHECK(cudaStreamCreateWithFlags(&branch_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&branch_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&branch_done, cudaEventDisableTiming));
        staged      = std::make_unique<CudaCompletionEvent>(device);
        logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2);
        for (LayerPlan& p : layers) {
            for (KvArea* area : full_areas(p)) { sequence_areas.push_back(area); }
        }
        if (!kv.sealed()) { chunk_areas.push_back(&mask_full); }
        if (kv.quantized()) {
            chunk_areas.push_back(&full_stage_k);
            chunk_areas.push_back(&full_stage_v);
        }
        kv_fixed = kv_bytes;
        if (growing || pages) {
            for (KvArea* area : sequence_areas) { kv_fixed -= area->bytes; }
        }
        if (pages) {
            // Each sequence's rows of every full block's areas, now that they hold their places.
            for (KvArea* area : sequence_areas) {
                for (std::uint32_t o = 0; o < options.sequences; ++o) {
                    pages->add(o, area->region, std::size_t(o) * area->rows * area->row_bytes,
                               std::uint32_t(area->rows), area->row_bytes, area->position_bytes,
                               std::uint32_t(area->row_bytes / area->position_bytes));
                }
            }
            pages->require_sequence("Flint");
            kv_fixed += std::uint64_t(pages->pages()) * pages->page_bytes();
            kv_bytes = kv_fixed;
        }
        kv_backed       = kv_fixed;
        span_tokens     = plan_span();
        span_borrow     = growing && span_tokens != 0;
        workspace_bytes = plan_workspace() +
                          (span_tokens != 0 && !span_borrow ? span_buffers(span_tokens) : 0);
        {
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (options.prefill_chunk < kFullChunk &&
                workspace_bytes + launch_reserve() + growable() > free_bytes) {
                throw InsufficientMemory(
                    "Flint: the workspace of " + std::to_string(workspace_bytes >> 20) +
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
        plan_ahead();
        plan_guess();
        if (!model.expert_banks().empty()) { plan_delivery(); }
    }

    // The DSpine drafter's state: a lane per sequence and one per checkpoint; a prompt chunk's
    // kept rows (the last window of them; with several sequences, every row of a pass of their
    // pieces) or a decode or verification call's rows of taps; and proposals for up to eight
    // sequences at once, which a decode step of more rows commits eight at a time.
    static constexpr std::uint32_t kSpineRows = 8;
    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const dspine::Config& c     = model.dspine()->config();
        const std::uint32_t window  = dspine::ring_capacity(c, options.max_context);
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk : std::min(options.prefill_chunk, window),
            std::uint32_t(decode_rows()));
        const ops::detail::GgufShape shape{head.qtype, head.n, head.k};
        o.head_bytes = ops::detail::gguf_project_workspace_bytes(
            {&shape, 1}, 1, static_cast<std::int32_t>(o.draft_tokens * o.draft_rows));
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // The drafter reads the target's token rows (its GGUF embedding, as the first block does) and
    // its head as FP32 logits, on rank 0.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(vocab);
        target.layers = config.num_hidden_layers;
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            ops::detail::table_rows(embedding, static_cast<const std::int32_t*>(ids.data), ids.ne[0],
                                    static_cast<__nv_bfloat16*>(rows.data), hidden, on);
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            ops::detail::GgufProduct product;
            product.weight   = &head;
            product.f32      = static_cast<float*>(logits.data);
            product.f32_rows = vocab;
            ops::detail::gguf_project(x, {&product, 1}, work, on);
        };
        spine = std::make_unique<dspine::Runtime>(*model.dspine(), std::move(target),
                                                  spine_options());
    }

    // Tap `li` of the drafter, when it reads that block's output: rows [first, first + n) of the
    // residual h [T][H] into feature columns [0, n).
    void store_tap(std::size_t li, const float* h, int first, int n) {
        if (!spine || n <= 0) { return; }
        const int tap = spine->tap_of(std::uint32_t(li));
        if (tap < 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(h) + std::int64_t(first) * hidden, DType::FP32,
                                {hidden, n}),
                         0, stream);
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
               std::uint64_t(config.moe_layers()) * config.num_experts * 4 * sizeof(void*) +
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

    void plan_delivery() {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.expert_banks()) { sources.push_back(bank.delivery); }
        // One whole-layer bank at least (the transport adds a second where memory allows).
        const auto bank     = expert_bank_bytes();
        const auto metadata = delivery_metadata();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const auto cache = options.expert_cache_bytes.value_or(0);
        // The caches that grow later need their memory too: the elastic cache gives it back. Where
        // the sequences' full-attention caches cannot all reach max_context, they share the room
        // there is beside the headroom, the prompt chunk's areas and a span's borrowed rows, when it
        // holds one sequence's whole context: the Engine core admits a request when the rows of its
        // prompt and output fit beside the running requests' (runtime/engine/shared_context.h).
        if (bank + metadata + cache + unbacked() + launch_reserve() > free) {
            const std::uint64_t kept = bank + metadata + cache + launch_reserve() + kKvHeadroom +
                                       chunk_unbacked() +
                                       (span_borrow ? span_buffers(span_tokens) : 0);
            if (sharing() && free > kept && context_bytes(std::uint32_t(global_slots)) <= free - kept) {
                shared   = free - kept;
                kv_bytes = kv_fixed + shared;
            } else {
                throw InsufficientMemory("Flint: expert delivery needs " +
                    std::to_string((bank + metadata + cache) >> 20) + " MiB beside " +
                    std::to_string(growable() >> 20) + " MiB for the growing caches and " +
                    std::to_string(launch_reserve() >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading after workspace allocation; "
                    "lower --max-concurrency or --max-context");
            }
        }
        ExpertDeliveryOptions transport;
        transport.pair_capacity = options.prefill_chunk * config.top_k_experts;
        transport.top_k         = config.top_k_experts;
        transport.cache_bytes   = options.expert_cache_bytes;
        // A growing cache's next positions come from the headroom before the expert cache has to
        // give memory back.
        transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
        transport.elastic         = growing;
        transport.disk            = options.expert_disk;
        transport.map             = options.expert_map;
        transport.device_waits    = options.cuda_graphs;
        const float dma_share     = options.expert_dma_share.value_or(0.0F);
        if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
            throw std::invalid_argument("Flint: the DMA share must be 0..1 and CPU threads 0..256");
        }
        std::vector<CpuExpertLayer> cpu_layers;
        bool computes = false;
        for (const auto& bank : model.expert_banks()) {
            cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                  std::int64_t(bank.gate_up_row_bytes),
                                  std::int64_t(bank.down_row_bytes), bank.split, bank.up_type,
                                  std::int64_t(bank.up_row_bytes)});
            computes = computes || CpuExperts::computes(cpu_layers.back(), hidden,
                                                        int(config.moe_intermediate_size));
        }
        if (computes && dma_share < 1) {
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

    // The startup check's room for the workspace and the CUDA graphs: 1.5 GiB at the full
    // 2048-token chunk; a narrower chunk keeps the least its workspace takes and then checks the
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

    // ---- KV storage ----------------------------------------------------------------------------

    // Bytes of one (sequence, KV head)'s position in a full block: K and V.
    [[nodiscard]] std::size_t full_row_bytes() const {
        if (kv.sealed()) {
            return (models::SealedSequences::position_bytes(kv.storage, geometry(), false) +
                    models::SealedSequences::position_bytes(kv.storage, geometry(), true)) /
                   std::size_t(kv_heads);
        }
        if (!kv.quantized()) { return 2 * std::size_t(head_dim) * sizeof(__half); }
        return std::size_t(kv_code_bytes(kv.key) + kv_scale_bytes(kv.key) +
                           kv_code_bytes(kv.value) + kv_scale_bytes(kv.value));
    }

    [[nodiscard]] ops::AttentionHeadGeometry geometry() const {
        return {.head_dim = head_dim, .query_heads = query_heads, .kv_heads = kv_heads};
    }

    // A full block's areas, by position: the F16 caches, the quantized planes or the sealed pages;
    // none for a sliding block.
    [[nodiscard]] std::vector<KvArea*> full_areas(LayerPlan& p) const {
        if (!p.full) { return {}; }
        if (kv.sealed()) { return {&p.k_codes, &p.v_codes}; }
        if (!kv.quantized()) { return {&p.k, &p.v}; }
        return {&p.k_codes, &p.k_scales, &p.v_codes, &p.v_scales};
    }
    [[nodiscard]] std::vector<const KvArea*> full_areas(const LayerPlan& p) const {
        std::vector<const KvArea*> out;
        for (KvArea* area : full_areas(const_cast<LayerPlan&>(p))) { out.push_back(area); }
        return out;
    }

    // Stores F16 rows [src_first, src_first + rows) of a block's staging (head stride
    // src_head_stride) into its planes: slot dst_first + r of `sequence`, or with `slots` and
    // `sequences` (a decode call) row r's.
    void store_rows(const LayerPlan& p, const __half* k, const __half* v,
                    std::int64_t src_head_stride, int src_first, int rows, int dst_first,
                    int sequence, const std::int32_t* slots, const std::int32_t* sequences) {
        for (const auto& [src, plane] : {std::pair{k, p.k_plane}, std::pair{v, p.v_plane}}) {
            kernels::KvStoreArgs store;
            store.src             = src;
            store.src_head_stride = src_head_stride;
            store.src_first       = src_first;
            store.dst_slots       = slots;
            store.dst_first       = dst_first;
            store.sequences       = sequences;
            store.sequence        = sequence;
            store.rows            = rows;
            store.heads           = kv_heads;
            store.dst             = plane;
            kernels::kv_store(store, stream);
        }
    }

    struct PassPiece; // below

    // ---- Sealed full blocks
    // -----------------------------------------------------------------------

    [[nodiscard]] static models::SealedSequences::Layer sealed_layer(const LayerPlan& p) {
        return {.keys   = static_cast<std::uint8_t*>(p.k_codes.p),
                .values = static_cast<std::uint8_t*>(p.v_codes.p),
                .edges  = static_cast<std::uint8_t*>(p.edges.p)};
    }

    // Seals the pages that `sequence`'s rows [first, end) completed, once a decode step or a
    // verification's kept rows are the sequence's.
    void seal_rows(std::uint32_t sequence, std::uint32_t first, std::uint32_t end) {
        if (!kv.sealed() || first / kPagedKVPageSize == end / kPagedKVPageSize) { return; }
        std::vector<models::SealedSequences::Layer> full;
        for (const LayerPlan& p : layers) {
            if (p.full) { full.push_back(sealed_layer(p)); }
        }
        sealed.seal(full, sequence, first, end, stream);
    }

    // A call of `rows` rows over a sealed full block: queries [rows][query heads][D] in FP32 and
    // the staged keys and values [rows][KV heads][D] in F16.
    [[nodiscard]] models::SealedSequences::Call sealed_call(const LayerPlan& p, float* q, __half* k,
                                                            __half* v, int width, int batch) const {
        models::SealedSequences::Call call;
        call.queries     = Tensor(q, DType::FP32, {head_dim, query_heads, width, batch});
        call.keys        = Tensor(k, DType::FP16, {head_dim, kv_heads, width, batch});
        call.values      = Tensor(v, DType::FP16, {head_dim, kv_heads, width, batch});
        call.width       = width;
        call.batch       = batch;
        call.scale       = 1.0f / std::sqrt(float(head_dim));
        call.terms.sinks = p.sinks;
        return call;
    }

    // A prompt piece's rows over its sequence's sealed cache: the rows it keeps in one call, then
    // each branch's in its own, which continues the sequence from them. `out` is null in a pass
    // that stores its rows alone.
    void sealed_piece(const LayerPlan& p, const PassPiece& pc, float* q, __half* k, __half* v,
                      const std::int32_t* d_pos, std::span<const std::uint32_t> branches,
                      std::uint32_t shared, __nv_bfloat16* out) {
        const auto run = [&](int row, int width, bool branch) {
            if (width == 0) { return; }
            auto call      = sealed_call(p, q + std::int64_t(row) * query_heads * head_dim,
                                         k + std::int64_t(row) * kv_heads * head_dim,
                                         v + std::int64_t(row) * kv_heads * head_dim, width, 1);
            call.positions = d_pos + row;
            call.sequences = static_cast<const std::int32_t*>(d_identity.p) + pc.sequence;
            call.branch    = branch;
            call.out = out == nullptr ? nullptr : out + std::int64_t(row) * query_heads * head_dim;
            const auto layer = sealed_layer(p);
            sealed.attend(layer, call, *workspace, stream);
            if (!branch && width <= kPagedKVPageSize) {
                const std::uint32_t first = pc.first + std::uint32_t(row);
                sealed.seal({&layer, 1}, pc.sequence, first, first + std::uint32_t(width), stream);
            }
        };
        int row = branches.empty() ? pc.t : int(shared);
        run(0, row, false);
        for (const std::uint32_t width : branches) {
            run(row, int(width), true);
            row += int(width);
        }
    }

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

    // Beside an elastic expert cache, whether the sequences may share their full-attention caches'
    // room (ExecutorOptions::share_context).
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

    // The device bytes a sequence's full-attention caches take backed to `positions`, to the
    // 256-position tile that holds them as back() maps them (all global_slots at most): the granules its rows reach, each
    // once, for the sequence whose rows reach the most.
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

    // One position of one sequence in every full-attention area.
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
        const std::size_t g     = a.region.granule();
        const std::uint32_t was = a.backed[owner];
        a.backed[owner]         = positions;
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
    // rows (and with `chunk`, the prompt chunk's mask) are backed up to the 256-slot tile that
    // holds `end`, the expert cache giving memory back when the device keeps less than
    // launch_reserve() beside them. Outside capture.
    void back(std::uint32_t sequence, std::uint32_t end, bool chunk) {
        if (pages) {
            if (!pages->reserve(sequence, end, stream)) {
                throw InsufficientMemory("Flint: the KV page pool has no pages left for " +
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
                throw InsufficientMemory("Flint: no device memory left to grow the KV cache to " +
                                         std::to_string(positions) + " positions");
            }
        }
        count_backed();
    }

    // A reset sequence's rows go back to the device, the prompt mask to what the longest remaining
    // sequence reaches, and the expert cache takes what is free beyond its headroom.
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

    std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

    ~Impl() {
        if (delivery || growing) { ninfer::wait_for_stream(stream); }
        for (std::size_t r = 1; r < expert_peers.size(); ++r) {
            if (expert_peers[r].stream == nullptr) { continue; }
            RankBinding bind(device, r);
            ninfer::wait_for_stream(expert_peers[r].stream);
            expert_peers[r].workspace.reset();
            cudaStreamDestroy(expert_peers[r].stream);
        }
        divided_head.reset();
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
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- Workspace -----------------------------------------------------------------------------

    static constexpr int kHeadRows = 64; // LM-head columns per FP32 plane pass

    // Rows of a decode or verification call: a decode step of every sequence (up to
    // ops::kMaximumDecodeRows), a verification of up to kMaxVectorColumns.
    [[nodiscard]] int decode_rows() const {
        return std::max<int>(std::min<int>(int(options.sequences), ops::kMaximumDecodeRows),
                             std::min<int>(gguf::kMaxVectorColumns, int(verify_drafts) + 1));
    }

    std::size_t plan_workspace() const {
        const std::size_t t = max_moe_tokens();
        const std::size_t h = hidden;
        const std::size_t q_floats = std::size_t(query_heads) * head_dim;
        std::size_t qkv_rows = 0, width = 0, gguf_scratch = 0;
        for (const LayerPlan& p : layers) {
            qkv_rows = std::max<std::size_t>(qkv_rows, p.qkv_rows);
            width    = std::max<std::size_t>(width, p.width);
            std::vector<const Weight*> products{&p.output, &p.down};
            for (const Weight& part : p.qkv) { products.push_back(&part); }
            for (const Weight* m : products) {
                const ops::detail::GgufShape shape{m->qtype, m->n, m->k};
                gguf_scratch = std::max(gguf_scratch, ops::detail::gguf_project_workspace_bytes(
                                                          {&shape, 1}, 1, int(t)));
            }
            const ops::detail::GgufShape gu{p.gate_up.qtype, p.gate_up.n, p.gate_up.k};
            const ops::detail::GgufShape up =
                p.up ? ops::detail::GgufShape{p.up->qtype, p.up->n, p.up->k}
                     : ops::detail::GgufShape{};
            gguf_scratch = std::max(gguf_scratch, ops::detail::gguf_swiglu_workspace_bytes(
                                                      gu, p.up ? &up : nullptr, 1, int(t)));
        }
        const ops::detail::GgufShape hs{head.qtype, std::min<int>(head.n, vocab), head.k};
        gguf_scratch = std::max(gguf_scratch,
                                ops::detail::gguf_project_workspace_bytes({&hs, 1}, 1, kHeadRows));
        std::size_t bytes = 0;
        const auto add    = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        add(t * h * 4);              // residual
        add(t * h * 2);              // normalized input
        add(t * qkv_rows * 4);       // qkv FP32
        add(t * q_floats * 4);       // q
        add(t * q_floats * 4);       // attention out FP32
        add(t * q_floats * 2);       // attention out BF16
        add(t * h * 2);              // FFN input
        add(t * h * 4);              // router input
        add(t * width * 2);          // middle
        add(t * std::size_t(prefill_ring) * 2); // sliding-window mask
        add(t * 2 * 4);                          // its attention windows
        add(t * 2 * 4);                          // the full-attention mask's windows
        add(gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, int(t)));
        // The head runs after the final layer has released its expert scratch.
        const std::size_t plane = round_up(std::size_t(kHeadRows) * vocab * 4, kAlign);
        add(kHeadRows * h * 2);
        std::size_t moe = 0;
        {
            const std::size_t pairs = t * config.top_k_experts;
            const std::size_t w     = config.moe_intermediate_size;
            moe += round_up(pairs * 4, kAlign) * 2;                   // ids, weights
            moe += round_up(t * config.num_experts * 4, kAlign);      // logits
            moe += round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign);
            moe += round_up(pairs * w * 2, kAlign);
            const std::size_t vt = std::min<std::size_t>(t, CpuExperts::kMaxTokens);
            const std::size_t vp = vt * config.top_k_experts;
            const std::size_t vector =
                round_up(gguf::vector_activation_bytes(int(h), int(vt)), kAlign) +
                round_up(gguf::vector_activation_bytes(int(w), int(vp)), kAlign) +
                round_up(vt * h * 8, kAlign) +
                (std::any_of(layers.begin(), layers.end(), [](const auto& p) { return p.split; })
                     ? round_up(vp * w * 4, kAlign) // the gate rows of split banks
                     : 0);
            const std::size_t matrix =
                round_up(ExpertMatrixScratch::activation_bytes(int(h), int(w), int(pairs)), kAlign);
            const std::size_t products =
                round_up(ExpertMatrixScratch::product_bytes(h, w, pairs), kAlign);
            moe += std::max(vector, matrix + products);
            if (model.expert_parallel()) {
                // Rank 0's part: its pairs' ids and routing, and its fixed-point sum.
                moe +=
                    round_up(pairs * 4, kAlign) +
                    round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign) +
                    round_up(t * h * 8, kAlign);
            }
        }
        if (kv.quantized()) { // a decode call's F16 rows of a quantized full block
            add(std::size_t(decode_rows()) * 2 * kv_heads * head_dim * sizeof(__half));
        }
        if (kv.sealed()) { // a pass's staged rows and its attention
            add(t * 2 * kv_heads * head_dim * sizeof(__half));
            add(std::max(sealed.workspace_bytes(1, int(t)),
                         sealed.workspace_bytes(decode_rows(), 1)));
            add(std::size_t(decode_rows()) * q_floats * 2);
        }
        const std::size_t decode = kernels::decode_attention_workspace_floats(
            decode_rows(), query_heads, head_dim, std::max(decode_splits_full, decode_splits_sliding)) * 4;
        return bytes + std::max(moe, plane) + round_up(decode, kAlign) + gguf_scratch +
               (16u << 20);
    }

    // ---- Expert parallelism
    // ----------------------------------------------------------------------

    // The most tokens one MoE call takes: a prompt chunk, or a decode or verification call.
    [[nodiscard]] int max_moe_tokens() const {
        return std::max({int(options.prefill_chunk), int(options.sequences),
                         gguf::kMaxVectorColumns});
    }

    // The byte layout of a MoE call's packed input: the activation the experts read
    // (`quantized`, up to 8 tokens of GGUF experts: their q8_1 vector form; else BF16 [T][H]), then
    // the ids and weights, 256-aligned.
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
            round_up(ExpertMatrixScratch::activation_bytes(int(h), int(w), int(pairs)), kAlign) +
            round_up(ExpertMatrixScratch::product_bytes(h, w, pairs), kAlign);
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
        divide_head();
    }

    // Decode and verification calls of up to kMaxVectorColumns columns project the head divided
    // over the ranks, which otherwise wait for rank 0: each rank a range of its rows in proportion
    // to its copy bandwidth, where every other rank has room for its range beside a margin for the
    // CUDA graphs.
    void divide_head() {
        const int columns = gguf::kMaxVectorColumns;
        if (bf16_rows || !models::DividedHead::divides(head, device.size())) { return; }
        const auto speed        = rank_copy_bandwidth(device);
        const auto free         = rank_free_bytes(device);
        const std::size_t input = gguf::vector_activation_bytes(hidden, columns);
        double speeds           = 0;
        for (const double v : speed) { speeds += v; }
        // A rank's rows, an FP32 plane and two BF16 copies of them per column, and the input.
        for (std::size_t r = 1; r < device.size(); ++r) {
            const double rows = double(head.n) * speed[r] / speeds;
            const double need = rows * double(row_bytes(head) + 8 * columns) + double(input) +
                                double(kHeadRoom);
            if (double(free[r]) < need) { return; }
        }
        divided_head = std::make_unique<models::DividedHead>(device, head, row_bytes(head), speed,
                                                             input, columns);
    }
    static constexpr std::size_t kHeadRoom = std::size_t(512) << 20;

    // The [gate; up] parent of a dense MLP or a shared expert, or its two matrices where the GGUF
    // stores them in different formats.
    void set_gate_up(LayerPlan& p, WeightId gate, WeightId up) const {
        const Weight first = matrix(model, {gate}), second = matrix(model, {up});
        if (first.qtype == second.qtype) {
            p.gate_up = matrix(model, {gate, up});
            return;
        }
        p.gate_up = first;
        p.up      = second;
    }

    // The down product's matrix activation `act` (routing order) of a call's FP32 [gate; up] rows
    // `gu`: SwiGLU into it directly, or for a down type whose activation keeps F16 sums through the
    // BF16 plane `middle`, its rows scaled under the sums' limit and `weights` taking the
    // power-of-two factors.
    // `split`: the gate rows of every pair, then their up rows (ExpertBankFormats::split).
    void down_activation(const float* gu, int pairs, gguf::GgmlType down,
                         const gguf::MoeRouting& routing, __nv_bfloat16* middle, float* weights,
                         void* act, bool split, cudaStream_t on) const {
        const int width = int(config.moe_intermediate_size);
        if (!gguf::matrix_activation_f16_sums(down)) {
            kernels::swiglu_matrix(gu, pairs, width,
                                   gguf::moe_matrix_activation(down, width, options.nvfp4_a4),
                                   routing, act, on, split);
            return;
        }
        kernels::swiglu_rows(gu, pairs, width, middle, weights, on, split);
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(down, width, options.nvfp4_a4), middle, routing, pairs, 1,
            act, on);
    }

    // The FP32 product rows ([pairs][H], from `space`) of the pairs `routing` groups, x their
    // tokens' BF16 rows, `middle` room for the pairs' BF16 middles and `weights` as
    // down_activation() may scale them: each product by the integer matrix kernel of its block type,
    // or over BF16 rows (ops::bf16_expert_rows).
    float* expert_rows(const LayerPlan& p, const void* const* tables, const gguf::MoeTable& down,
                       const gguf::MoeRouting& routing, int max_active, const __nv_bfloat16* x,
                       int pairs, __nv_bfloat16* middle, float* weights, WorkspaceArena& space,
                       cudaStream_t on) {
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        void* act =
            space.alloc_bytes(ExpertMatrixScratch::activation_bytes(hidden, width, pairs)).data;
        // The [gate; up] rows, then in their place the down rows.
        auto* rows = static_cast<float*>(
            space.alloc_bytes(ExpertMatrixScratch::product_bytes(hidden, width, pairs)).data);
        for (const auto& bank : p.gate_up_products(width, pairs)) {
            const void* const* experts = tables + std::ptrdiff_t(bank.table) * e;
            if (bank.format == QType::BF16) {
                ops::bf16_expert_rows(experts, bank.rows, hidden, routing.bounds, routing.sorted,
                                      routing.active, routing.active_count, max_active, pairs, x, k,
                                      rows + bank.offset, on);
                continue;
            }
            gguf::quantize_moe_matrix_activation(
                gguf::moe_matrix_activation(bank.type, hidden, options.nvfp4_a4), x, routing, pairs,
                k, act, on);
            gguf::moe_matrix_product(
                bank.type,
                {experts, bank.row_bytes, bank.rows, hidden, p.gate_up_aligned16, options.nvfp4_a4},
                routing, max_active, pairs, true, act, rows + bank.offset, on);
        }
        if (p.down_format == QType::BF16) {
            kernels::swiglu_rows(rows, pairs, width, middle, nullptr, on, p.split);
            ops::bf16_expert_rows(tables + 3 * e, hidden, width, routing.bounds, routing.sorted,
                                  routing.active, routing.active_count, max_active, pairs, middle, 1,
                                  rows, on);
        } else {
            down_activation(rows, pairs, p.down_type, routing, middle, weights, act, p.split, on);
            gguf::moe_matrix_product(p.down_type, down, routing, max_active, pairs, true, act, rows,
                                     on);
        }
        return rows;
    }

    // The gate products of a vector call over split banks, which the up products then multiply by.
    float* gate_plane(const LayerPlan& p, int pairs, WorkspaceArena& space) const {
        if (!p.split) { return nullptr; }
        return static_cast<float*>(
            space.alloc_bytes(std::size_t(pairs) * config.moe_intermediate_size * 4).data);
    }

    // The BF16 middles of `routing`'s pairs on the vector kernels.
    void vector_middles(const LayerPlan& p, const gguf::MoeTable& gate, const gguf::MoeTable& up,
                        const gguf::MoeRouting& routing, int max_active, const void* act, int t,
                        float* gates, __nv_bfloat16* middle, int chunk, cudaStream_t on) const {
        const int k = int(config.top_k_experts);
        if (p.split) {
            gguf::moe_vector_swiglu_pair(p.gate_up_type, p.up_type, gate, up, routing, max_active,
                                         k, k, act, t, gates, middle, chunk, on);
        } else {
            gguf::moe_vector_swiglu(p.gate_up_type, gate, up, routing, max_active, k, k, act, t,
                                    middle, chunk, on);
        }
    }

    // Whether a call of t tokens runs block p's experts through the decode kernels.
    [[nodiscard]] bool grouped_experts(const LayerPlan& p, int t) const {
        return !p.split &&
               gguf::moe_grouped_supported(p.gate_up_type, p.down_type, hidden,
                                           int(config.moe_intermediate_size), t,
                                           int(config.top_k_experts), gguf::GateActivation::Silu);
    }
    [[nodiscard]] DeviceBuffer grouped_state() const {
        DeviceBuffer state(gguf::moe_grouped_state_bytes(int(config.top_k_experts),
                                                         int(config.moe_intermediate_size)));
        state.fill();
        return state;
    }

    // One rank's part of a MoE call of block `p`: the call's pairs routed to the experts the rank
    // holds (rank `rank` of LayerPlan::expert_held), through its `tables`, weighted into the
    // 2^-32 fixed-point sum `fixed` ([T][H]). Up to 8 tokens read the call's q8_1 activation
    // `act`, wider calls its BF16 rows `x` (a wide vector call, vector_call(), quantizes them as
    // rank 0 does). The F16-sum guards may scale `weights` in place. Each contribution is the one
    // a single device computes and rounds, so the parts add up to its sum exactly, whichever
    // experts each rank holds.
    void expert_part(const LayerPlan& p, std::size_t rank, const void* const* tables,
                     const void* act, const __nv_bfloat16* x, const std::int32_t* ids,
                     float* weights, int t, unsigned long long* fixed, void* state,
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
        const gguf::MoeTable up{tables + e, p.up_row_bytes,  width,
                                hidden,     gate_up_aligned, options.nvfp4_a4};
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
            float* gates    = gate_plane(p, pairs, space);
            CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, on));
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            const bool guard   = gguf::vector_activation_f16_sums(p.down_type);
            const bool decode  = grouped_experts(p, t);
            const gguf::MoeGroupedCall call{p.gate_up_type, p.down_type, gate, up, down, routing,
                                            t, k, act, middle, act2, state, weights, fixed};
            if (decode) {
                gguf::moe_grouped_up(call, !guard, on);
            } else {
                vector_middles(p, gate, up, routing, max_active, act, t, gates, middle, chunk, on);
            }
            // Every pair's middle is quantized; another rank's pairs are never read.
            if (guard) {
                const kernels::Q8Rows middle_q{
                    static_cast<std::int8_t*>(act2),
                    reinterpret_cast<half2*>(static_cast<std::byte*>(act2) +
                                             gguf::vector_activation_scales_offset(width, pairs))};
                kernels::quantize_pairs(middle, pairs, width, weights, middle_q, on);
            } else if (!decode) {
                gguf::quantize_vector_activation(middle, width, pairs, nullptr, act2, on);
            }
            if (decode) {
                gguf::moe_grouped_down(call, on);
                return;
            }
            gguf::moe_vector_product(p.down_type, down, routing, max_active, 1, k, act2, pairs, out,
                                     chunk, on);
            return;
        }
        auto* rows =
            expert_rows(p, tables, down, routing, max_active, x, pairs, middle, weights, space, on);
        gguf::moe_weighted_rows(rows, mine, weights, t, k, hidden, fixed, on);
    }

    // Expert parallelism's MoE call after rank 0 has routed it: the input goes to every other
    // rank, each runs its part while rank 0 runs its own and the shared expert, and the parts' sum
    // lands where `combine` reads it. Up to 8 tokens this is the sum one device stores, bit for
    // bit; a wider call sums in the same fixed point where one device weighs FP32 rows in
    // ffn_combine.
    template <typename Shared>
    void experts_parallel(const LayerPlan& p, const __nv_bfloat16* x, const void* act,
                          const std::int32_t* ids, float* weights, int t,
                          kernels::FfnCombineArgs& combine, Shared&& shared) {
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
                        reinterpret_cast<float*>(input + layout.weights), t,
                        static_cast<unsigned long long*>(expert_exchange->part(r)), peer.grouped.p,
                        *peer.workspace, peer.stream);
            expert_exchange->reply(r, part, slot, peer.stream);
        }
        auto* fixed = static_cast<unsigned long long*>(workspace->alloc_bytes(part).data);
        expert_part(p, 0, static_cast<const void* const*>(p.tables.p), act, x,
                    ids, weights, t, fixed, grouped.p, *workspace, stream);
        shared();
        std::vector<const unsigned long long*> parts;
        for (void* received : expert_exchange->collect(part, slot, stream)) {
            parts.push_back(static_cast<const unsigned long long*>(received));
        }
        gguf::add_fixed_parts(fixed, parts.data(), int(parts.size()), std::int64_t(t) * hidden,
                              stream);
        combine.moe_fixed = fixed;
    }

    // ---- Shared pieces ---------------------------------------------------------------------------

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

    // out[:, c] (+)= W x_c for the q8_1 rows x: FP32 columns `column_stride` apart, from row `row`.
    void vector_f32(const Q8Act& x, const Weight& w, int t, float* out, int column_stride,
                    int row = 0, bool accumulate = false) {
        gguf::VectorOutput o;
        o.f32           = out + row;
        o.column_stride = column_stride;
        o.epilogue      = accumulate ? gguf::Epilogue::Accumulate : gguf::Epilogue::Store;
        gguf::vector_product(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), w.n, w.k,
                             x.base, t, o, stream);
    }

    // out[:, c] (+)= W x_c for BF16 rows x [K, T]: FP32 columns `column_stride` apart, from `row`.
    void project_f32(const Tensor& x, const Weight& w, float* out, int column_stride, int row = 0,
                     bool accumulate = false) {
        ops::detail::GgufProduct product;
        product.weight   = &w;
        product.f32      = out;
        product.f32_rows = column_stride;
        product.row      = row;
        product.epilogue = accumulate ? ops::detail::GgufEpilogue::Accumulate
                                      : ops::detail::GgufEpilogue::Store;
        ops::detail::gguf_project(x, {&product, 1}, *workspace, stream);
    }

    // h[:, c] += W x_c for BF16 rows x [K, T]. The vector and the matrix kernels' q8_1 rows keep
    // each 32 values' sum in F16 for some types (Q5_K among Flint's): there the columns whose sums
    // could pass F16's range are scaled by a power of two, with their h columns, and h's columns
    // restored after the product (kernels::scale_columns).
    void project_residual(const Tensor& x, const Weight& w, float* h, int t) {
        if (w.qtype == QType::BF16) {
            project_f32(x, w, h, hidden, 0, true);
            return;
        }
        const auto type = ops::detail::gguf_type(w.qtype);
        if (!(t <= gguf::kMaxVectorColumns ? gguf::vector_activation_f16_sums(type)
                                           : gguf::matrix_activation_f16_sums(type))) {
            project_f32(x, w, h, hidden, 0, true);
            return;
        }
        auto scope  = workspace->scope();
        auto* scale = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * 4).data);
        kernels::scale_columns(static_cast<__nv_bfloat16*>(x.data), w.k, t, h, hidden, scale,
                               stream);
        project_f32(x, w, h, hidden, 0, true);
        kernels::unscale_columns(h, hidden, t, scale, stream);
    }

    // A block's Q, K and V rows into FP32 [T][qkv_rows], part by part when they are not one parent
    // (the q8_1 parts of one block type and row size in one launch).
    void project_qkv(const Tensor* x, const Q8Act* xq, const LayerPlan& p, int t, float* out) {
        if (xq != nullptr) {
            std::vector<ops::detail::GgufVectorProduct> parts(p.qkv.size());
            for (std::size_t i = 0, row = 0; i < parts.size(); row += p.qkv[i].n, ++i) {
                parts[i].weight            = &p.qkv[i];
                parts[i].activation        = xq->base;
                parts[i].out.f32           = out + row;
                parts[i].out.column_stride = p.qkv_rows;
            }
            ops::detail::gguf_vector_project(parts, t, stream);
            return;
        }
        std::vector<ops::detail::GgufProduct> parts(p.qkv.size());
        for (std::size_t i = 0, row = 0; i < parts.size(); row += p.qkv[i].n, ++i) {
            parts[i].weight   = &p.qkv[i];
            parts[i].f32      = out;
            parts[i].f32_rows = p.qkv_rows;
            parts[i].row      = std::int32_t(row);
        }
        ops::detail::gguf_project(*x, parts, *workspace, stream);
    }

    static constexpr std::size_t kStagingRegions = 5;

    // Tokens, positions, and when given sequences, a branch pass's slots and branch starts, to the
    // device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {},
               std::span<const std::int32_t> k = {}) {
        staged->synchronize();
        auto* host = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (a.size() > rows || b.size() > rows || c.size() > rows || g.size() > rows ||
            k.size() > rows) {
            throw std::invalid_argument("flint executor: staging overflow");
        }
        std::copy(a.begin(), a.end(), host);
        std::copy(b.begin(), b.end(), host + rows);
        std::copy(c.begin(), c.end(), host + 2 * rows);
        std::copy(g.begin(), g.end(), host + 3 * rows);
        std::copy(k.begin(), k.end(), host + 4 * rows);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens.p, host, a.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_positions.p, host + rows, b.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        if (!c.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_sequences.p, host + 2 * rows, c.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!g.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_slots.p, host + 3 * rows, g.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!k.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_starts.p, host + 4 * rows, k.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        staged->record(stream);
    }

    // The embeddings of the staged tokens into FP32 h [T][H].
    void embed(int tokens, float* h) {
        ops::detail::table_rows(embedding, static_cast<const std::int32_t*>(d_tokens.p), tokens, h,
                                hidden, stream);
    }

    // The weight read-ahead of narrow decode calls, with device experts on one device.
    // Flint (UD-Q4_K_XL), one request on an RTX 5090: 429.7 -> 460.2 tok/s without drafts, 446.7 ->
    // 478.1 with lookup drafts. An RTX 3090's L2 cache admits no launch
    // (ops::weight_read_ahead_budget).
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
        spans.add(p.gate_up);
        if (p.up) { spans.add(*p.up); }
        spans.add(p.down);
        if (p.moe) { spans.add(p.router, std::int64_t(config.num_experts) * hidden * 4); }
        if (li + 1 < layers.size()) {
            for (const Weight& w : layers[li + 1].qkv) { spans.add(w); }
        }
        ahead->launch(spans, stream);
    }

    void plan_guess() {
        // Not beside the weight read-ahead, whose lanes run in every one-row call: on an RTX 5090
        // one request without drafts ran 460.7 / 450.8 tok/s with the lanes alone, 449.7 / 441.0
        // with both, 430.0 / 419.5 with the guess alone and 415.0 / 405.5 with neither.
        if (ahead != nullptr || model.expert_residency() != ExpertResidency::Device ||
            model.expert_parallel()) {
            return;
        }
        const int width = int(config.moe_intermediate_size);
        std::size_t largest = 0;
        for (const LayerPlan& p : layers) {
            if (!p.moe) { continue; }
            largest = std::max(largest, p.expert_bytes(width, hidden));
        }
        // The guess's best four of the six: its lower ranks miss more often than their reads pay
        // for. On an RTX 5090 greedy decode ran 409.9, 412.2, 411.6 and 410.0 tok/s reading 3, 4, 5
        // and 6.
        guess_budget = std::min(ops::moe_prefetch_budget(device.rank(0).device, largest),
                                std::min(4, int(config.top_k_experts)));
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
        for (const auto& bank : p.gate_up_products(width, 1)) {
            pf.tables[pf.projections]  = tables + std::ptrdiff_t(bank.table) * e;
            pf.bytes[pf.projections++] = bank.rows * bank.row_bytes;
        }
        pf.tables[pf.projections]  = tables + 3 * e;
        pf.bytes[pf.projections++] = std::int64_t(hidden) * p.down_row_bytes;
        pf.experts     = e;
        pf.ids         = static_cast<const std::int32_t*>(guess_ids.p);
        pf.count       = guess_budget;
        ops::moe_expert_prefetch(pf, guess_stream);
    }

    // The FFN of block `p` after its attention has been added to the residual h: the dense MLP or
    // the routed and shared experts into h, and the normalized input of what follows (`next_norm`:
    // the next block's input norm, or the final norm) into `next` (BF16) and/or `next_q`.
    void block_tail(const LayerPlan& p, float* h, int t, const float* next_norm,
                    __nv_bfloat16* next, const Q8Act* next_q) {
        auto scope    = workspace->scope();
        const bool q8 = q8_rows(t);
        Tensor y      = workspace->alloc(DType::BF16, {hidden, t});
        Q8Act yq;
        float* router_x = nullptr;
        if (q8) { yq = alloc_q8(hidden, t); }
        if (p.moe) {
            router_x = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        }
        kernels::rms_norm(h, p.ffn_norm, hidden, t, eps,
                          q8 ? nullptr : static_cast<__nv_bfloat16*>(y.data), stream, yq.rows,
                          router_x);
        // The dense MLP or the shared expert: SwiGLU over the [gate; up] parent, then the down rows
        // added to the residual.
        const auto mlp = [&] {
            auto mlp_scope = workspace->scope();
            Tensor middle  = workspace->alloc(DType::BF16, {p.width, t});
            if (q8) {
                if (p.up) {
                    auto* gates = static_cast<float*>(
                        workspace->alloc_bytes(std::size_t(p.width) * t * 4).data);
                    gguf::VectorOutput gate, product;
                    gate.f32                   = gates;
                    gate.column_stride         = p.width;
                    product.bf16               = static_cast<__nv_bfloat16*>(middle.data);
                    product.column_stride      = p.width;
                    product.epilogue           = gguf::Epilogue::GateProduct;
                    product.gate               = gates;
                    product.gate_column_stride = p.width;
                    gguf::vector_product(ops::detail::gguf_type(p.gate_up.qtype), p.gate_up.qdata,
                                         row_bytes(p.gate_up), p.width, hidden, yq.base, t, gate,
                                         stream);
                    gguf::vector_product(ops::detail::gguf_type(p.up->qtype), p.up->qdata,
                                         row_bytes(*p.up), p.width, hidden, yq.base, t, product,
                                         stream);
                } else {
                    gguf::vector_swiglu(ops::detail::gguf_type(p.gate_up.qtype), p.gate_up.qdata,
                                        row_bytes(p.gate_up), p.width, hidden, yq.base, t,
                                        static_cast<__nv_bfloat16*>(middle.data), p.width, stream);
                }
            } else {
                ops::detail::gguf_swiglu(y, p.gate_up, p.up ? &*p.up : nullptr, middle, *workspace,
                                         stream);
            }
            project_residual(middle, p.down, h, t);
        };
        kernels::FfnCombineArgs combine;
        combine.h         = h;
        combine.hidden    = hidden;
        combine.tokens    = t;
        combine.eps       = eps;
        combine.next_norm = next_norm;
        combine.next_out  = next;
        if (next_q != nullptr) { combine.next_q = next_q->rows; }
        if (guess_scale != nullptr) {
            combine.guess_scale = guess_scale;
            combine.guess_x     = static_cast<float*>(guess_x.p);
        }
        if (p.moe) {
            experts(p, static_cast<const __nv_bfloat16*>(y.data), q8 ? &yq : nullptr, router_x, t,
                    combine, mlp);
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
    // the bus, not as the whole layer: on an A40 with a 4,096 MiB cache, 64 requests decoded
    // 238.6 tok/s against 81.5 on the matrix kernel without the CPU's share), or else where the
    // vector kernels are no slower than both products on the matrix kernel
    // (gguf::moe_vector_call_pays).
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

    // The routed experts of block `p` (their output lands where `combine` reads it) and `shared`,
    // the shared expert, run while missing experts are copied in.
    template <typename Shared>
    void experts(const LayerPlan& p, const __nv_bfloat16* x, const Q8Act* xq, const float* router_x,
                 int t, kernels::FfnCombineArgs& combine, Shared&& shared) {
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        const int pairs = t * k;
        auto* ids      = static_cast<std::int32_t*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* weights  = static_cast<float*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* logits   = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * e * 4).data);
        void* routing_space = workspace->alloc_bytes(gguf::moe_routing_bytes(e, pairs)).data;
        const bool narrow   = t <= gguf::kMaxVectorColumns;
        const bool vector   = vector_call(p, t);
        const ExpertRouteBias held =
            delivery && p.delivery_layer >= 0 && options.expert_route_bias > 0 &&
                    (!prompt_pass || options.expert_route_bias_prompts)
                ? delivery->route_bias(std::size_t(p.delivery_layer), options.expert_route_bias)
                : ExpertRouteBias{};
        // In a split call each rank allocates its own middle and vector scratch in expert_part.
        __nv_bfloat16* middle     = nullptr;
        float* gates              = nullptr;
        void* act2                = nullptr;
        unsigned long long* fixed = nullptr;
        if (!model.expert_parallel()) {
            middle = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(pairs) * width * 2).data);
        }
        if (vector && !model.expert_parallel()) {
            act2  = workspace->alloc_bytes(gguf::vector_activation_bytes(width, pairs)).data;
            gates = gate_plane(p, pairs, *workspace);
            fixed = static_cast<unsigned long long*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 8).data);
        }
        // A decode call of device experts runs the shared expert on branch_stream while the router
        // and the routed experts run here: both read only the normalized residual's rows, the
        // shared expert adds its down rows to h, and the routed experts write their own sum, which
        // ffn_combine adds to h after the join. Every buffer of this call is allocated above, so
        // the shared expert's own scratch overlaps none of them.
        const bool branch = narrow && vector && !delivery && !model.expert_parallel();
        if (branch) {
            CUDA_CHECK(cudaEventRecord(branch_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(branch_stream, branch_fork, 0));
            std::swap(stream, branch_stream);
            shared();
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
            kernels::route_select(router_x, hidden, t, p.router, e, k, logits, ids, weights, base,
                                  base + e + 1, base + e + 1 + pairs, base + e + 1 + pairs + e,
                                  static_cast<std::uint32_t*>(route_done.p), stream, held, fixed);
        } else {
            kernels::route(router_x, hidden, t, p.router, e, k, logits, ids, weights, stream, held,
                           !prompt_pass);
            if (!model.expert_parallel()) {
                routing = gguf::moe_sort_routes(ids, pairs, e, routing_space, stream);
            }
        }
        // A decode or verification call may leave misses to the CPU, which reads the quantized
        // activation and the route weights.
        const bool cpu = cpu_experts && t <= CpuExperts::kMaxTokens && vector;
        const void* act = narrow && xq != nullptr ? xq->base : nullptr;
        if (vector && act == nullptr && (narrow || !model.expert_parallel())) {
            // A wide vector call, or one of a model with BF16 matrices, quantizes its BF16 rows here
            // (expert_part does a wide one's on every rank).
            void* own = workspace->alloc_bytes(gguf::vector_activation_bytes(hidden, t)).data;
            gguf::quantize_vector_activation(x, hidden, t, nullptr, own, stream);
            act = own;
        }
        if (model.expert_parallel()) {
            experts_parallel(p, x, act, ids, weights, t, combine, shared);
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
        const gguf::MoeTable up{tables + e, p.up_row_bytes,  width,
                                hidden,     gate_up_aligned, options.nvfp4_a4};
        const gguf::MoeTable down{tables + 3 * e, p.down_row_bytes, hidden, width, down_aligned,
                                  options.nvfp4_a4};
        const int max_active = std::min(pairs, e);
        if (vector) {
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
            // route_select cleared the sum of a narrow call.
            if (!narrow) { CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, stream)); }
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            // Down rows whose dot reads the activation's F16 sums take the middles' guard, which
            // may scale a pair's weight by a power of two.
            const bool guard = gguf::vector_activation_f16_sums(p.down_type);
            const kernels::Q8Rows middle_q{
                static_cast<std::int8_t*>(act2),
                reinterpret_cast<half2*>(static_cast<std::byte*>(act2) +
                                         gguf::vector_activation_scales_offset(width, pairs))};
            const bool decode  = grouped_experts(p, t);
            const auto compute = [&](const gguf::MoeRouting& part) {
                const gguf::MoeGroupedCall grouped_call{
                    p.gate_up_type, p.down_type, gate, up, down, part, t, k, act, middle, act2,
                    grouped.p, weights, fixed};
                if (decode) {
                    gguf::moe_grouped_up(grouped_call, !guard, stream);
                } else {
                    vector_middles(p, gate, up, part, max_active, act, t, gates, middle, chunk,
                                   stream);
                }
                if (guard) {
                    kernels::quantize_pairs(middle, pairs, width, weights, middle_q, stream);
                } else if (!decode) {
                    gguf::quantize_vector_activation(middle, width, pairs, nullptr, act2, stream);
                }
                if (decode) {
                    gguf::moe_grouped_down(grouped_call, stream);
                    return;
                }
                gguf::moe_vector_product(p.down_type, down, part, max_active, 1, k, act2, pairs,
                                         out, chunk, stream);
            };
            if (call) {
                // Both stages add to the same exact fixed-point sum, zeroed once above, each over
                // its experts of the call's sorted routes; the shared expert runs between them,
                // while the missing experts arrive. Quantization reads every pair (the decode
                // kernels' own only a stage's): the cached stage finds the other pairs cleared, the
                // missing stage the cached pairs' middles.
                const auto stage = [&](const std::int32_t* set) {
                    gguf::MoeRouting part = routing;
                    part.active_count     = set;
                    part.active           = set + 1;
                    return part;
                };
                if (!decode || guard) {
                    CUDA_CHECK(cudaMemsetAsync(middle, 0, std::size_t(pairs) * width * 2, stream));
                }
                compute(stage(call->cached_experts));
                shared();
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
                shared();
            }
            combine.moe_fixed = fixed;
            return;
        }
        shared();
        if (delivery) { delivery->await(stream); }
        combine.moe_rows    = expert_rows(p, tables, down, routing, max_active, x, pairs, middle,
                                          weights, *workspace, stream);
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
            project_f32(x, head, plane, vocab);
            kernels::f32_to_bf16(plane, static_cast<__nv_bfloat16*>(logits_bf16.p) +
                                            std::int64_t(first + at) * vocab,
                                 std::int64_t(n) * vocab, stream);
        }
    }

    // The head of the last `rows` of t <= kMaxVectorColumns final-normed q8_1 rows into
    // logits_bf16 columns [0, rows).
    void head_logits_q8(const Q8Act& x, int t, int rows) {
        if (divided_head) {
            std::vector<cudaStream_t> streams{stream};
            for (std::size_t r = 1; r < expert_peers.size(); ++r) {
                streams.push_back(expert_peers[r].stream);
            }
            divided_head->project(
                x.base, gguf::vector_activation_bytes(hidden, t), rows,
                static_cast<__nv_bfloat16*>(logits_bf16.p), streams,
                [&](std::size_t, const void* input, const Weight& piece, int, float* plane,
                    __nv_bfloat16* out, cudaStream_t on) {
                    gguf::VectorOutput o;
                    o.f32           = plane;
                    o.column_stride = piece.n;
                    gguf::vector_product(ops::detail::gguf_type(piece.qtype), piece.qdata,
                                         row_bytes(piece), piece.n, piece.k, input, t, o, on);
                    kernels::f32_to_bf16(plane + std::int64_t(t - rows) * piece.n, out,
                                         std::int64_t(rows) * piece.n, on);
                });
            return;
        }
        auto scope  = workspace->scope();
        auto* plane = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * vocab * 4).data);
        vector_f32(x, head, t, plane, vocab);
        kernels::f32_to_bf16(plane + std::int64_t(t - rows) * vocab,
                             static_cast<__nv_bfloat16*>(logits_bf16.p),
                             std::int64_t(rows) * vocab, stream);
    }

    // ---- Prompt chunks -----------------------------------------------------------------------------

    // With `branches` (forward_branches): the chunk is those branches' tokens one after another,
    // each continuing the sequence at its position, and `logit_rows` is their count. With `shared`
    // (forward_prompt_branches) the chunk's first `shared` tokens continue the sequence ahead of the
    // branches, which continue it from there; the sequence keeps those rows and stops there.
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
                 std::uint32_t logit_rows, std::span<const std::uint32_t> branches = {},
                 std::uint32_t shared = 0, std::uint32_t state_at = 0) {
        const int t = int(tokens.size());
        if (std::uint32_t(t) > options.prefill_chunk && branches.empty()) {
            forward_span(sequence, tokens, logit_rows);
            return;
        }
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("flint forward: invalid call");
        }
        if (!branches.empty() &&
            (logit_rows != branches.size() || shared >= std::uint32_t(t) ||
             std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                 std::uint64_t(t) - shared ||
             std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("flint forward_branches: invalid branches");
        }
        std::vector<PassPiece> pieces{PassPiece{.sequence   = sequence,
                                                .first      = positions[sequence],
                                                .t          = t,
                                                .logit_rows = int(logit_rows),
                                                .state_at   = state_at}};
        pass(pieces, tokens, branches, shared);
    }

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("flint forward_pieces: invalid call");
        }
        std::vector<PassPiece> pieces;
        std::vector<std::int32_t> tokens;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("flint forward_pieces: invalid piece");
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
            throw std::invalid_argument("flint forward_pieces: more tokens than a prompt chunk");
        }
        pass(pieces, tokens, {}, 0);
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
            throw std::invalid_argument("flint forward: invalid prompt span");
        }
        const std::uint32_t start = positions[sequence];
        if (start + std::uint32_t(n) > options.max_context) {
            throw std::invalid_argument("flint forward: context capacity exceeded");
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
        auto* mask_full = static_cast<__half*>(this->mask_full.p);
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
                                    window, stream, nullptr, 0);
                if (mask_full != nullptr) {
                    kernels::build_mask(mask_full, t, piece.full_slots, int(piece.first), 0, 0,
                                        stream, nullptr, 0);
                }
                const Windows windows = attention_windows(std::span<const PassPiece>(&piece, 1),
                                                          t, mask_ring, mask_full);
                Tensor x(rows + std::size_t(row) * hidden, DType::BF16, {hidden, t});
                Q8Act none;
                (void)run_block(li, std::span<const PassPiece>(&piece, 1), t,
                                h + std::size_t(row) * hidden, x, q8 ? tail_q : none, q8, mask_ring,
                                mask_full, windows, t, d_pos + row,
                                piece.logit_rows == 0 && !score.before(std::size_t(row + t)), false,
                                {}, false, 0, 0, 0);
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
    // piece, then the rest over every row (block_tail), and the drafter's taps of rows
    // [tap_first, tap_first + tap_rows). False when it was a last full block that only wrote its
    // keys and values (`kv_only`, no logits, and no drafter tap of its output).
    // The attention windows of a pass's masks (gguf::flash_attention_windows), each piece's at
    // twice its first row: the sliding ring's and the full-attention prefix's.
    struct Windows {
        int* ring = nullptr;
        int* full = nullptr;
    };

    Windows attention_windows(std::span<const PassPiece> pieces, int t, const __half* mask_ring,
                              const __half* mask_full) {
        Windows w;
        w.ring = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        if (mask_full != nullptr) {
            w.full = static_cast<int*>(workspace->alloc_bytes(std::size_t(t) * 2 * 4).data);
        }
        for (const PassPiece& pc : pieces) {
            gguf::flash_attention_windows(head_dim, mask_ring + std::size_t(pc.row) * prefill_ring,
                                          prefill_ring, pc.t, prefill_ring,
                                          w.ring + 2 * std::size_t(pc.row), stream);
            if (mask_full == nullptr) { continue; }
            gguf::flash_attention_windows(head_dim, mask_full + pc.mask_at, pc.full_slots, pc.t,
                                          pc.full_slots, w.full + 2 * std::size_t(pc.row), stream);
        }
        return w;
    }

    bool run_block(std::size_t li, std::span<const PassPiece> pieces, int t, float* h, Tensor& x,
                   Q8Act& xq, bool q8, __half* mask_ring, __half* mask_full, const Windows& windows,
                   int widest, const std::int32_t* d_pos, bool kv_only, bool last_tap,
                   std::span<const std::uint32_t> branches, bool several, std::uint32_t shared,
                   int tap_first, int tap_rows) {
        const bool branching            = !branches.empty();
        const int q_floats              = query_heads * head_dim;
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * head_dim;
        const LayerPlan& p = layers[li];
        auto layer_scope   = workspace->scope();
        auto* qkv = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(t) * p.qkv_rows * 4).data);
        project_qkv(q8 ? nullptr : &x, q8 ? &xq : nullptr, p, t, qkv);
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        const bool quantized = p.full && kv.quantized();
        const bool seals     = p.full && kv.sealed();
        const bool attends   = !(kv_only && p.full && li + 1 == layers.size() && !last_tap);
        float* attn          = nullptr;
        void* fa_space       = nullptr;
        std::size_t fa_bytes = 0;
        // A sealed block's staged rows and BF16 output.
        __half* sealed_rows = nullptr;
        Tensor attn_bf16;
        if (seals) {
            sealed_rows = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(t) * 2 * kv_heads * head_dim * sizeof(__half))
                    .data);
            if (attends) { attn_bf16 = workspace->alloc(DType::BF16, {q_floats, t}); }
        } else if (attends) {
            attn = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
            fa_bytes = gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads,
                                                             widest);
            // Pascal's flash attention keeps no stream-k partials: its workspace is empty.
            if (fa_bytes != 0) { fa_space = workspace->alloc_bytes(fa_bytes).data; }
        }
        for (const PassPiece& pc : pieces) {
            const int first = int(pc.first);
            kernels::QkvArgs qa;
            qa.qkv         = qkv + std::int64_t(pc.row) * p.qkv_rows;
            qa.tokens      = pc.t;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.head_dim    = head_dim;
            qa.q_norm      = p.q_norm;
            qa.k_norm      = p.k_norm;
            qa.eps         = eps;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq    = p.rope ? static_cast<const float*>(inv_freq.p) : nullptr;
            qa.q_out       = q + std::int64_t(pc.row) * q_floats;
            qa.slots       = branching ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            // A sliding block attends over the staging ring: the window before the piece first
            // comes over from the sequence's ring, the piece's keys land there, and the window
            // that ends the piece goes back. A full block's keys and values land in the
            // sequence's cache, or a quantized one's in the F16 staging, from which they go
            // into its planes.
            const std::int64_t seq_offset =
                quantized ? 0 : std::int64_t(pc.sequence) * p.seq_stride;
            const __half* full_k = quantized ? static_cast<const __half*>(full_stage_k.p)
                                             : static_cast<const __half*>(p.k.p) + seq_offset;
            const __half* full_v = quantized ? static_cast<const __half*>(full_stage_v.p)
                                             : static_cast<const __half*>(p.v.p) + seq_offset;
            if (seals) {
                const std::int64_t kv_floats = std::int64_t(kv_heads) * head_dim;
                __half* k                    = sealed_rows + std::int64_t(pc.row) * kv_floats;
                __half* v                    = k + std::int64_t(t) * kv_floats;
                qa.k_cache                   = k;
                qa.v_cache                   = v;
                qa.head_stride               = head_dim;
                qa.slots                     = static_cast<const std::int32_t*>(d_row_slots.p);
                kernels::qkv_post(qa, stream);
                sealed_piece(p, pc, qa.q_out, k, v, d_pos + pc.row, branches, shared,
                             attends ? static_cast<__nv_bfloat16*>(attn_bf16.data) +
                                           std::int64_t(pc.row) * q_floats
                                     : nullptr);
                continue;
            }
            kernels::RingCopyArgs keep;
            keep.kv_heads = kv_heads;
            keep.head_dim = head_dim;
            if (!p.full) {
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
                qa.k_cache     = static_cast<__half*>(staging_k.p);
                qa.v_cache     = static_cast<__half*>(staging_v.p);
                qa.head_stride = stage_stride;
                qa.ring        = prefill_ring;
            } else {
                // full_k and full_v start at the sequence's rows (or the staging's), so the
                // kernel adds no sequence offset.
                qa.k_cache     = const_cast<__half*>(full_k);
                qa.v_cache     = const_cast<__half*>(full_v);
                qa.seq_stride  = 0;
                qa.head_stride = p.head_stride;
            }
            kernels::qkv_post(qa, stream);
            if (quantized) {
                // The piece's rows into the planes (slot = position, a branch pass's too),
                // then every row up to the piece's end back into the staging as the planes
                // hold them.
                store_rows(p, full_k, full_v, p.head_stride, first, pc.t, first,
                           int(pc.sequence), nullptr, nullptr);
                for (const auto& [plane, dst] :
                     {std::pair{p.k_plane, full_k}, std::pair{p.v_plane, full_v}}) {
                    if (!attends) { break; }
                    kernels::KvLoadArgs load;
                    load.src             = plane;
                    load.sequence        = int(pc.sequence);
                    load.begin           = 0;
                    load.end             = first + pc.t;
                    load.heads           = kv_heads;
                    load.dst             = const_cast<__half*>(dst);
                    load.dst_head_stride = p.head_stride;
                    kernels::kv_load(load, stream);
                }
            }
            if (!attends) { continue; }
            float* piece_q = q + std::int64_t(pc.row) * q_floats;
            if (quantized && p.k_plane.rotated) {
                ops::kv128::rotate_queries(piece_q, std::int64_t(pc.t) * query_heads, stream);
            }
            gguf::FlashAttentionArgs fa;
            fa.head_dim       = head_dim;
            fa.query_heads    = query_heads;
            fa.kv_heads       = kv_heads;
            fa.tokens         = pc.t;
            fa.q              = piece_q;
            fa.q_token_stride = q_floats;
            fa.k = p.full ? full_k : static_cast<const __half*>(staging_k.p);
            fa.v = p.full ? full_v : static_cast<const __half*>(staging_v.p);
            fa.row_bytes  = std::int64_t(head_dim) * 2;
            fa.head_bytes = (p.full ? p.head_stride : stage_stride) * 2;
            fa.slots      = p.full ? pc.full_slots : prefill_ring;
            fa.mask       = p.full ? mask_full + pc.mask_at
                                   : mask_ring + std::size_t(pc.row) * prefill_ring;
            fa.first_position = first;
            fa.window         = p.full ? 0 : window;
            fa.mask_row_halves = fa.slots;
            fa.windows = (p.full ? windows.full : windows.ring) + 2 * std::size_t(pc.row);
            fa.out             = attn + std::int64_t(pc.row) * q_floats;
            fa.scale           = 1.0f / std::sqrt(float(head_dim));
            fa.sinks           = p.sinks;
            gguf::flash_attention(fa, fa_space, fa_bytes, stream);
            // The window that ends the sequence's rows of the piece goes back: all of them, or
            // a branch pass's shared rows (the branches' rows lie past them, later in the
            // ring).
            const int kept = first + (branching ? int(shared) : pc.t);
            if (!p.full && kept > first) {
                kernels::RingCopyArgs back = keep;
                std::swap(back.src_head_stride, back.dst_head_stride);
                std::swap(back.src_ring, back.dst_ring);
                back.src_k = static_cast<const __half*>(staging_k.p);
                back.src_v = static_cast<const __half*>(staging_v.p);
                back.dst_k = static_cast<__half*>(p.k.p) + seq_offset;
                back.dst_v = static_cast<__half*>(p.v.p) + seq_offset;
                back.begin = std::max(0, kept - window);
                back.end   = kept;
                kernels::ring_copy(back, stream);
            }
        }
        if (!attends) { return false; }
        if (!seals) {
            attn_bf16 = workspace->alloc(DType::BF16, {q_floats, t});
            kernels::f32_to_bf16(attn, static_cast<__nv_bfloat16*>(attn_bf16.data),
                                 std::int64_t(t) * q_floats, stream);
        }
        project_residual(attn_bf16, p.output, h, t);
        const bool last = li + 1 == layers.size();
        // The final rows in BF16 too when a branch pass or a pass of several pieces gathers
        // its last ones.
        block_tail(p, h, t, last ? final_norm : layers[li + 1].input_norm,
                   q8 && !(last && (branching || several))
                       ? nullptr
                       : static_cast<__nv_bfloat16*>(x.data),
                   q8 ? &xq : nullptr);
        store_tap(li, h, tap_first, tap_rows);
        return true;
    }

    // A prompt pass over the rows of `pieces` (one sequence each, consecutive rows in `tokens`):
    // the products, norms, routers and experts run over all its rows at once, the keys, values and
    // attention of each piece over its own sequence. Branches come with one piece.
    void pass(std::vector<PassPiece>& pieces, std::span<const std::int32_t> tokens,
              std::span<const std::uint32_t> branches, std::uint32_t shared) {
        const int t = int(tokens.size());
        // No logits: a full last block only writes its keys and values (Executor::forward), unless
        // the drafter reads its output.
        const bool kv_only = std::all_of(pieces.begin(), pieces.end(),
                                         [](const PassPiece& pc) { return pc.logit_rows == 0; });
        const bool branching = !branches.empty();
        const bool several   = pieces.size() > 1;
        for (const PassPiece& pc : pieces) {
            if (pc.first + std::uint32_t(pc.t) > options.max_context) {
                throw std::invalid_argument("flint forward: context capacity exceeded");
            }
        }
        for (const PassPiece& pc : pieces) { back(pc.sequence, pc.first + std::uint32_t(pc.t), true); }
        prompt_pass = true;
        std::vector<std::int32_t> pos(t);
        for (const PassPiece& pc : pieces) {
            for (int i = 0; i < pc.t; ++i) { pos[pc.row + i] = std::int32_t(pc.first) + i; }
        }
        // A branch pass: each branch row rotates at its branch's position, and takes the cache
        // slot of its place in the chunk (`slots`, the positions a plain chunk has); `starts` its
        // branch's first row, for the masks. The shared rows keep their own positions.
        std::vector<std::int32_t> slots, starts;
        if (branching) {
            const std::uint32_t first = pieces.front().first;
            slots = pos;
            starts.resize(t);
            for (std::size_t b = 0, row = shared; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + shared + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        stage(tokens, pos, {}, slots, starts);
        const auto* d_branch_starts =
            branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        embed(t, h);
        // Masks: each piece's sliding ring (its rows of mask_ring) and full-attention prefix (its
        // rows of mask_full, one after another).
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
                                int(pc.first), prefill_ring, window, stream, d_branch_starts,
                                int(shared));
            if (mask_full == nullptr) { continue; }
            kernels::build_mask(mask_full + pc.mask_at, pc.t, pc.full_slots, int(pc.first), 0, 0,
                                stream, d_branch_starts, int(shared));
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
        // The drafter's taps of the rows each piece keeps (a branch pass's shared rows), those
        // within its window before `state_at` (or the end of the kept rows): earlier positions
        // leave the ring before any checkpoint or draft reads them. The pass stores one run of
        // rows, from the first piece's first tap on, and commits each piece's part to its lane.
        const auto kept_of = [&](const PassPiece& pc) { return branching ? int(shared) : pc.t; };
        const auto tap_from = [&](const PassPiece& pc) {
            const int kept = kept_of(pc);
            if (!spine) { return kept; }
            const std::int64_t end = pc.state_at == 0 ? std::int64_t(pc.first) + kept
                                                      : std::int64_t(pc.state_at);
            return int(std::clamp<std::int64_t>(
                end - std::int64_t(spine->window()) - std::int64_t(pc.first), 0, kept));
        };
        const int kept_rows = branching ? int(shared) : t;
        const int tap_first = spine ? pieces.front().row + tap_from(pieces.front()) : kept_rows;
        const int tap_rows  = kept_rows - tap_first;
        const bool last_tap =
            spine && tap_rows > 0 && spine->tap_of(std::uint32_t(layers.size() - 1)) >= 0;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            if (!run_block(li, pieces, t, h, x, xq, q8, mask_ring, mask_full, windows, widest,
                           d_pos, kv_only, last_tap, branches, several, shared, tap_first,
                           tap_rows)) {
                break;
            }
        }
        if (tap_rows > 0) {
            for (const PassPiece& pc : pieces) {
                const int from = tap_from(pc);
                spine->commit(spine->lane(pc.sequence), pc.first + std::uint32_t(from),
                              std::uint32_t(pc.row + from - tap_first),
                              std::uint32_t(kept_of(pc) - from), stream);
            }
        }
        auto* rows = static_cast<__nv_bfloat16*>(x.data);
        if (branching) {
            // Each branch's last row to the front, in branch order; a branch's last row lies at or
            // past its index, so no copy overwrites a later one's source. The sequence ends after
            // its shared rows, its window there.
            const PassPiece& pc = pieces.front();
            std::size_t row     = shared;
            for (std::size_t b = 0; b < branches.size(); ++b) {
                row += branches[b];
                if (row - 1 == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(
                    rows + std::int64_t(b) * hidden, rows + std::int64_t(row - 1) * hidden,
                    std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, stream));
            }
            head_logits(rows, pc.logit_rows, 0);
            positions[pc.sequence]  = pc.first + shared;
            ring_floor[pc.sequence] = pc.first + shared;
            return;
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
        }
    }

    // ---- Decode ---------------------------------------------------------------------------------------

    // A decode call's attention over the F16 caches or the quantized planes.
    void decode_planes(const LayerPlan& p, const float* q, int b, const kernels::Q8Rows& out_q,
                       __nv_bfloat16* out) {
        auto scope       = workspace->scope();
        const int splits = p.full ? decode_splits_full : decode_splits_sliding;
        kernels::DecodeAttentionArgs da;
        da.q           = q;
        da.k_cache     = static_cast<const __half*>(p.k.p);
        da.v_cache     = static_cast<const __half*>(p.v.p);
        da.k_plane     = p.k_plane;
        da.v_plane     = p.v_plane;
        da.sinks       = p.sinks;
        da.seq_stride  = p.seq_stride;
        da.head_stride = p.head_stride;
        da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        da.positions   = static_cast<const std::int32_t*>(d_positions.p);
        da.batch       = b;
        da.query_heads = query_heads;
        da.kv_heads    = kv_heads;
        da.head_dim    = head_dim;
        da.ring        = p.ring;
        da.window      = window;
        da.splits      = splits;
        da.scale       = 1.0f / std::sqrt(float(head_dim));
        da.partial =
            static_cast<float*>(workspace
                                    ->alloc_bytes(kernels::decode_attention_workspace_floats(
                                                      b, query_heads, head_dim, splits) *
                                                  4)
                                    .data);
        da.out_q = out_q;
        da.out   = out;
        kernels::decode_attention(da, stream);
    }

    // One token per row; tokens, positions and sequences already staged on the device. With
    // `keep` (a decode step) each row's drafter taps go into its sequence's lane; a verification
    // keeps them for commit(). With `one` the rows are one sequence's consecutive positions, which
    // a sealed block reads in one pass over its pages.
    void decode_body(int b, bool keep, bool one = false) {
        prompt_pass = false;
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        embed(b, h);
        // Each block's normalized input rows in q8_1 form for the vector kernels; after the last
        // block, the final-normed rows. A decode step of more rows (up to ops::kMaximumDecodeRows)
        // takes BF16 rows and a prompt chunk's matrix kernels.
        const bool q8 = q8_rows(b);
        Q8Act xq;
        Tensor x;
        if (q8) {
            xq = alloc_q8(hidden, b);
        } else {
            x = workspace->alloc(DType::BF16, {hidden, b});
        }
        kernels::rms_norm(h, layers.front().input_norm, hidden, b, eps,
                          q8 ? nullptr : static_cast<__nv_bfloat16*>(x.data), stream, xq.rows);
        const int q_floats = query_heads * head_dim;
        // One row guesses each MoE block's experts from the block before (guess()).
        const bool guess_call = guess_budget > 0 && b == 1;
        bool guessed          = false;
        const bool ahead_call = ahead != nullptr && b <= ahead->columns();
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            auto layer_scope   = workspace->scope();
            if (ahead_call) { read_weights_ahead(li); }
            auto* qkv = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(b) * p.qkv_rows * 4).data);
            project_qkv(q8 ? nullptr : &x, q8 ? &xq : nullptr, p, b, qkv);
            if (guess_pending) { read_ahead(p); }
            auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q_floats * 4).data);
            kernels::QkvArgs qa;
            qa.qkv         = qkv;
            qa.tokens      = b;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.head_dim    = head_dim;
            qa.q_norm      = p.q_norm;
            qa.k_norm      = p.k_norm;
            qa.eps         = eps;
            qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
            qa.inv_freq    = p.rope ? static_cast<const float*>(inv_freq.p) : nullptr;
            qa.q_out       = q;
            qa.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            const bool quantized = p.full && kv.quantized();
            const bool seals     = p.full && kv.sealed();
            if (seals) {
                auto* rows = static_cast<__half*>(
                    workspace
                        ->alloc_bytes(std::size_t(b) * 2 * kv_heads * head_dim * sizeof(__half))
                        .data);
                qa.k_cache     = rows;
                qa.v_cache     = rows + std::int64_t(b) * kv_heads * head_dim;
                qa.seq_stride  = 0;
                qa.head_stride = head_dim;
                qa.ring        = 0;
                qa.slots       = static_cast<const std::int32_t*>(d_row_slots.p);
            } else if (quantized) {
                // Row r's K and V at slot r of a workspace staging, then into the planes at its
                // sequence and position.
                auto* stage    = static_cast<__half*>(workspace->alloc_bytes(
                    std::size_t(b) * 2 * kv_heads * head_dim * sizeof(__half)).data);
                qa.k_cache     = stage;
                qa.v_cache     = stage + std::int64_t(b) * kv_heads * head_dim;
                qa.seq_stride  = 0;
                qa.head_stride = std::int64_t(b) * head_dim;
                qa.ring        = 0;
                qa.slots       = static_cast<const std::int32_t*>(d_identity.p);
            } else {
                qa.k_cache     = static_cast<__half*>(p.k.p);
                qa.v_cache     = static_cast<__half*>(p.v.p);
                qa.seq_stride  = p.seq_stride;
                qa.head_stride = p.head_stride;
                qa.ring        = p.ring;
            }
            kernels::qkv_post(qa, stream);
            if (quantized) {
                store_rows(p, qa.k_cache, qa.v_cache, qa.head_stride, 0, b, 0, 0,
                           static_cast<const std::int32_t*>(d_positions.p),
                           static_cast<const std::int32_t*>(d_sequences.p));
                if (p.k_plane.rotated) {
                    ops::kv128::rotate_queries(q, std::int64_t(b) * query_heads, stream);
                }
            }
            Q8Act attn;
            Tensor attn_x;
            if (q8) { attn = alloc_q8(q_floats, b); }
            if (!q8 || seals) { attn_x = workspace->alloc(DType::BF16, {q_floats, b}); }
            if (seals) {
                auto call = sealed_call(p, q, qa.k_cache, qa.v_cache, one ? b : 1, one ? 1 : b);
                call.positions = static_cast<const std::int32_t*>(d_positions.p);
                call.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                call.out       = static_cast<__nv_bfloat16*>(attn_x.data);
                sealed.attend(sealed_layer(p), call, *workspace, stream);
                if (q8) {
                    gguf::quantize_vector_activation(call.out, q_floats, b, nullptr, attn.base,
                                                     stream);
                }
            } else {
                decode_planes(p, q, b, q8 ? attn.rows : kernels::Q8Rows{},
                              q8 ? nullptr : static_cast<__nv_bfloat16*>(attn_x.data));
            }
            if (q8) {
                vector_f32(attn, p.output, b, h, hidden, 0, true);
            } else {
                project_residual(attn_x, p.output, h, b);
            }
            const bool last       = li + 1 == layers.size();
            const bool guess_next = guess_call && !last && layers[li + 1].moe;
            guess_scale           = guess_next ? layers[li + 1].ffn_norm : nullptr;
            block_tail(p, h, b, last ? final_norm : layers[li + 1].input_norm,
                       q8 ? nullptr : static_cast<__nv_bfloat16*>(x.data), q8 ? &xq : nullptr);
            guess_scale = nullptr;
            if (guess_next) {
                guess(layers[li + 1]);
                guessed = true;
            }
            store_tap(li, h, 0, b);
        }
        if (ahead_call) { ahead->join(stream); }
        if (guessed) {
            // The last read-ahead joins the main stream (a captured graph ends joined).
            CUDA_CHECK(cudaEventRecord(guess_done, guess_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, guess_done, 0));
            guess_pending = false;
        }
        if (q8) {
            head_logits_q8(xq, b, b);
        } else {
            head_logits(static_cast<const __nv_bfloat16*>(x.data), b, 0);
        }
        if (spine && keep) {
            // At most commit_rows rows a call.
            const int step = int(std::min(options.sequences, kSpineRows));
            for (int at = 0; at < b; at += step) {
                const int n = std::min(step, b - at);
                spine->commit_rows(
                    Tensor(static_cast<std::int32_t*>(d_sequences.p) + at, DType::I32, {n}),
                    Tensor(static_cast<std::int32_t*>(d_positions.p) + at, DType::I32, {n}),
                    std::uint32_t(at), stream);
            }
        }
    }

    // Runs `body` from the graph of `key`: eagerly the first time, so every kernel is loaded
    // before the capture, then captured and replayed.
    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
            // A graph launched before this may still wait on the device for the experts' host
            // service, and a kernel that loads at its first launch during that wait never
            // returns: the stream is idle before a body's kernels load.
            CUDA_CHECK(ninfer::wait_for_stream(stream));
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
            throw std::invalid_argument("flint decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences) {
                throw std::invalid_argument("flint decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("flint decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1, false); }
        stage(tokens, pos, seq);
        // Steps of more rows than the vector kernels take launch without a graph.
        if (b <= gguf::kMaxVectorColumns) {
            run_graph(std::uint32_t(b), [&] { decode_body(b, true); });
        } else {
            decode_body(b, true);
        }
        for (int i = 0; i < b; ++i) {
            const std::uint32_t at = positions[sequences[i]]++;
            seal_rows(sequences[i], at, at + 1);
        }
    }

    // ---- Speculative rounds ------------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}) {
        const int n = int(sequences.size());
        if (verify_drafts == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("flint verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("flint verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > gguf::kMaxVectorColumns) {
            throw std::invalid_argument("flint verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("flint verify: invalid sequence");
            }
            if (positions[s] + row_widths[j] > options.max_context) {
                throw std::invalid_argument("flint verify: context capacity exceeded");
            }
            for (std::uint32_t i = 0; i < row_widths[j]; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        for (int j = 0; j < n; ++j) {
            back(sequences[j], positions[sequences[j]] + row_widths[j], false);
        }
        stage(tokens, pos, seq);
        const bool one = n == 1;
        run_graph((one || !kv.sealed() ? 16 : 32) + std::uint32_t(rows),
                  [&] { decode_body(rows, false, one); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("flint commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("flint commit: invalid row");
            }
        }
        // The verification left each sequence's taps at its rows' columns, in call order.
        for (std::size_t j = 0, column = 0; j < sequences.size(); column += verify_widths[j++]) {
            const std::uint32_t s = sequences[j];
            if (spine) {
                spine->commit(spine->lane(s), positions[s], std::uint32_t(column), kept[j], stream);
            }
            seal_rows(s, positions[s], positions[s] + kept[j]);
            positions[s] += kept[j];
        }
        verify_widths.clear();
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence) {
        if (!spine) { throw std::logic_error("flint: an executor without a DSpine drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("flint draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream);
    }

    void warm_up() {
        // The prompt route once (kernels load at first launch), then each decode batch's graph and
        // each verification width's. A DSpine drafter derives its table, then drafts at every
        // width once.
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16), 2);
        forward(0, prompt, 1);
        if (spine) {
            const std::uint32_t s = 0;
            const std::int32_t anchor = 2;
            for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                std::vector<std::int32_t> drafts(k);
                std::vector<float> confidence(k);
                draft({&s, 1}, {&anchor, 1}, k, drafts, confidence);
            }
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
        if (verify_drafts > 0) {
            const std::uint32_t s = 0;
            std::vector<std::int32_t> row(verify_drafts + 1, 2);
            for (int pass = 0; pass < 2; ++pass) {
                verify({&s, 1}, row);
                const std::uint32_t one = 1;
                commit({&s, 1}, {&one, 1});
                positions[0] = 0;
            }
        }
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

    // What a block holds of one sequence beside rows by position, (start, bytes) of K and V: a
    // sliding block's rings or a sealed full block's edge store; nothing for another full block.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const LayerPlan& p,
                                                                    std::uint32_t sequence) const {
        if (p.full && !kv.sealed()) { return {}; }
        if (p.full) {
            const std::size_t bytes = sealed.edge_bytes() / 2;
            auto* edges             = static_cast<std::uint8_t*>(p.edges.p) + 2 * bytes * sequence;
            return {{edges, bytes}, {edges + bytes, bytes}};
        }
        const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
        return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) { throw std::logic_error("flint: an executor without checkpoints"); }
        if (spine) {
            const std::uint32_t live = spine->lane(sequence), kept = spine->lane(sequence, 1);
            spine->copy_lane(save ? live : kept, save ? kept : live, stream);
        }
        for (const LayerPlan& p : layers) {
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                auto* kept = static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second;
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first, save ? rings[i].first : kept,
                                           rings[i].second, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The full-attention rows of `tokens` positions.
    [[nodiscard]] std::uint64_t full_bytes(std::uint32_t tokens) const {
        std::uint64_t bytes = 0;
        for (const LayerPlan& p : layers) {
            if (p.full) { bytes += std::uint64_t(kv_heads) * tokens * full_row_bytes(); }
        }
        return bytes;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        std::uint64_t bytes = full_bytes(position);
        for (const LayerPlan& p : layers) {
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
            throw std::invalid_argument("flint image: pages do not hold the image");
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
        // Each head's positions [begin, end) of a full-attention layer, area by area (F16 K and V,
        // the planes' codes and scales, or the sealed pages of every head).
        const auto full = [&](const LayerPlan& p, std::size_t begin, std::size_t end) {
            for (const KvArea* area : full_areas(p)) {
                auto* base = static_cast<std::uint8_t*>(area->p) +
                             std::size_t(sequence) * area->rows * area->row_bytes +
                             begin * area->position_bytes;
                for (int h = 0; h < area->rows; ++h) {
                    copy(base + h * area->row_bytes, (end - begin) * area->position_bytes);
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
            if (p.full) { full(p, whole, position); }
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
            throw std::invalid_argument("flint load_image: invalid image");
        }
        back(sequence, image.position, false);
        copy_image(sequence, image.position, pages, page_bytes, false, false);
        positions.at(sequence)  = image.position;
        image_floors.loaded(sequence);
        ring_floor.at(sequence) = image.position;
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
    }

    // A position's window lies in the rings while the sequence has written fewer positions past
    // it than the rings hold beyond the window and a round's drafts, and the rings held the
    // window before it when they last came whole. The full-attention rows are kept by position; a
    // sealed cache's edge store holds fewer than the rings.
    [[nodiscard]] std::int64_t rewind_slack() const {
        const std::int64_t rings = std::int64_t(ring) - window - std::int64_t(verify_drafts);
        return kv.sealed() ? std::min<std::int64_t>(
                                 rings, models::SealedSequences::rewind_reach(verify_drafts))
                           : rings;
    }

    std::uint32_t rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
        if (position < ring_floor.at(sequence) || position > positions.at(sequence)) { return 0; }
        return std::uint32_t(std::max<std::int64_t>(0, rewind_slack()));
    }

    bool rewind(std::uint32_t sequence, std::uint32_t tokens) {
        const std::uint32_t at = positions.at(sequence);
        if (tokens > at || at - tokens < ring_floor[sequence] ||
            std::int64_t(tokens) > rewind_slack()) {
            return false;
        }
        positions[sequence] = at - tokens;
        image_floors.lower(sequence, at - tokens);
        return true;
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, options)) {}

Executor::~Executor() = default;

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    auto out = rank_memory(0);
    for (std::size_t rank = 1; rank < impl_->expert_peers.size(); ++rank) {
        out.workspace_bytes += rank_memory(rank).workspace_bytes;
    }
    return out;
}

ExecutorMemory Executor::rank_memory(std::size_t rank) const {
    const auto exchange = impl_->expert_exchange ? impl_->expert_exchange->device_bytes(rank) : 0;
    const auto head     = impl_->divided_head ? impl_->divided_head->device_bytes(rank) : 0;
    if (rank != 0) {
        const auto& peer = impl_->expert_peers.at(rank);
        ExecutorMemory out;
        out.workspace_bytes = exchange + head + peer.workspace->capacity() + peer.grouped.bytes;
        return out;
    }
    return ExecutorMemory{.kv_bytes        = impl_->kv_bytes,
                          .kv_backed_bytes = impl_->kv_backed.load(std::memory_order_relaxed),
                          .kv_grows        = impl_->growing,
                          .kv_pages          = impl_->pages ? impl_->pages->pages() : 0,
                          .kv_page_bytes     = impl_->pages ? impl_->pages->page_bytes() : 0,
                          .kv_page_positions = impl_->pages ? impl_->pages->positions(0) : 0,
                          .workspace_bytes = impl_->workspace_bytes + impl_->mask_full.bytes +
                                             impl_->full_stage_k.bytes + impl_->full_stage_v.bytes +
                                             impl_->expert_pack.bytes + impl_->grouped.bytes +
                                             exchange + head,
                          .drafter_bytes   = impl_->spine ? impl_->spine->device_bytes() : 0,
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

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)  = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->ring_floor.at(sequence) = 0;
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

void Executor::warm_up() {
    impl_->warm_up();
    check_experts();
}

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
}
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
                       std::uint32_t logit_rows, std::uint32_t state_at) {
    impl_->forward(sequence, tokens, logit_rows, {}, 0, state_at);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    impl_->forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), lengths);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) { impl_->forward_pieces(pieces); }

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    impl_->score(sequence, tokens, first_row, take);
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->span_tokens != 0 ? impl_->span_tokens : impl_->options.prefill_chunk;
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    std::vector<std::int32_t> chunk(prompt.begin(), prompt.end());
    chunk.insert(chunk.end(), tokens.begin(), tokens.end());
    impl_->forward(sequence, chunk, static_cast<std::uint32_t>(lengths.size()), lengths,
                   static_cast<std::uint32_t>(prompt.size()));
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    impl_->decode(sequences, tokens);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (rows == 0 || rows > kMaxLogitRows) {
        throw std::invalid_argument("flint logits: invalid row count");
    }
    return Tensor(impl_->logits_bf16.p, DType::BF16,
                  {impl_->vocab, static_cast<std::int32_t>(rows)});
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts; }

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    impl_->verify(sequences, tokens, widths);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    impl_->commit(sequences, kept);
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence) {
    impl_->draft(sequences, anchors, k, drafts, confidence);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    impl_->snapshot(sequence, out);
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    impl_->restore(sequence, from);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    return impl_->rewind_reach(sequence, position);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->rewind(sequence, tokens);
}

} // namespace ninfer::models::flint
