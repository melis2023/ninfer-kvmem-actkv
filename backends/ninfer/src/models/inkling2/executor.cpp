#include "models/inkling2/executor.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/pdl_scope.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_page.h"
#include "core/host_kv_arena.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/tensor_parallel.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/divided_head.h"
#include "models/dspine/runtime.h"
#include "models/expert_matrix_scratch.h"
#include "models/inkling2/cpu_experts.h"
#include "models/inkling2/kernels.h"
#include "models/inkling2/kv_planes.h"
#include "models/inkling2/vision.h"
#include "models/sealed_sequences.h"
#include "models/weight_read_ahead.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/loop.h"
#include "ninfer/ops/moe_expert_prefetch.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/weight_input.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/dense_rows.h"

#include <cuda_fp16.h>
#include <cstdio>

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
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2 {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;
constexpr int kD             = 128; // head width
constexpr int kTaps          = 4;
constexpr int kPool          = 8; // residual states one call keeps at once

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
        throw std::invalid_argument("inkling2: projection parts are not one stored parent");
    }
    return ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs)).weight;
}

// The matrices of `ids`: one when they are rows of one stored parent, else each on its own (a
// mixed-format GGUF stores Q, the gate and the relative feature in different formats).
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

void require_gguf(const Model& model, WeightId id, const Weight& w) {
    if (!is_gguf(w.qtype) && w.qtype != QType::BF16) {
        throw std::invalid_argument(model.weight(id).name + ": Inkling 2 runs GGUF block or BF16 "
                                    "matrices (" + std::to_string(int(w.qtype)) + ")");
    }
}

std::int64_t row_bytes(const Weight& w) {
    if (w.qtype == QType::BF16) { return std::int64_t(w.k) * 2; }
    const auto block = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / block.elements) * block.bytes;
}

// A context-sized cache plane: rows of `row_bytes`, `rows` of them for each owner (a sequence's
// KV heads), `position_bytes` a position. Owned whole, or, beside an elastic expert cache, a
// growable region whose rows are backed only as far as their owner has reached (Impl::back).
struct KvArea {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    int rows = 0;
    std::vector<std::uint32_t> backed; // positions backed, by owner

    KvArea() = default;
    KvArea(std::size_t owners, int rows_per_owner, std::size_t row, std::size_t position,
           bool growing, int device)
        : bytes(owners * std::size_t(rows_per_owner) * row), row_bytes(row), position_bytes(position),
          rows(rows_per_owner), backed(owners, 0) {
        if (growing) {
            region = GrowableRegion(bytes, {.device = device});
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
};

// A stored layer's matrices and vectors.
struct LayerPlan {
    bool full = false;
    std::vector<Weight> query; // one [Q; gate; relative] parent, or its parts
    int query_rows = 0;
    Weight key, value, output;
    const float *query_norm = nullptr, *key_norm = nullptr, *value_norm = nullptr,
                *input_norm = nullptr;
    const float *sinks = nullptr, *query_clip = nullptr, *relative_clip = nullptr,
                *distances = nullptr, *key_conv = nullptr, *value_conv = nullptr,
                *output_conv = nullptr, *key_taps = nullptr, *value_taps = nullptr;
    const float *attention_mix = nullptr, *ffn_mix = nullptr, *ffn_norm = nullptr;
    int mix_queries = 0;
    // MoE.
    const float *router = nullptr, *router_bias = nullptr, *moe_conv = nullptr,
                *gate_up_scale = nullptr, *down_scale = nullptr;
    int delivery_layer = -1;
    gguf::GgmlType gate_up_type{}, down_type{};
    bool bf16  = false; // BF16 experts (both banks), multiplied by ops::bf16_expert_rows
    bool mxfp8 = false; // MXFP8 experts (both banks), multiplied by ops::mxfp8_expert_rows
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    DeviceBuffer tables; // pointers: [E] gate, [E] up, [E] gate_up, [E] down
    bool gate_up_aligned16 = true, down_aligned16 = true;
    std::vector<DeviceBuffer> peer_tables; // expert parallelism: rank r's (r > 0)
    // Expert parallelism: rank r's [E] INT32 flags of the experts it holds, on its device, and
    // their count.
    std::vector<DeviceBuffer> expert_held;
    std::vector<int> expert_held_count;
    // A core layer's message queries [4][H] and its controllers of Q, K, V and the MoE input.
    const float* loop_queries = nullptr;
    std::array<const float*, 4> control_down{}, control_gain{}, control_forget{};
};

// One visit of a stored layer: its caches.
struct VisitPlan {
    std::uint32_t layer = 0, pass = 0;
    bool full = false;
    bool save_prelude = false; // the core's first visit of the first pass
    bool restart      = false; // the core's first visit of a later pass
    bool control      = false; // a later pass's core visit
    bool start        = false; // the layer starts a residual block
    // LoopCD-Logits: a visit of the coda from the reference pass's core output (after the model's
    // visits), and the first of them.
    bool reference       = false;
    bool reference_start = false;
    // The visit whose caches this one reads and writes (--loop-kv: a core layer's last pass), or
    // -1: its own. A visit that uses another's owns no caches or checkpoint.
    int store = -1;
    // The F16 K and V caches: [sequences][kv heads][slots][D]. A quantized full visit has none;
    // its rows live in its code and scale planes.
    KvArea k, v;
    // The quantized planes' codes and scales (a full visit of a quantized run): the same
    // [sequences][kv heads][slots] addressing, one row of codes and one of scales per slot. A
    // sealed run's keeps its pages in k_codes and v_codes, a row a sequence, beside its edge store
    // (models/sealed_sequences.h).
    KvArea k_codes, k_scales, v_codes, v_scales;
    DeviceBuffer edges;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0;
    // Every sequence's rings, or edge store in a sealed full visit, K then V.
    std::vector<DeviceBuffer> checkpoint;
    int pool_plane = -1; // paged: the visit's first plane in the pool (-1: none)
};

struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed = false;
};

// A DSpark drafter layer: its matrices (rows of the stored parents), vectors and caches.
struct SparkLayer {
    Weight query, key, value, output, context_key, context_value, gate, up, down;
    const float *context_norm = nullptr, *attention_norm = nullptr, *ffn_norm = nullptr,
                *query_norm = nullptr, *key_norm = nullptr, *context_key_norm = nullptr;
    VisitPlan cache; // full, k, v, slots, ring, strides, checkpoint
};

// The DSpark drafter (Model::dspark()): its layers, the taps it reads, every sequence's ring of
// recurrent-head contexts ([sequences][kR][hidden] FP32, position p in slot p % kR) and its
// checkpoint, the recurrent head's weights (its output M BF16 [vocab][256] and bias c FP32 [vocab]
// fold the release's head in), and a round's device state.
struct Spark {
    const DSparkConfig* config = nullptr;
    std::vector<SparkLayer> layers;
    const float *mix = nullptr, *context_norm = nullptr, *final_norm = nullptr,
                *mask_embedding = nullptr, *joint = nullptr, *joint_bias = nullptr,
                *markov_out_bias = nullptr;
    const __nv_bfloat16 *markov_embed = nullptr, *markov_out = nullptr;
    // tap_after[v]: the stored tap (0..taps - 2) visit v's output is, or -1; the last tap is the
    // final hidden.
    std::vector<int> tap_after;
    int taps = 0, block = 0, window = 0;
    // A matrix of the drafter is BF16 (a drafter GGUF stored in BF16): its calls run on BF16 rows,
    // which its GGUF matrices, if any, multiply as well; else on q8_1 rows.
    bool bf16 = false;
    DeviceBuffer contexts, contexts_kept, state, prev, drafts, confidence;
    std::unique_ptr<PinnedHostBuffer> host;
    std::unique_ptr<CudaCompletionEvent> copied;
    // Sampled drafts (ExecutorOptions::sampled_drafts): a row's config, then its keys.
    DeviceBuffer sampling;
    std::unique_ptr<PinnedHostBuffer> host_sampling;
    std::uint64_t bytes = 0; // beside the caches (in kv_bytes)
};

// The residual states of a call: buffers of [T][H] FP32 rows, and which of them the blocks, the
// current state, the prelude's output, the previous pass's states and LoopCD's reference pass's
// are: its current state, and its core blocks after the first (LoopCD-Hidden) or all the blocks
// the coda reads after it (LoopCD-Logits).
struct States {
    std::array<float*, kPool> buffers{};
    std::vector<int> blocks, prelude_blocks, bank, ref_blocks;
    int cur = -1, prelude_cur = -1, bank_last = -1, ref_cur = -1;

    [[nodiscard]] bool used(int i) const {
        const auto in = [i](const std::vector<int>& list) {
            return std::find(list.begin(), list.end(), i) != list.end();
        };
        return i == cur || i == prelude_cur || i == bank_last || i == ref_cur || in(blocks) ||
               in(prelude_blocks) || in(bank) || in(ref_blocks);
    }
    [[nodiscard]] int acquire() const {
        for (int i = 0; i < kPool; ++i) {
            if (!used(i)) { return i; }
        }
        throw std::logic_error("inkling2: residual state pool exhausted");
    }
};

} // namespace

struct Executor::Impl {
    DirectionState directions;
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    const TextConfig& config;
    cudaStream_t stream = nullptr;
    int hidden = 0, query_heads = 0, kv_heads = 0, vocab = 0, window = 0, ring = 0,
        global_slots = 0, prefill_ring = 0;
    int kvd = 0, slot_floats = 0; // K's (and V's) width, a history slot's floats
    // The most drafts a verification takes per sequence: the drafter's or a context lookup's.
    std::uint32_t verify_drafts = 0;
    float eps = 1e-6f;
    KvFormat kvfmt;                 // the full-attention visits' storage
    models::SealedSequences sealed; // a sealed run's full visits' calls (kvfmt.sealed())
    DeviceBuffer staging_k, staging_v;
    bool growing = false;
    // Visit-by-visit prompt spans (forward_span): with host or disk experts, every chunk of a span
    // passes a visit before any passes the next, so the visit's missing experts cross the bus once
    // for the span instead of once a chunk. span_capacity: the most tokens the staging takes for
    // one (0: spans off); span_tokens: the planned span (0: off). Beside an elastic expert cache a
    // span borrows its chunks' call buffers from the cache (span_borrow) and gives them back after
    // it; a fixed cache leaves them in the workspace.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_capacity = 0, span_tokens = 0;
    bool span_borrow = false;
    std::vector<KvArea*> sequence_areas;
    std::atomic<std::uint64_t> kv_backed{0};
    std::uint64_t kv_fixed = 0;
    // Where the sequences' full-attention visits' caches cannot all reach max_context, the device
    // bytes they share (ExecutorOptions::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    // The shared pool of the eight full-attention visits' planes. One page group is 64 positions of
    // every visit's planes: four of a quantized visit, two of a sealed one. A lane leases groups on
    // admission and its row of the execution table maps its groups. The windowed rings, the
    // convolution histories, the ring checkpoints and the drafters' caches keep their dense
    // buffers.
    bool paged = false;
    std::unique_ptr<DeviceBuffer> pool_buffer; // the pool's planes and the execution tables
    std::unique_ptr<DeviceKVPagePool> pool;
    std::unique_ptr<KVExecutionTablePool> tables;
    std::vector<KVExecutionRowLease> execution_rows;
    std::vector<DeviceKVPageReservation> page_reservations; // per sequence, the admission grant
    std::vector<std::vector<DeviceKVPageLease>> owned_leases;
    static constexpr std::uint32_t page_tokens = kPagedKVPageSize;
    std::uint32_t lane_pages       = 0; // page groups a lane may reach (its full window)
    std::uint32_t pool_pages       = 0; // the pool's capacity
    std::uint64_t page_group_bytes = 0; // bytes of one group, all planes of all visits
    std::atomic<std::uint64_t> kv_peak{0};
    std::vector<LayerPlan> layers;
    std::vector<VisitPlan> visits;
    // The model's visits (config.visit_count()); LoopCD-Logits's reference coda follows them.
    std::size_t main_visits = 0;
    // LoopCD-Logits (Logits or Adaptive with a weight): the reference head's logits of up to
    // kHeadRows columns, and the weight as a one-lane ops::LoopLaneOmega (the lane's weight and
    // the one row every column belongs to).
    bool cd_logits = false;
    DeviceBuffer cd_reference_logits, cd_lane_omega, cd_lane_rows;
    // The convolutions' histories: [sequences][visits][kHistory][slot_floats], each slot K's,
    // V's, the attention output's and the MoE output's raw inputs; and their checkpoint.
    DeviceBuffer history, history_kept;
    std::uint64_t history_bytes = 0;
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    // This rank's experts over every delivered layer.
    std::uint64_t delivered_experts = 0;
    // A one-row decode call's read-ahead of each visit's likely experts into L2
    // (ops/moe_expert_prefetch.h): while visit v's experts run, visit v + 1's router guesses from
    // v's MoE input on guess_stream; visit v + 1 reads the guessed experts there once its
    // projections are done, beside its attention. guess_budget experts a visit (0: off), only in
    // the layers whose guessed experts fit it (guess_layer). Calls of several rows read none: two
    // guesses a row or fewer slowed DSpark decode on an RTX 4090 by about 3%.
    int guess_budget = 0;
    std::vector<char> guess_layer;
    cudaStream_t guess_stream = nullptr;
    cudaEvent_t guess_fork = nullptr, guess_done = nullptr;
    DeviceBuffer guess_logits, guess_ids;
    // A narrow decode call reads each visit's weights into the L2 cache ahead of the kernels that
    // take them (models/weight_read_ahead.h), as many as the cache holds beside the visit's
    // experts (ahead_room). Null with host or disk experts, with expert parallelism, and on a
    // device whose L2 cache is too small for it.
    std::unique_ptr<models::WeightReadAhead> ahead;

    struct ExpertPeer {
        cudaStream_t stream = nullptr;
        std::unique_ptr<WorkspaceArena> workspace;
    };
    std::vector<ExpertPeer> expert_peers;
    std::unique_ptr<ExpertParallelExchange> expert_exchange;
    DeviceBuffer expert_pack;
    std::unique_ptr<models::DividedHead> divided_head;
    mutable std::mutex expert_stats_mutex;
    ExpertDeliveryStats expert_startup_stats;
    // head: the vocabulary's rows; head_tiles: the stored rows the matrix kernel reads for them,
    // whole 128-row tiles (the GGUF pads the vocabulary past them).
    Weight embedding, head, head_tiles;
    // A model whose attention output, experts or head is BF16 (or MXFP8) runs every call on BF16
    // rows: those products read no q8_1 form.
    bool bf16_rows = false;
    // A BF16 attention input projection (query, gate, relative, key or value) beside GGUF block
    // matrices elsewhere (GSQ-RCO's relative features): it multiplies the call's BF16 rows, which
    // a call of q8_1 rows then writes as well, and the other products keep their q8_1 form.
    bool attention_bf16 = false;
    const float *embedding_norm = nullptr, *final_norm = nullptr, *output_mix = nullptr;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came whole from a prompt, a checkpoint or
    // an image (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    DeviceBuffer d_tokens, d_positions, d_sequences, d_starts;
    DeviceBuffer d_lanes; // a sealed run's: 0, 1, ..., the sequences
    std::unique_ptr<PinnedHostBuffer> h_staging;
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    std::unique_ptr<WorkspaceArena> workspace;
    std::size_t workspace_bytes = 0;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    std::map<std::uint32_t, GraphEntry> graphs;
    std::vector<std::uint32_t> verify_widths;
    std::unique_ptr<dspine::Runtime> spine;
    // The spine drafter's tap of each visit's output state (-1: none), and of the final norm's
    // rows (DFlash2's last tap; -1 for DSpine).
    std::vector<int> spine_tap_after;
    int spine_final_tap = -1;
    std::unique_ptr<Spark> spark;
    // The vision tower and its buffers: an image's patches, a span's rows.
    std::unique_ptr<VisionTower> tower;
    DeviceBuffer d_media;

    static constexpr int kR = Executor::kHistory;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o)
        : model(m), device(d), options(o), config(m.config()) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("inkling2 executor: invalid options");
        }
        if (device.size() != 1 && !model.expert_parallel()) {
            throw std::invalid_argument("Inkling 2 runs on one device, or divides its experts over "
                                        "several");
        }
        if (options.draft_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1 ||
            options.lookup_tokens > std::uint32_t(gguf::kMaxVectorColumns) - 1) {
            throw std::invalid_argument("inkling2 executor: at most 7 drafts a round");
        }
        verify_drafts = std::max(options.draft_tokens, options.lookup_tokens);
        if (options.dspark &&
            (!model.dspark() || options.dspine || options.dflash2 || options.draft_tokens == 0 ||
             options.draft_tokens + 1 > model.dspark_config()->block_size)) {
            throw std::invalid_argument("inkling2 executor: DSpark drafting needs the model's "
                                        "drafter and 1 to its block less one drafts a round");
        }
        if (options.dflash2 &&
            (!model.dflash2() || options.dspine || options.draft_tokens == 0 ||
             options.draft_tokens + 1 > model.dflash2_config()->block_size)) {
            throw std::invalid_argument("inkling2 executor: DFlash2 drafting needs the model's "
                                        "drafter and 1 to its block less one drafts a round");
        }
        if (options.loop_cd_omega != 0.0F &&
            (config.num_passes < 2 || options.loop_cd_reference + 1 >= config.num_passes)) {
            throw std::invalid_argument(
                config.num_passes < 2
                    ? "Inkling 2: --loop-cd-omega needs a looped core; this model runs its layers "
                      "once"
                    : "inkling2 executor: LoopCD's reference is a pass before the last");
        }
        cd_logits = options.loop_cd_omega != 0.0F && options.loop_cd_mode != LoopCdMode::Hidden;
        if (cd_logits && config.core_end >= config.num_hidden_layers) {
            throw std::invalid_argument("Inkling 2: LoopCD-Logits runs the coda a second time; "
                                        "this model has no layer after its core");
        }
        stream = device.stream;
        const int device_id = device.rank(0).device;
        kvfmt = kv_format(o.kv_cache);
        paged               = options.paged_kv_budget_bytes != 0;
        if (paged && !kvfmt.quantized() && !kvfmt.sealed()) {
            throw std::invalid_argument(
                "Inkling 2: --kv-page-budget requires quantized or sealed KV");
        }
        growing     = !paged && !model.expert_banks().empty() && !options.expert_cache_bytes &&
                      vmm::granularity(device_id) != 0;
        hidden      = int(config.hidden_size);
        query_heads = int(config.num_attention_heads);
        kv_heads    = int(config.num_key_value_heads);
        vocab       = int(config.unpadded_vocab_size);
        window      = int(config.sliding_window);
        eps         = config.rms_norm_eps;
        kvd         = kv_heads * kD;
        slot_floats = 2 * kvd + 2 * hidden;
        if (int(config.head_dim) != kD || int(config.conv_taps) != kTaps) {
            throw std::invalid_argument("inkling2 executor: heads of 128 values and 4 taps");
        }
        if (verify_drafts + 3 >= std::uint32_t(kR)) {
            throw std::invalid_argument("inkling2 executor: drafts beyond the histories");
        }
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        // A verification writes a round's drafts past the window before keeping only some, and
        // rewind() goes back as far as the histories allow (kR less the taps and the drafts): the
        // ring holds the window and kR slots beyond it, no more, since 40 visits keep one each.
        ring         = int(round_up(config.sliding_window + kR, 16));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        positions.assign(options.sequences, 0);
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        const auto& w  = model.weights();
        embedding      = native_weight(model.weight(w.token_embedding).view);
        head           = matrix(model, {w.output_head});
        head_tiles     = head;
        head_tiles.n   = int(round_up(std::size_t(vocab), 128));
        if (head.n < vocab || head_tiles.n > head.n) {
            throw std::invalid_argument("inkling2: the head holds " + std::to_string(head.n) +
                                        " rows, not the vocabulary in whole 128-row tiles");
        }
        head.n = vocab;
        embedding_norm = fp32(model, w.embedding_norm, hidden);
        final_norm     = fp32(model, w.final_norm, hidden);
        output_mix     = fp32(model, w.output_mix, hidden);
        require_gguf(model, w.token_embedding, embedding);
        require_gguf(model, w.output_head, head);
        // The token table is only read row by row (table_rows), so its format leaves the calls'
        // forms alone.
        bf16_rows = head.qtype == QType::BF16;
        if (options.dspine && (model.dspine() == nullptr || options.draft_tokens == 0 ||
                               options.draft_tokens + 1 > model.dspine()->config().block_size)) {
            throw std::invalid_argument("inkling2 executor: DSpine drafting needs the model's "
                                        "drafter and 1 to its block less one drafts a round");
        }
        // The model's visits, then LoopCD-Logits's reference coda: each coda layer once more.
        auto schedule = config.visits();
        main_visits   = schedule.size();
        if (cd_logits) {
            for (std::uint32_t layer = config.core_end; layer < config.num_hidden_layers; ++layer) {
                schedule.emplace_back(layer, 0U);
            }
        }
        const int sequences  = int(options.sequences);
        const std::vector<int> stores = loop_stores(schedule);
        const std::size_t row_f16 = std::size_t(kD) * sizeof(__half);
        const std::size_t full_slot_bytes = full_position_bytes() * std::size_t(sequences);
        lane_pages = std::uint32_t(global_slots) / page_tokens;
        {
            // Sequences that share their full visits' room need one whole context of them
            // (ExecutorOptions::share_context).
            const std::size_t full_bytes =
                sharing() ? full_position_bytes() : full_slot_bytes;
            std::size_t needed = 0;
            for (std::size_t v = 0; v < schedule.size(); ++v) {
                const std::uint32_t layer = schedule[v].first;
                if (stores[v] >= 0) { continue; }
                needed += config.full_attention[layer]
                              ? (paged ? 0 : std::size_t(global_slots) * full_bytes)
                              : (options.checkpoints ? 2 : 1) * std::size_t(ring) * 2 *
                                    std::size_t(kv_heads) * row_f16 * std::size_t(sequences);
                if (config.full_attention[layer] && kvfmt.sealed()) {
                    needed += (options.checkpoints ? 2 : 1) *
                              models::SealedSequences::edge_bytes(geometry()) *
                              std::size_t(sequences);
                }
            }
            needed += (options.checkpoints ? 2 : 1) * std::size_t(sequences) * schedule.size() *
                      kR * std::size_t(slot_floats) * 4;
            needed += std::size_t(prefill_ring) * 2 * kv_heads * row_f16;
            if (options.dspine) {
                needed += dspine::Runtime::planned_bytes(*model.dspine(), DType::FP32,
                                                         spine_options());
            }
            if (options.dflash2) {
                needed += dspine::Runtime::planned_bytes(*model.dflash2_config(), *model.dflash2(),
                                                         DType::FP32, spine_options());
            }
            if (options.dspark) { needed += spark_planned_bytes(); }
            if (cd_logits) { needed += std::size_t(vocab) * kHeadRows * 2; }
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            const std::size_t reserve = start_reserve();
            if (paged) {
                // Each page group holds every full visit's rows. The published rows
                // have a separate, fixed size. One maximum-length request must always fit.
                std::size_t visits_in_pool = 0;
                for (std::size_t v = 0; v < schedule.size(); ++v) {
                    if (stores[v] < 0 && config.full_attention[schedule[v].first]) {
                        ++visits_in_pool;
                    }
                }
                if (!visits_in_pool) {
                    throw std::invalid_argument("Inkling 2: no KV visits to pool");
                }
                page_group_bytes =
                    std::uint64_t(page_tokens) * visits_in_pool * full_position_bytes();
                const auto ceiling = std::min(std::uint64_t(lane_pages) * sequences,
                                              options.paged_kv_budget_bytes / page_group_bytes);
                if (ceiling < lane_pages) {
                    throw InsufficientMemory(
                        "Inkling 2: --kv-page-budget must hold one sequence of " +
                        std::to_string(options.max_context) + " positions. Set at least " +
                        std::to_string((page_group_bytes * lane_pages + (1ULL << 20) - 1) >> 20) +
                        " MiB");
                }
                pool_pages = std::uint32_t(ceiling);
                needed += std::size_t(pool_pages) * page_group_bytes +
                          round_up(std::uint64_t(lane_pages) * sequences * 4, 256);
            }
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Inkling 2: the KV caches, histories, checkpoints and drafter state of " +
                    std::to_string(sequences) + " sequence(s) of " +
                    std::to_string(options.max_context) + " tokens need " +
                    std::to_string(needed >> 20) + " MiB beside " + std::to_string(reserve >> 20) +
                    " MiB for the workspace and CUDA graphs, and " +
                    std::to_string(free_bytes >> 20) +
                    " MiB are free after the weights; lower --max-concurrency or --max-context");
            }
        }
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            layers.push_back(plan_layer(i));
        }
        // A pooled run's are built with its pool.
        if (kvfmt.sealed() && !paged) {
            sealed =
                models::SealedSequences(kvfmt.storage, geometry(), sequences, global_slots, true);
        }
        int pool_planes = 0;
        for (std::size_t v = 0; v < schedule.size(); ++v) {
            const auto [layer, pass] = schedule[v];
            VisitPlan p;
            p.layer        = layer;
            p.pass         = pass;
            p.full         = config.full_attention[layer];
            p.save_prelude = config.core(layer) && layer == config.core_start && pass == 0;
            p.restart      = config.core(layer) && layer == config.core_start && pass > 0;
            p.control      = config.core(layer) && pass > 0;
            p.start        = layer % config.block_size == 0;
            p.reference       = v >= main_visits;
            p.reference_start = v == main_visits;
            p.store        = stores[v];
            p.slots        = p.full ? global_slots : ring;
            p.ring         = p.full ? 0 : ring;
            p.head_stride  = std::int64_t(p.slots) * kD;
            p.seq_stride   = p.head_stride * kv_heads;
            const bool grows = growing && p.full;
            if (p.store >= 0) {
                visits.push_back(std::move(p));
                continue;
            }
            if (p.full && kvfmt.sealed()) {
                p.edges = DeviceBuffer(models::SealedSequences::edge_bytes(geometry()) *
                                       std::size_t(sequences));
                p.edges.fill(0);
                kv_bytes += p.edges.bytes;
            }
            if (p.full && paged) {
                p.pool_plane = pool_planes; // the pool holds the visit's planes
                pool_planes += kvfmt.sealed() ? 2 : 4;
            } else if (p.full && kvfmt.sealed()) {
                for (const bool values : {false, true}) {
                    KvArea& area = values ? p.v_codes : p.k_codes;
                    area         = KvArea(std::size_t(sequences), 1, sealed.sequence_bytes(values),
                                          sealed.position_bytes(values), grows, device_id);
                    kv_bytes += area.bytes;
                }
            } else if (p.full && kvfmt.quantized()) {
                // One code and one scale area per plane; a row is one head's whole block of
                // slots (the F16 caches' row shape), position_bytes one slot's codes or scales.
                const auto area = [&](KvCoding coding) {
                    const std::size_t code  = std::size_t(kv_code_bytes(coding));
                    const std::size_t scale = std::size_t(kv_scale_bytes(coding));
                    KvArea codes(std::size_t(sequences), kv_heads,
                                 std::size_t(p.slots) * code, code, grows, device_id);
                    kv_bytes += codes.bytes;
                    KvArea scales(std::size_t(sequences), kv_heads,
                                  std::size_t(p.slots) * scale, scale, grows, device_id);
                    kv_bytes += scales.bytes;
                    return std::pair<KvArea, KvArea>(std::move(codes), std::move(scales));
                };
                auto k     = area(kvfmt.key.coding);
                p.k_codes  = std::move(k.first);
                p.k_scales = std::move(k.second);
                auto v      = area(kvfmt.value.coding);
                p.v_codes   = std::move(v.first);
                p.v_scales  = std::move(v.second);
            } else {
                for (KvArea* area : {&p.k, &p.v}) {
                    *area = KvArea(std::size_t(sequences), kv_heads,
                                   std::size_t(p.head_stride) * sizeof(__half), row_f16, grows,
                                   device_id);
                    kv_bytes += area->bytes;
                }
            }
            if (options.checkpoints) {
                for (const auto& r : ring_buffers(p, 0)) {
                    p.checkpoint.emplace_back(r.second * std::size_t(sequences));
                    kv_bytes += p.checkpoint.back().bytes;
                }
            }
            visits.push_back(std::move(p));
        }
        {
            history_bytes = std::size_t(sequences) * visits.size() * kR * slot_floats * 4;
            history       = DeviceBuffer(history_bytes);
            history.fill(0);
            if (options.checkpoints) {
                history_kept = DeviceBuffer(history_bytes);
                history_bytes *= 2;
            }
            kv_bytes += history_bytes;
            const std::size_t staging = std::size_t(prefill_ring) * kv_heads * row_f16;
            staging_k = DeviceBuffer(staging);
            staging_v = DeviceBuffer(staging);
            staging_k.fill(0);
            staging_v.fill(0);
            kv_bytes += 2 * staging;
        }
        // A full visit's decode or verification row splits its keys so that one row's blocks
        // number about two per multiprocessor on tensor cores, at most 512 (the combine's
        // capacity); the kernel uses fewer while the keys are short (active_splits). Every row of
        // every call splits alike, so a verification row computes what a decode step at its
        // position computes. On an RTX 3090 (82 multiprocessors, 8 KV heads) the tensor-core
        // kernel read 114,754 MXFP8 keys in 294 us with 20 splits, 297 with 30, 328 with 21 (some
        // multiprocessors three blocks), 349 with 41 and 434 with 10; four verification rows took
        // 689 us with 20, 688 with 10 and 694 with 30; after 32,070 keys 20 splits took 94 us and
        // 41 took 110. Volta's SIMT kernel keeps about 32 blocks a multiprocessor.
        // A window visit's row splits its window of keys so that one row's blocks fill one wave of
        // the tensor-core kernel, at most 12 splits (kernels::window_decode_splits); every row of
        // every call splits alike here too. Random F16 rings of 1,024 keys, us a call for one,
        // four and eight rows against the 16 splits before: 23.1, 42.3 and 74.0 against 27.8, 54.3
        // and 95.3 with 10 on an RTX 3060 (28 multiprocessors, three blocks each: 16 took two
        // waves); with 12, 13.4, 21.1 and 30.3 against 13.7, 25.5 and 39.3 on an RTX 3090, 11.4,
        // 12.3 and 17.3 against 11.3, 16.2 and 20.6 on an RTX 4090, 10.7, 11.4 and 18.1 against
        // 10.5, 14.8 and 20.3 on an RTX 5090. Volta's SIMT kernel keeps 16.
        const int sms = device.multiprocessor_count();
        const int kv_divisor = std::max(1, kv_heads);
        const bool pre_turing = ops::kBuildPreTuring &&
                                (ops::device_tier(device.rank(0).device) == ops::DeviceTier::Volta ||
                                 ops::device_tier(device.rank(0).device) == ops::DeviceTier::Pascal);
        decode_splits_full = pre_turing ? std::clamp((32 * sms + kv_divisor - 1) / kv_divisor, 1, 512)
                                        : std::clamp(2 * sms / kv_divisor, 1, 512);
        decode_splits_sliding = pre_turing ? 16 : kernels::window_decode_splits(sms, kv_heads, window);
        // Visit-by-visit prompt spans with host or disk experts (forward_span), unless a drafter
        // keeps a chunk's taps or a visit stores into another's caches (--loop-kv: a chunk's
        // earlier pass reads keys a later pass of the chunk before it writes).
        if (!model.expert_banks().empty() && !options.dspine && !options.dflash2 &&
            options.prefill_chunk > std::uint32_t(gguf::kMaxVectorColumns) &&
            std::none_of(visits.begin(), visits.end(),
                         [](const VisitPlan& p) { return p.store >= 0; })) {
            span_capacity = std::uint32_t(std::min<std::uint64_t>(
                options.max_context, std::uint64_t(kSpanChunks) * options.prefill_chunk));
            if (span_capacity <= options.prefill_chunk) { span_capacity = 0; }
        }
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        directions.init(options.directions.get(), options.sequences);
        d_starts    = DeviceBuffer(rows * 4);
        if (kvfmt.sealed()) {
            std::vector<std::int32_t> lanes(options.sequences);
            std::iota(lanes.begin(), lanes.end(), 0);
            d_lanes = DeviceBuffer(lanes.size() * 4);
            d_lanes.copy_from_host(lanes.data(), lanes.size() * 4);
        }
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        staged      = std::make_unique<CudaCompletionEvent>(device);
        logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2);
        if (cd_logits) {
            cd_reference_logits = DeviceBuffer(std::size_t(vocab) * kHeadRows * 2);
            cd_lane_omega       = DeviceBuffer(sizeof(float));
            cd_lane_rows        = DeviceBuffer(sizeof(std::int32_t));
            cd_lane_omega.copy_from_host(&options.loop_cd_omega, sizeof(float));
            cd_lane_rows.fill(0);
        }
        if (options.dspark) { plan_spark(device_id, sequences); }
        for (VisitPlan& p : visits) {
            if (!p.full || p.store >= 0 || paged) { continue; }
            for (KvArea* area : full_areas(p)) { sequence_areas.push_back(area); }
        }
        if (spark) {
            for (SparkLayer& l : spark->layers) {
                if (!l.cache.full) { continue; }
                sequence_areas.push_back(&l.cache.k);
                sequence_areas.push_back(&l.cache.v);
            }
        }
        kv_fixed = kv_bytes;
        if (growing) {
            for (KvArea* area : sequence_areas) { kv_fixed -= area->bytes; }
        }
        kv_backed = kv_fixed;
        if (paged) { build_pool(); }
        if (options.vision_max_patches > 0) { plan_vision(); }
        span_tokens     = plan_span();
        span_borrow     = growing && span_tokens != 0;
        workspace_bytes = plan_workspace() +
                          (span_tokens != 0 && !span_borrow ? span_buffers(span_tokens) : 0);
        if (tower) { workspace_bytes = std::max(workspace_bytes, tower->workspace_bytes()); }
        {
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (workspace_bytes + launch_reserve() + growable() > free_bytes) {
                throw InsufficientMemory(
                    "Inkling 2: the workspace of " + std::to_string(workspace_bytes >> 20) +
                    " MiB, " + std::to_string(growable() >> 20) +
                    " MiB for the growing caches and " + std::to_string(launch_reserve() >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading need more than the " +
                    std::to_string(free_bytes >> 20) +
                    " MiB free after the caches; lower --max-concurrency, --max-context or the "
                    "prompt chunk");
            }
        }
        workspace = std::make_unique<WorkspaceArena>(workspace_bytes);
        if (options.dspine || options.dflash2) { make_spine(); }
        allocate_expert_peers();
        if (!model.expert_banks().empty()) { plan_delivery(); }
        plan_guess();
        plan_ahead();
    }

    // The weight read-ahead of narrow decode calls over GGUF rows, with device experts on one
    // device. An RTX 3090's L2 cache admits no launch (ops::weight_read_ahead_budget).
    void plan_ahead() {
        if (model.expert_residency() != ExpertResidency::Device || model.expert_parallel() ||
            bf16_rows) {
            return;
        }
        ahead = std::make_unique<models::WeightReadAhead>();
        if (!ahead->active()) { ahead.reset(); }
    }

    // The L2 bytes a call of `rows` rows leaves the lanes in a visit of layer `p`: the cache less
    // the experts its rows route and those it guesses (`guessed`), which the visit streams while
    // the lanes' bytes wait for their kernels. Inkling 2 Mini (UD-IQ4_XS: experts of 4.3 MiB in 20
    // of 24 layers, a visit's output projection and router 8.3 MiB, the next visit's query, key
    // and value rows 20.0 MiB more), one request without drafts, a launch capped at
    //
    //   RTX 4090, 72 MiB of L2, 20.7 MiB left   20 MiB 155.5 tok/s, 24 MiB 152.5, 32 MiB 151.2;
    //                                           152.6 without the lanes
    //   RTX 5090, 96 MiB of L2, 40.5 MiB left   12 MiB 236.2 tok/s, 24 MiB 242.0, 36 MiB 243.2;
    //                                           232.9 without the lanes
    [[nodiscard]] std::int64_t ahead_room(const LayerPlan& p, int rows, bool guessed) const {
        const std::int64_t expert =
            2 * std::int64_t(config.moe_intermediate_size) * p.gate_up_row_bytes +
            std::int64_t(hidden) * p.down_row_bytes;
        const std::int64_t experts =
            std::int64_t(rows) * config.top_k_experts + (guessed ? guess_budget : 0);
        return ahead->budget() - experts * expert;
    }

    // Visit v's launch, at its start, in a call of `rows` rows: its layer's output projection and
    // router, then the next visit's query, key and value rows where the room holds them too.
    // Nothing where it does not hold the visit's own.
    void read_weights_ahead(std::size_t v, int rows, bool guessed) {
        const LayerPlan& p      = layers[visits[v].layer];
        const std::int64_t room = ahead_room(p, rows, guessed);
        models::WeightSpans spans;
        spans.add(p.output);
        spans.add(p.router, std::int64_t(config.num_experts) * hidden * 4);
        if (spans.bytes() > room) { return; }
        if (v + 1 < main_visits) {
            const LayerPlan& n = layers[visits[v + 1].layer];
            models::WeightSpans next;
            for (const Weight& w : n.query) { next.add(w); }
            next.add(n.key);
            next.add(n.value);
            if (spans.bytes() + next.bytes() <= room) { spans.add(next); }
        }
        ahead->launch(spans, stream);
    }

    void plan_guess() {
        if (model.expert_residency() != ExpertResidency::Device || model.expert_parallel() ||
            bf16_rows) {
            return;
        }
        const int width         = int(config.moe_intermediate_size);
        const auto expert_bytes = [&](const LayerPlan& p) {
            return std::size_t(2 * width) * std::size_t(p.gate_up_row_bytes) +
                   std::size_t(hidden) * std::size_t(p.down_row_bytes);
        };
        std::size_t smallest = 0;
        for (const LayerPlan& p : layers) {
            const std::size_t b = expert_bytes(p);
            smallest            = smallest == 0 ? b : std::min(smallest, b);
        }
        const int device_id = device.rank(0).device;
        guess_budget        = ops::moe_prefetch_budget(device_id, smallest);
        if (guess_budget == 0) { return; }
        guess_layer.assign(layers.size(), 0);
        for (std::size_t l = 0; l < layers.size(); ++l) {
            guess_layer[l] = ops::moe_prefetch_budget(device_id, expert_bytes(layers[l])) > 0;
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&guess_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&guess_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&guess_done, cudaEventDisableTiming));
        guess_logits = DeviceBuffer(std::size_t(config.num_experts) * 4);
        guess_ids    = DeviceBuffer(visits.size() * std::size_t(guess_budget) * 4);
    }

    LayerPlan plan_layer(std::uint32_t i) {
        const LayerWeights& lw = model.weights().layers[i];
        const AttentionWeights& aw = lw.attention;
        const int q = query_heads * kD, rel = int(config.relative_width);
        LayerPlan p;
        p.full  = config.full_attention[i];
        p.query = matrices(model, {aw.query, aw.gate, aw.relative});
        for (const Weight& part : p.query) { p.query_rows += part.n; }
        if (p.query_rows != 2 * q + query_heads * rel) {
            throw std::invalid_argument("inkling2: the query projections' rows");
        }
        p.key           = matrix(model, {aw.key});
        p.value         = matrix(model, {aw.value});
        p.output        = matrix(model, {aw.output});
        p.sinks         = fp32(model, aw.sinks, query_heads * hidden);
        p.query_clip    = fp32(model, aw.query_clip, q);
        p.relative_clip = fp32(model, aw.relative_clip, query_heads * rel);
        p.distances = fp32(model, aw.distances,
                           int(p.full ? config.relative_extent : config.sliding_window) * rel);
        p.key_conv    = fp32(model, aw.key_conv, kvd * kTaps);
        p.value_conv  = fp32(model, aw.value_conv, kvd * kTaps);
        p.output_conv = fp32(model, aw.output_conv, hidden * kTaps);
        if (p.full) {
            p.query_norm = fp32(model, *aw.query_norm, hidden);
            p.key_norm   = fp32(model, *aw.key_norm, hidden);
            p.value_norm = fp32(model, *aw.value_norm, hidden);
            p.key_taps   = fp32(model, *aw.key_taps, kv_heads * kTaps * hidden);
            p.value_taps = fp32(model, *aw.value_taps, kv_heads * kTaps * hidden);
        } else {
            p.input_norm = fp32(model, *aw.input_norm, hidden);
        }
        p.mix_queries = p.full ? 3 : 1;
        if (lw.attention_mix) {
            p.attention_mix = fp32(model, *lw.attention_mix, p.mix_queries * hidden);
        }
        p.ffn_mix  = fp32(model, lw.ffn_mix, hidden);
        p.ffn_norm = fp32(model, lw.ffn_norm, hidden);
        require_gguf(model, aw.key, p.key);
        require_gguf(model, aw.value, p.value);
        require_gguf(model, aw.output, p.output);
        for (const Weight& m : p.query) { require_gguf(model, aw.query, m); }
        bf16_rows = bf16_rows || p.output.qtype == QType::BF16;
        for (const Weight* m : {&p.key, &p.value}) {
            attention_bf16 = attention_bf16 || m->qtype == QType::BF16;
        }
        for (const Weight& m : p.query) { attention_bf16 = attention_bf16 || m.qtype == QType::BF16; }
        const MoeWeights& mw = lw.moe;
        const int e = int(config.num_experts), width = int(config.moe_intermediate_size);
        p.router      = fp32(model, mw.router, e * hidden);
        p.router_bias = fp32(model, mw.router_bias, e);
        p.moe_conv    = fp32(model, mw.output_conv, hidden * kTaps);
        if (mw.gate_up_scale) { p.gate_up_scale = fp32(model, *mw.gate_up_scale, e); }
        if (mw.down_scale) { p.down_scale = fp32(model, *mw.down_scale, e); }
        if (model.expert_residency() == ExpertResidency::Device) {
            // The rank's experts `held` (ascending ids), in that order in its banks.
            const auto bank_tables = [&](WeightId gate_up_id, WeightId down_id,
                                         std::span<const std::uint32_t> held) {
                const Weight gate_up = matrix(model, {gate_up_id});
                const Weight down    = matrix(model, {down_id});
                const bool bf16      = gate_up.qtype == QType::BF16 && down.qtype == QType::BF16;
                const bool mxfp8     = gate_up.qtype == QType::MXFP8 && down.qtype == QType::MXFP8;
                if (!bf16 && !mxfp8 && (!is_gguf(gate_up.qtype) || !is_gguf(down.qtype))) {
                    throw std::invalid_argument("Inkling 2 experts must be GGUF block matrices, "
                                                "MXFP8, or BF16 (both banks)");
                }
                const auto gate_up_type =
                    (bf16 || mxfp8) ? gguf::GgmlType{} : ops::detail::gguf_type(gate_up.qtype);
                const auto down_type =
                    (bf16 || mxfp8) ? gguf::GgmlType{} : ops::detail::gguf_type(down.qtype);
                if (p.gate_up_row_bytes == 0) {
                    p.bf16              = bf16;
                    p.mxfp8             = mxfp8;
                    p.gate_up_type      = gate_up_type;
                    p.down_type         = down_type;
                    p.gate_up_row_bytes = mxfp8 ? gate_up.padded_shape[1] : row_bytes(gate_up);
                    p.down_row_bytes    = mxfp8 ? down.padded_shape[1] : row_bytes(down);
                    // The MXFP8 products step through rows of K codes and K/32 scales.
                    if (mxfp8 && (p.gate_up_row_bytes != hidden || p.down_row_bytes != width)) {
                        throw std::invalid_argument("Inkling 2: MXFP8 experts need K a multiple "
                                                    "of 128");
                    }
                } else if (bf16 != p.bf16 || mxfp8 != p.mxfp8 || gate_up_type != p.gate_up_type ||
                           down_type != p.down_type) {
                    throw std::invalid_argument("Inkling 2: one layer's experts in different "
                                                "formats");
                }
                std::vector<const void*> table(4 * std::size_t(e), nullptr);
                if (mxfp8) {
                    const std::size_t gu_scale_row = static_cast<std::size_t>(gate_up.scale_nb[1]);
                    const std::size_t dn_scale_row = static_cast<std::size_t>(down.scale_nb[1]);
                    for (std::size_t local = 0; local < held.size(); ++local) {
                        const std::uint32_t x = held[local];
                        table[x] = static_cast<const std::byte*>(gate_up.scales) +
                                   local * 2 * width * gu_scale_row;
                        table[e + x] = static_cast<const std::byte*>(down.scales) +
                                       local * hidden * dn_scale_row;
                        table[2 * e + x] = static_cast<const std::byte*>(gate_up.qdata) +
                                           local * 2 * width * p.gate_up_row_bytes;
                        table[3 * e + x] = static_cast<const std::byte*>(down.qdata) +
                                           local * hidden * p.down_row_bytes;
                    }
                } else {
                    for (std::size_t local = 0; local < held.size(); ++local) {
                        const std::uint32_t x = held[local];
                        const auto* gu = static_cast<const std::byte*>(gate_up.qdata) +
                                         std::int64_t(local) * 2 * width * p.gate_up_row_bytes;
                        table[x]         = gu;
                        table[e + x]     = gu + std::int64_t(width) * p.gate_up_row_bytes;
                        table[2 * e + x] = gu;
                        table[3 * e + x] = static_cast<const std::byte*>(down.qdata) +
                                           std::int64_t(local) * hidden * p.down_row_bytes;
                    }
                }
                bool gate_up_aligned = true, down_aligned = true;
                for (std::size_t j = 0; j < table.size(); ++j) {
                    const auto address = reinterpret_cast<std::uintptr_t>(table[j]);
                    const bool aligned = table[j] == nullptr || address % 16 == 0;
                    (j < 3 * std::size_t(e) ? gate_up_aligned : down_aligned) &= aligned;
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
                    p.expert_held[r].copy_from_host(flags.data(), flags.size() * sizeof(std::int32_t));
                    p.expert_held_count[r] = int(held.size());
                }
            }
        } else {
            p.delivery_layer    = int(i);
            const auto& bank    = model.expert_banks()[i];
            p.bf16  = bank.gate_up_type == QType::BF16 && bank.down_type == QType::BF16;
            p.mxfp8 = bank.gate_up_type == QType::MXFP8 && bank.down_type == QType::MXFP8;
            if (!p.bf16 && !p.mxfp8) {
                p.gate_up_type = ops::detail::gguf_type(bank.gate_up_type);
                p.down_type    = ops::detail::gguf_type(bank.down_type);
            }
            p.gate_up_row_bytes = std::int64_t(bank.gate_up_row_bytes);
            p.down_row_bytes    = std::int64_t(bank.down_row_bytes);
        }
        bf16_rows = bf16_rows || p.bf16 || p.mxfp8;
        if (!p.bf16 && !p.mxfp8 &&
            (!gguf::moe_matrix_supported(p.gate_up_type, 2 * width, hidden, true,
                                         options.nvfp4_a4) ||
             !gguf::moe_matrix_supported(p.down_type, hidden, width, true, options.nvfp4_a4))) {
            throw std::invalid_argument("Inkling 2: no integer expert kernel for these expert "
                                        "formats");
        }
        if (lw.loop) {
            const int r     = int(config.gate_rank);
            p.loop_queries  = fp32(model, lw.loop->queries, 4 * hidden);
            for (std::size_t c = 0; c < 4; ++c) {
                const ControllerWeights& cw = lw.loop->controllers[c];
                p.control_down[c]   = fp32(model, cw.down, r * 2 * hidden);
                p.control_gain[c]   = fp32(model, cw.gain, hidden * r);
                p.control_forget[c] = fp32(model, cw.forget, hidden * r);
            }
        }
        return p;
    }

    // ---- Drafters --------------------------------------------------------------------------------

    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const std::uint32_t window =
            options.dflash2 ? model.dflash2_config()->sliding_window
                            : dspine::ring_capacity(model.dspine()->config(), options.max_context);
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        // A prompt chunk's last window of rows; with several sequences, every row of a shared
        // pass of their pieces.
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk : std::min(options.prefill_chunk, window),
            std::uint32_t(decode_rows()));
        const auto columns = static_cast<std::int32_t>(o.draft_tokens * o.draft_rows);
        if (head_tiles.qtype == QType::BF16) {
            o.head_bytes = round_up(std::size_t(columns) * head_tiles.n * 4, 256);
        } else {
            const ops::detail::GgufShape shape{head_tiles.qtype, head_tiles.n, head_tiles.k};
            o.head_bytes = ops::detail::gguf_project_workspace_bytes({&shape, 1}, 1, columns) +
                           round_up(std::size_t(columns) * head_tiles.n * 4, 256);
        }
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // The drafter reads the target's token rows (the normed embedding the first visit reads) and
    // its head as FP32 logits before the soft cap, as Gemma 4's does, on rank 0. Its vocabulary
    // is the head's stored rows (config.vocab_size): the scored rows come from the head, the
    // padding rows past them are zero. No token of a sequence reaches those, since the
    // tokenizer's domain lies within the scored rows. A DSpine drafter's target layer v is visit
    // v's output; DFlash2's (as the release captures them) is visit v's input, the output of the
    // visit before it, and the last one, visit_count(), the final norm's rows.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(config.vocab_size);
        target.layers = std::uint32_t(main_visits);
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            const int n  = ids.ne[0];
            auto scope   = workspace->scope();
            auto* scratch = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * hidden * 4).data);
            table_rows(embedding, static_cast<const std::int32_t*>(ids.data), n, scratch, hidden, on);
            kernels::rms_norm(scratch, embedding_norm, hidden, n, eps,
                              static_cast<__nv_bfloat16*>(rows.data), on);
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            // The vector kernel reads the scored rows, the matrix kernel whole 128-row tiles into
            // a plane whose scored rows are then copied out; the padding rows become zero.
            const int n             = x.ne[1];
            const std::int64_t rows = logits.ne[0];
            auto* out               = static_cast<float*>(logits.data);
            ops::detail::GgufProduct product;
            if (head.qtype == QType::BF16) {
                project_f32(x, head_tiles, out, int(rows), 0, work, on);
            } else if (n <= gguf::kMaxVectorColumns) {
                product.weight   = &head;
                product.f32      = out;
                product.f32_rows = std::int32_t(rows);
                ops::detail::gguf_project(x, {&product, 1}, work, on);
            } else {
                auto scope       = work.scope();
                auto* plane      = static_cast<float*>(
                    work.alloc_bytes(std::size_t(n) * head_tiles.n * 4).data);
                product.weight   = &head_tiles;
                product.f32      = plane;
                product.f32_rows = head_tiles.n;
                ops::detail::gguf_project(x, {&product, 1}, work, on);
                CUDA_CHECK(cudaMemcpy2DAsync(out, std::size_t(rows) * 4, plane,
                                             std::size_t(head_tiles.n) * 4,
                                             std::size_t(vocab) * 4, std::size_t(n),
                                             cudaMemcpyDeviceToDevice, on));
            }
            if (rows > vocab) {
                CUDA_CHECK(cudaMemset2DAsync(out + vocab, std::size_t(rows) * 4, 0,
                                             std::size_t(rows - vocab) * 4, std::size_t(n), on));
            }
        };
        spine_tap_after.assign(visits.size(), -1);
        if (options.dflash2) {
            spine = std::make_unique<dspine::Runtime>(*model.dflash2_config(), *model.dflash2(),
                                                      std::move(target), spine_options());
            for (std::size_t v = 1; v < main_visits; ++v) {
                const int tap = spine->tap_of(std::uint32_t(v));
                if (tap < 0) { continue; }
                // A visit's input is the state the visit before it leaves, unless the visit
                // restarts the core from the prelude's output.
                if (visits[v].restart) {
                    throw std::invalid_argument("inkling2 DFlash2: a tap outside the implemented "
                                                "visits");
                }
                spine_tap_after[v - 1] = tap;
            }
            spine_final_tap = spine->tap_of(std::uint32_t(main_visits));
            return;
        }
        spine = std::make_unique<dspine::Runtime>(*model.dspine(), std::move(target),
                                                  spine_options());
        for (std::size_t v = 0; v < main_visits; ++v) {
            spine_tap_after[v] = spine->tap_of(std::uint32_t(v));
        }
    }

    // The drafter's tap `tap` (none when negative): rows [first, first + n) of the state h [T][H]
    // into feature columns [0, n).
    void store_tap(int tap, const float* h, int first, int n) {
        if (!spine || n <= 0 || tap < 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(h) + std::int64_t(first) * hidden, DType::FP32,
                                {hidden, n}),
                         0, stream);
    }

    // ---- The DSpark drafter --------------------------------------------------------------------------

    // Rows [first, first + n) of a stored parent (or the part itself).
    static Weight rows_of(const Weight& w, int first, int n) {
        Weight out = w;
        out.qdata  = static_cast<const std::uint8_t*>(w.qdata) + std::int64_t(first) * row_bytes(w);
        out.n      = n;
        return out;
    }

    // The matrices of `ids` (rows `sizes` each), whether one stored parent holds them or each is its
    // own.
    std::vector<Weight> parts_of(std::initializer_list<WeightId> ids, std::initializer_list<int> sizes) {
        std::vector<Weight> parts = matrices(model, ids);
        std::vector<Weight> out;
        if (parts.size() == 1 && ids.size() > 1) {
            int first = 0;
            for (const int n : sizes) {
                out.push_back(rows_of(parts.front(), first, n));
                first += n;
            }
            if (first != parts.front().n) {
                throw std::invalid_argument("inkling2 DSpark: a stored parent's rows");
            }
        } else {
            out = std::move(parts);
        }
        auto id = ids.begin();
        for (const Weight& w : out) { require_gguf(model, *id++, w); }
        return out;
    }

    struct Call;

    // A drafter layer's caches: a sliding layer's ring (the window and kR slots past it, like the
    // target's) with its checkpoint, a full layer's every position.
    [[nodiscard]] std::size_t spark_planned_bytes() const {
        const DSparkConfig& dc = *model.dspark_config();
        const std::size_t kv = 2 * std::size_t(dc.num_key_value_heads) * dc.head_dim * sizeof(__half) *
                               options.sequences;
        std::size_t bytes = 0;
        for (const bool full : dc.full_attention) {
            bytes += full ? std::size_t(round_up(options.max_context + 1, 256)) * kv
                          : (options.checkpoints ? 2 : 1) * std::size_t(ring) * kv;
        }
        bytes += (options.checkpoints ? 2 : 1) * std::size_t(options.sequences) * kR *
                 config.hidden_size * 4;
        return bytes;
    }

    void plan_spark(int device_id, int sequences) {
        const DSparkConfig& dc = *model.dspark_config();
        const DSparkWeights& dw = *model.dspark();
        if (int(dc.num_key_value_heads) != kv_heads || int(dc.head_dim) != kD ||
            int(dc.num_attention_heads) != query_heads || int(dc.sliding_window) != window ||
            dc.target_visits.size() > std::size_t(kernels::kMaxSparkTaps) ||
            dc.num_hidden_layers + 1 > std::uint32_t(kernels::kMaxSparkMixes)) {
            throw std::invalid_argument("inkling2 DSpark: a drafter geometry outside the target's "
                                        "caches and attention");
        }
        auto d    = std::make_unique<Spark>();
        d->config = &dc;
        d->block  = int(dc.block_size);
        d->window = int(dc.sliding_window);
        d->taps   = int(dc.target_visits.size());
        d->tap_after.assign(visits.size(), -1);
        for (int j = 0; j + 1 < d->taps; ++j) {
            const std::uint32_t v = dc.target_visits[std::size_t(j)];
            // A visit's input is the state the visit before it leaves, unless the visit restarts the
            // core from the prelude's output.
            if (v == 0 || v >= main_visits || visits[v].restart) {
                throw std::invalid_argument("inkling2 DSpark: a tap outside the implemented visits");
            }
            d->tap_after[v - 1] = j;
        }
        d->mix             = fp32(model, dw.mix, int(dc.num_hidden_layers + 1) * d->taps);
        d->context_norm    = fp32(model, dw.context_norm, hidden);
        d->final_norm      = fp32(model, dw.final_norm, hidden);
        d->mask_embedding  = fp32(model, dw.mask_embedding, hidden);
        const int rank     = int(dc.markov_rank);
        d->joint           = fp32(model, dw.joint, 3 * rank * (2 * rank + 2 * hidden));
        d->joint_bias      = fp32(model, dw.joint_bias, 3 * rank);
        d->markov_out_bias = fp32(model, dw.markov_out_bias, vocab);
        const auto bf16_rows = [&](WeightId id, const char* what) {
            const Tensor t = weight_tensor(model.weight(id).view,
                                           {std::int32_t(rank), std::int32_t(vocab)});
            if (t.dtype != DType::BF16) {
                throw std::invalid_argument(std::string("inkling2 DSpark: the Markov ") + what +
                                            " must be BF16");
            }
            return static_cast<const __nv_bfloat16*>(t.data);
        };
        d->markov_embed = bf16_rows(dw.markov_embed, "embedding");
        d->markov_out   = bf16_rows(dw.markov_out, "output");
        const int q = query_heads * kD, w = int(dc.intermediate_size);
        const std::size_t row_f16 = std::size_t(kD) * sizeof(__half);
        for (std::uint32_t i = 0; i < dc.num_hidden_layers; ++i) {
            const DSparkLayerWeights& lw = dw.layers[i];
            SparkLayer l;
            auto qkv = parts_of({lw.query, lw.key, lw.value}, {q, kvd, kvd});
            l.query = qkv[0];
            l.key   = qkv[1];
            l.value = qkv[2];
            l.output = parts_of({lw.output}, {hidden}).front();
            auto context = parts_of({lw.context_key, lw.context_value}, {kvd, kvd});
            l.context_key   = context[0];
            l.context_value = context[1];
            auto mlp = parts_of({lw.gate, lw.up}, {w, w});
            l.gate = mlp[0];
            l.up   = mlp[1];
            l.down = parts_of({lw.down}, {hidden}).front();
            for (const Weight* m : {&l.query, &l.key, &l.value, &l.output, &l.context_key,
                                    &l.context_value, &l.gate, &l.up, &l.down}) {
                d->bf16 = d->bf16 || m->qtype == QType::BF16;
            }
            l.context_norm     = fp32(model, lw.context_norm, hidden);
            l.attention_norm   = fp32(model, lw.attention_norm, hidden);
            l.ffn_norm         = fp32(model, lw.ffn_norm, hidden);
            l.query_norm       = fp32(model, lw.query_norm, kD);
            l.key_norm         = fp32(model, lw.key_norm, kD);
            l.context_key_norm = fp32(model, lw.context_key_norm, kD);
            VisitPlan& c   = l.cache;
            c.full         = dc.full_attention[i];
            c.slots        = c.full ? global_slots : ring;
            c.ring         = c.full ? 0 : ring;
            c.head_stride  = std::int64_t(c.slots) * kD;
            c.seq_stride   = c.head_stride * kv_heads;
            for (KvArea* area : {&c.k, &c.v}) {
                *area = KvArea(std::size_t(sequences), kv_heads,
                               std::size_t(c.head_stride) * sizeof(__half), row_f16,
                               growing && c.full, device_id);
                kv_bytes += area->bytes;
            }
            if (!c.full && options.checkpoints) {
                for (int k = 0; k < 2; ++k) {
                    c.checkpoint.emplace_back(std::size_t(c.seq_stride) * sizeof(__half) * sequences);
                    kv_bytes += c.checkpoint.back().bytes;
                }
            }
            d->layers.push_back(std::move(l));
        }
        const std::size_t contexts = std::size_t(sequences) * kR * hidden * 4;
        d->contexts = DeviceBuffer(contexts);
        d->contexts.fill(0);
        d->bytes += contexts;
        if (options.checkpoints) {
            d->contexts_kept = DeviceBuffer(contexts);
            d->bytes += contexts;
        }
        d->state   = DeviceBuffer(std::size_t(rank) * 4);
        d->prev    = DeviceBuffer(4);
        d->drafts  = DeviceBuffer(std::size_t(d->block) * 4);
        d->confidence = DeviceBuffer(std::size_t(d->block) * 4);
        d->host   = std::make_unique<PinnedHostBuffer>(std::size_t(d->block) * 8);
        d->copied = std::make_unique<CudaCompletionEvent>(device);
        if (options.sampled_drafts) {
            const std::size_t bytes = sizeof(ops::SamplingConfig) + std::size_t(d->block) * 4;
            d->sampling      = DeviceBuffer(bytes);
            d->host_sampling = std::make_unique<PinnedHostBuffer>(bytes);
        }
        spark = std::move(d);
    }

    // The drafter's caches of rows [0, c.spark_rows) of a call, from its taps: each layer's
    // context K and V at the rows' positions (a sliding layer's within its window of the last), and
    // the recurrent head's context of the last kR rows.
    void spark_inject(const Call& c) {
        Spark& d = *spark;
        const int n = c.spark_rows, t = c.t;
        if (n <= 0) { return; }
        const DSparkConfig& dc = *d.config;
        const int contexts     = int(d.layers.size());
        auto scope             = workspace->scope();
        kernels::SparkMixArgs ma;
        ma.rows = c.rows;
        for (int j = 0; j + 1 < d.taps; ++j) { ma.taps[j] = c.spark_taps + std::int64_t(j) * c.plane; }
        ma.taps[d.taps - 1] = c.ffn_f32;
        ma.tap_count        = d.taps;
        ma.mix              = d.mix;
        for (int l = 0; l < contexts; ++l) { ma.norm[l] = d.layers[l].context_norm; }
        ma.norm[contexts] = d.context_norm;
        ma.context_count  = contexts;
        ma.hidden         = hidden;
        ma.begin          = 0;
        ma.end            = n;
        ma.ring_begin     = std::max(0, n - kR);
        ma.eps            = dc.rms_norm_eps;
        ma.ring           = static_cast<float*>(d.contexts.p);
        ma.seq_stride     = std::int64_t(kR) * hidden;
        ma.slots          = kR;
        Q8Act xq;
        __nv_bfloat16* xb = nullptr;
        const bool q8     = c.q8 && !d.bf16;
        if (q8) {
            xq           = alloc_q8(hidden, t, contexts);
            ma.out_q     = xq.rows;
            ma.q8_stride = std::int64_t(q8_bytes(hidden, t));
        } else {
            xb = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(contexts) * t * hidden * 2).data);
            ma.out = xb;
        }
        kernels::spark_mix(ma, stream);
        auto* kv = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * 2 * kvd * 4).data);
        for (int l = 0; l < contexts; ++l) {
            const SparkLayer& layer = d.layers[l];
            if (q8) {
                const void* x = static_cast<const std::byte*>(xq.base) + std::size_t(l) * q8_bytes(hidden, t);
                vector_f32(x, layer.context_key, t, kv, 2 * kvd, 0);
                vector_f32(x, layer.context_value, t, kv, 2 * kvd, kvd);
            } else {
                const Tensor x(xb + std::int64_t(l) * t * hidden, DType::BF16, {hidden, n});
                project_f32(x, layer.context_key, kv, 2 * kvd, 0);
                project_f32(x, layer.context_value, kv, 2 * kvd, kvd);
            }
            kernels::SparkRotateArgs ra;
            ra.rows        = c.rows;
            ra.x           = kv;
            ra.stride      = 2 * kvd;
            ra.heads       = kv_heads;
            ra.begin       = layer.cache.full ? 0 : std::max(0, n - d.window);
            ra.end         = n;
            ra.norm        = layer.context_key_norm;
            ra.eps         = dc.rms_norm_eps;
            ra.theta       = dc.rope_theta;
            ra.k_cache     = static_cast<__half*>(layer.cache.k.p);
            ra.v_cache     = static_cast<__half*>(layer.cache.v.p);
            ra.seq_stride  = layer.cache.seq_stride;
            ra.head_stride = layer.cache.head_stride;
            ra.ring        = layer.cache.ring;
            kernels::spark_rotate(ra, stream);
        }
    }

    // The sampled vocabulary.
    [[nodiscard]] int sample_domain() const {
        return static_cast<int>(model.resources().public_token_count);
    }

    // The drafter's block over staged rows (the anchor, then masks, at the sequence's next
    // positions): its layers over the context and the block (every row seeing the anchor's window
    // and the whole block), the final norm, the head's products, then `k` steps of the recurrent
    // head (`sampled`: each draws its draft among the candidates with the staged config and keys),
    // their drafts and probabilities copied to the pinned buffer.
    void spark_pass(int k, bool sampled) {
        Spark& d = *spark;
        const DSparkConfig& dc = *d.config;
        const int b = d.block, q = query_heads * kD, w = int(dc.intermediate_size);
        const float deps = dc.rms_norm_eps;
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        table_rows(embedding, static_cast<const std::int32_t*>(d_tokens.p), 1, h, hidden, stream);
        kernels::rms_norm(h, embedding_norm, hidden, 1, eps, nullptr, stream, {}, h);
        for (int i = 1; i < b; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(h + std::int64_t(i) * hidden, d.mask_embedding,
                                       std::size_t(hidden) * 4, cudaMemcpyDeviceToDevice, stream));
        }
        kernels::Rows rows;
        rows.positions = static_cast<const std::int32_t*>(d_positions.p);
        rows.sequences = static_cast<const std::int32_t*>(d_sequences.p);
        rows.tokens    = b;
        // The block's rows: q8_1 for the GGUF products, BF16 for a drafter with BF16 matrices.
        const bool bf16 = d.bf16;
        const auto bf16_rows = [&](int width) {
            return static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(b) * width * 2).data);
        };
        Q8Act x        = bf16 ? Q8Act{} : alloc_q8(hidden, b);
        __nv_bfloat16* xb = bf16 ? bf16_rows(hidden) : nullptr;
        auto* qv       = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q * 4).data);
        auto* kv       = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * 2 * kvd * 4).data);
        Q8Act attn     = bf16 ? Q8Act{} : alloc_q8(q, b);
        __nv_bfloat16* attn_b = bf16 ? bf16_rows(q) : nullptr;
        auto* y        = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        auto* gu       = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * 2 * w * 4).data);
        auto* mid      = static_cast<__nv_bfloat16*>(workspace->alloc_bytes(std::size_t(b) * w * 2).data);
        void* act      = bf16 ? nullptr : workspace->alloc_bytes(gguf::vector_activation_bytes(w, b)).data;
        // W x for the block's rows, in the form the drafter runs on.
        const auto mul = [&](const Weight& m, const void* xq, __nv_bfloat16* xr, float* out,
                             int column_stride, int row = 0) {
            if (bf16) {
                project_f32(Tensor(xr, DType::BF16, {m.k, b}), m, out, column_stride, row);
            } else {
                vector_f32(xq, m, b, out, column_stride, row);
            }
        };
        const int splits_sliding = 4;
        auto* partial = static_cast<float*>(workspace->alloc_bytes(
            kernels::attention_workspace_floats(b, query_heads,
                                                std::max(decode_splits_full, splits_sliding)) * 4).data);
        for (const SparkLayer& l : d.layers) {
            kernels::rms_norm(h, l.attention_norm, hidden, b, deps, xb, stream, x.rows);
            mul(l.query, x.base, xb, qv, q);
            mul(l.key, x.base, xb, kv, 2 * kvd, 0);
            mul(l.value, x.base, xb, kv, 2 * kvd, kvd);
            kernels::SparkRotateArgs ra;
            ra.rows   = rows;
            ra.x      = qv;
            ra.stride = q;
            ra.heads  = query_heads;
            ra.end    = b;
            ra.norm   = l.query_norm;
            ra.eps    = deps;
            ra.theta  = dc.rope_theta;
            kernels::spark_rotate(ra, stream);
            ra.x           = kv;
            ra.stride      = 2 * kvd;
            ra.heads       = kv_heads;
            ra.norm        = l.key_norm;
            ra.k_cache     = static_cast<__half*>(l.cache.k.p);
            ra.v_cache     = static_cast<__half*>(l.cache.v.p);
            ra.seq_stride  = l.cache.seq_stride;
            ra.head_stride = l.cache.head_stride;
            ra.ring        = l.cache.ring;
            kernels::spark_rotate(ra, stream);
            kernels::AttentionArgs aa;
            aa.rows        = rows;
            aa.q           = qv;
            aa.k_cache     = static_cast<const __half*>(l.cache.k.p);
            aa.v_cache     = static_cast<const __half*>(l.cache.v.p);
            aa.seq_stride  = l.cache.seq_stride;
            aa.head_stride = l.cache.head_stride;
            aa.ring        = l.cache.ring;
            aa.window      = l.cache.full ? 0 : d.window + b;
            aa.query_heads = query_heads;
            aa.kv_heads    = kv_heads;
            aa.scale       = 1.0f / std::sqrt(float(kD));
            aa.splits      = l.cache.full ? decode_splits_full : splits_sliding;
            aa.uniform     = true;
            aa.partial     = partial;
            aa.out         = attn_b;
            aa.out_q       = attn.rows;
            kernels::attention(aa, stream);
            mul(l.output, attn.base, attn_b, y, hidden);
            kernels::add_rows(h, y, hidden, hidden, b, stream);
            kernels::rms_norm(h, l.ffn_norm, hidden, b, deps, xb, stream, x.rows);
            mul(l.gate, x.base, xb, gu, 2 * w, 0);
            mul(l.up, x.base, xb, gu, 2 * w, w);
            kernels::silu_mul(gu, w, b, mid, stream);
            if (!bf16) { gguf::quantize_vector_activation(mid, w, b, nullptr, act, stream); }
            mul(l.down, act, mid, y, hidden);
            kernels::add_rows(h, y, hidden, hidden, b, stream);
        }
        auto* final_rows = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        kernels::rms_norm(h, d.final_norm, hidden, b, deps, nullptr, stream, {}, final_rows);
        // The head's products of the rows the k steps read (1..k), in their rows of `base`.
        auto* base = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * vocab * 4).data);
        if (head.qtype == QType::BF16) {
            auto* head_in = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(k) * hidden * 2).data);
            kernels::rms_norm(h + hidden, d.final_norm, hidden, k, deps, head_in, stream);
            project_f32(Tensor(head_in, DType::BF16, {hidden, k}), head_tiles, base + vocab, vocab);
        } else {
            const Q8Act head_in = alloc_q8(hidden, k);
            kernels::rms_norm(h + hidden, d.final_norm, hidden, k, deps, nullptr, stream,
                              head_in.rows);
            vector_f32(head_in.base, head, k, base + vocab, vocab);
        }
        // Each step's candidates: the kSparkCandidates largest head products of its row.
        constexpr int count = kernels::kSparkCandidates;
        auto* candidate_ids = static_cast<std::int32_t*>(
            workspace->alloc_bytes(std::size_t(k) * count * 4).data);
        auto* candidate_values = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(k) * count * 4).data);
        kernels::spark_candidates(base + vocab, vocab, vocab, k, candidate_ids, candidate_values,
                                  workspace->alloc_bytes(kernels::spark_candidates_bytes(k)).data,
                                  stream);
        auto* scratch = static_cast<float*>(
            workspace->alloc_bytes(kernels::spark_step_floats() * 4).data);
        CUDA_CHECK(cudaMemsetAsync(d.state.p, 0, d.state.bytes, stream));
        CUDA_CHECK(cudaMemcpyAsync(d.prev.p, d_tokens.p, 4, cudaMemcpyDeviceToDevice, stream));
        kernels::SparkStepArgs sa;
        sa.weight       = d.joint;
        sa.bias         = d.joint_bias;
        sa.embed        = d.markov_embed;
        sa.hidden       = final_rows;
        sa.ring         = static_cast<const float*>(d.contexts.p);
        sa.seq_stride   = std::int64_t(kR) * hidden;
        sa.slots        = kR;
        sa.positions    = rows.positions;
        sa.sequences    = rows.sequences;
        sa.candidate_ids    = candidate_ids;
        sa.candidate_values = candidate_values;
        sa.m            = d.markov_out;
        sa.c            = d.markov_out_bias;
        sa.hidden_size  = hidden;
        sa.cap          = config.logit_softcap;
        sa.state        = static_cast<float*>(d.state.p);
        sa.prev         = static_cast<std::int32_t*>(d.prev.p);
        sa.drafts       = static_cast<std::int32_t*>(d.drafts.p);
        sa.confidence   = static_cast<float*>(d.confidence.p);
        sa.joint        = scratch;
        sa.logits       = scratch + 3 * dc.markov_rank;
        if (!sampled) {
            for (int i = 1; i <= k; ++i) {
                sa.row = i;
                kernels::spark_step(sa, stream);
            }
        } else {
            sa.scores = static_cast<float*>(workspace->alloc_bytes(std::size_t(vocab) * 4).data);
            sa.vocab  = vocab;
            const auto* configs = static_cast<const ops::SamplingConfig*>(d.sampling.p);
            auto* keys          = reinterpret_cast<std::int32_t*>(
                static_cast<std::byte*>(d.sampling.p) + sizeof(ops::SamplingConfig));
            const Tensor scores(sa.scores, DType::FP32, {vocab, 1});
            for (int i = 1; i <= k; ++i) {
                sa.row = i;
                kernels::spark_score(sa, stream);
                Tensor drawn(sa.drafts + i - 1, DType::I32, {1});
                ops::sample(scores, drawn, std::min(vocab, sample_domain()), configs,
                            Tensor(keys + i - 1, DType::I32, {1}), ops::kSamplePurposeDecode,
                            *workspace, stream);
                sa.sampled = sa.drafts + i - 1;
                kernels::spark_take(sa, stream);
            }
        }
        auto* host = static_cast<std::uint8_t*>(d.host->data());
        CUDA_CHECK(cudaMemcpyAsync(host, d.drafts.p, std::size_t(k) * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host + std::size_t(d.block) * 4, d.confidence.p, std::size_t(k) * 4,
                                   cudaMemcpyDeviceToHost, stream));
    }

    // `config` and `length`: a row's sampler and committed length (draft()), or null.
    void spark_draft(std::uint32_t sequence, std::int32_t anchor, std::span<std::int32_t> drafts,
                     std::span<float> confidence, const ops::SamplingConfig* config = nullptr,
                     std::int32_t length = 0) {
        if (!spark) { throw std::logic_error("inkling2: an executor without the DSpark drafter"); }
        Spark& d    = *spark;
        const int b = d.block;
        const int k = int(drafts.size());
        if (sequence >= options.sequences || k < 1 || k > b - 1 ||
            confidence.size() != drafts.size() || anchor < 0 || anchor >= vocab) {
            throw std::invalid_argument("inkling2 draft: invalid call");
        }
        const std::uint32_t first = positions[sequence];
        if (first == 0 || first + std::uint32_t(b) > options.max_context) {
            throw std::invalid_argument("inkling2 draft: a block needs a committed token before it "
                                        "and room in the context");
        }
        back(sequence, first + std::uint32_t(b));
        std::vector<std::int32_t> tokens(b, 0), pos(b), seq(b, std::int32_t(sequence));
        tokens[0] = anchor;
        for (int i = 0; i < b; ++i) { pos[i] = std::int32_t(first) + i; }
        stage(tokens, pos, seq);
        const bool sampled = options.sampled_drafts && config != nullptr && config->temperature > 0.0F;
        if (sampled) {
            // The target's own draw of draft i's position is keyed (seed, length + i + 1).
            auto* host = static_cast<std::byte*>(d.host_sampling->data());
            ops::SamplingConfig c = *config;
            c.presence_penalty    = 0.0F;
            c.frequency_penalty   = 0.0F;
            c.token_counts        = nullptr;
            c.token_mask          = nullptr;
            c.token_mask_stride   = 0;
            c.non_finite_token    = 0;
            std::memcpy(host, &c, sizeof(c));
            auto* keys = reinterpret_cast<std::int32_t*>(host + sizeof(c));
            for (int i = 0; i < k; ++i) { keys[i] = length + i + 1; }
            CUDA_CHECK(cudaMemcpyAsync(d.sampling.p, host, sizeof(c) + std::size_t(k) * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        run_graph((sampled ? 0x10000U : 0U) | (48 + std::uint32_t(k)),
                  [&] { spark_pass(k, sampled); });
        d.copied->record(stream);
        d.copied->synchronize();
        const auto* host = static_cast<const std::uint8_t*>(d.host->data());
        std::memcpy(drafts.data(), host, std::size_t(k) * 4);
        std::memcpy(confidence.data(), host + std::size_t(b) * 4, std::size_t(k) * 4);
    }

    // ---- Expert delivery -------------------------------------------------------------------------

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

    // The bytes of the buffers a call of `t` rows keeps across its visits (place_call).
    [[nodiscard]] std::size_t call_bytes(int t) const {
        Call c;
        c.t     = t;
        c.q8    = t <= gguf::kMaxVectorColumns && !bf16_rows;
        c.plane = std::int64_t(t) * hidden;
        std::size_t bytes = 0;
        // Only sizes: the addresses handed out are never written.
        place_call(c, [&](std::size_t n) -> void* {
            bytes += round_up(n, kAlign);
            return reinterpret_cast<void*>(kAlign);
        });
        return bytes;
    }

    // A span of `n` tokens' calls (prefill_chunk rows each, the last one the rest), as forward_span
    // places them.
    [[nodiscard]] std::size_t span_buffers(std::size_t n) const {
        const std::size_t c = options.prefill_chunk;
        return (n - 1) / c * call_bytes(int(c)) + call_bytes(int(n - (n - 1) / c * c));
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
    // (kSpanChunks, 4 or 2, within max_context) whose calls fit the device: beside an automatic
    // cache, which lends them, at most an eighth of the memory the cache would get and the two
    // whole-layer banks together, so the cache keeps most of its slots while a span runs; beside
    // a fixed cache, half the memory left. None when the cache would hold every expert, or when
    // the span's other chunks would copy no more than its calls displace from an automatic cache.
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

    // After the span: its calls' buffers back to the expert cache, once the span's work is done.
    void give_back(DeviceBuffer& borrowed) {
        if (!borrowed.p) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        borrowed = DeviceBuffer();
        delivery->grow_cache();
    }

    void plan_delivery() {
        std::vector<ExpertDeliveryLayer> sources;
        for (const auto& bank : model.expert_banks()) { sources.push_back(bank.delivery); }
        const auto bank     = expert_bank_bytes();
        const auto metadata = delivery_metadata();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const auto cache = options.expert_cache_bytes.value_or(0);
        // Where the sequences' full visits' caches cannot all reach max_context, they share the
        // room there is beside the headroom and a span's borrowed buffers, when it holds one
        // sequence's whole context: the Engine core admits a request when the rows of its prompt
        // and output fit beside the running requests' (runtime/engine/shared_context.h).
        if (bank + metadata + cache + unbacked() + launch_reserve() > free) {
            const std::uint64_t kept = bank + metadata + cache + launch_reserve() + kKvHeadroom +
                                       (span_borrow ? span_buffers(span_tokens) : 0);
            if (sharing() && free > kept &&
                context_bytes(std::uint32_t(global_slots)) <= free - kept) {
                shared   = free - kept;
                kv_bytes = kv_fixed + shared;
            } else {
                throw InsufficientMemory("Inkling 2: expert delivery needs " +
                    std::to_string((bank + metadata + cache) >> 20) + " MiB beside " +
                    std::to_string(growable() >> 20) + " MiB for the growing caches and " +
                    std::to_string(launch_reserve() >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading after workspace allocation; "
                    "lower --max-concurrency or --max-context");
            }
        }
        ExpertDeliveryOptions transport;
        transport.pair_capacity   = options.prefill_chunk * config.top_k_experts;
        transport.top_k           = config.top_k_experts;
        transport.cache_bytes     = options.expert_cache_bytes;
        transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
        transport.elastic         = growing;
        transport.disk            = options.expert_disk;
        transport.device_waits    = options.cuda_graphs;
        const float dma_share     = options.expert_dma_share.value_or(0.0F);
        if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
            throw std::invalid_argument("Inkling 2: the DMA share must be 0..1 and CPU threads "
                                        "0..256");
        }
        std::vector<CpuExpertLayer> cpu_layers;
        std::vector<std::vector<float>> scales;
        bool computes = false;
        for (std::size_t l = 0; l < model.expert_banks().size(); ++l) {
            const auto& bank = model.expert_banks()[l];
            cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                  std::int64_t(bank.gate_up_row_bytes),
                                  std::int64_t(bank.down_row_bytes)});
            computes = computes || CpuExperts::computes(cpu_layers.back(), hidden,
                                                        int(config.moe_intermediate_size));
            std::vector<float> s;
            if (layers[l].gate_up_scale != nullptr) {
                s.resize(config.num_experts);
                CUDA_CHECK(cudaMemcpy(s.data(), layers[l].gate_up_scale, s.size() * 4,
                                      cudaMemcpyDeviceToHost));
            }
            scales.push_back(std::move(s));
        }
        // A model with BF16 matrices has no q8_1 decode calls for the CPU to read.
        if (computes && dma_share < 1 && !bf16_rows) {
            cpu_experts = std::make_unique<CpuExperts>(
                std::move(cpu_layers), std::move(scales), hidden, int(config.moe_intermediate_size),
                int(config.top_k_experts), config.gate_cap, config.up_cap);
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

    // ---- Growing caches --------------------------------------------------------------------------

    [[nodiscard]] std::size_t unbacked() const {
        if (paged) { return 0; } // the pool's pages are committed, not reserved
        std::size_t bytes = 0;
        for (const KvArea* area : sequence_areas) {
            if (area->region) { bytes += area->region.bytes() - area->region.mapped_bytes(); }
        }
        return bytes;
    }

    // Beside an elastic expert cache, whether the sequences may share their full visits' room
    // (ExecutorOptions::share_context).
    [[nodiscard]] bool sharing() const {
        return growing && options.share_context && options.sequences > 1;
    }

    // Device bytes the growing caches may still take beside the expert cache: all of them, or where
    // the sequences share their room, one sequence's whole context.
    [[nodiscard]] std::size_t growable() const {
        if (!sharing()) { return unbacked(); }
        return std::min<std::size_t>(unbacked(), context_bytes(std::uint32_t(global_slots)));
    }

    // The device bytes a sequence's full visits' caches take backed to `positions`, to the
    // 256-slot tile that holds them as back() maps them (all global_slots at most): the granules
    // its rows reach, each once, for the sequence whose rows reach the most.
    [[nodiscard]] std::uint64_t context_bytes(std::uint32_t positions) const {
        if (!growing || positions == 0) { return 0; }
        const auto tile = std::min<std::uint32_t>(std::uint32_t(global_slots),
                                                  std::uint32_t(round_up(positions, 256)));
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

    // One position of one sequence in every full visit's caches.
    [[nodiscard]] std::uint64_t context_position_bytes() const {
        std::uint64_t bytes = 0;
        for (const KvArea* area : sequence_areas) {
            bytes += std::uint64_t(area->rows) * area->position_bytes;
        }
        return bytes;
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        if (paged) {
            const std::uint32_t groups = pool != nullptr ? pool->allocated_pages() : 0;
            bytes += std::uint64_t(groups) * page_group_bytes;
            // Only the engine thread changes leases. Observers read the high-water mark.
            if (bytes > kv_peak.load(std::memory_order_relaxed)) {
                kv_peak.store(bytes, std::memory_order_relaxed);
            }
        } else {
            for (const KvArea* area : sequence_areas) { bytes += area->region.mapped_bytes(); }
        }
        kv_backed.store(bytes, std::memory_order_relaxed);
    }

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
    // rows are backed up to the 256-slot tile that holds `end` (dense, elastic), or the lane's
    // page groups through `end` are leased and its table row published. Outside capture.
    void back(std::uint32_t sequence, std::uint32_t end) {
        if (paged) {
            if (!reserve_pages_impl(sequence, end)) {
                throw InsufficientMemory(
                    "Inkling 2: the KV pool cannot hold the requested positions");
            }
            return;
        }
        if (!growing) { return; }
        const auto slots = std::uint32_t(round_up(end, 256));
        std::size_t need = 0;
        for (const KvArea* area : sequence_areas) { need += missing(*area, sequence, slots); }
        const auto apply = [&] {
            bool ok = true;
            for (KvArea* area : sequence_areas) { ok = ok && extend(*area, sequence, slots); }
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
                throw InsufficientMemory("Inkling 2: no device memory left to grow the KV cache "
                                         "to " + std::to_string(slots) + " positions");
            }
        }
        count_backed();
    }

    void release(std::uint32_t sequence) {
        if (paged) {
            auto& pages = owned_leases[sequence];
            if (pages.empty()) { return; }
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            pages.clear();
            count_backed();
            return;
        }
        if (!growing || sequence_areas.empty() || sequence_areas.front()->backed[sequence] == 0) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (KvArea* area : sequence_areas) { trim(*area, sequence, 0); }
        count_backed();
        delivery->grow_cache();
    }

    // Append only the new suffix. Existing pages stay mapped while a cached sequence grows.
    [[nodiscard]] bool reserve_pages_impl(std::uint32_t sequence, std::uint32_t tokens) {
        if (!paged) { return true; }
        const auto count = std::uint32_t((std::uint64_t(tokens) + page_tokens - 1) / page_tokens);
        auto& pages      = owned_leases.at(sequence);
        if (count <= pages.size()) { return true; }
        const auto first = std::uint32_t(pages.size());
        auto& grant      = page_reservations[sequence];
        if (count > lane_pages || !pool->can_resize_reservation(grant, count - first)) {
            return false;
        }
        pool->resize_reservation(grant, count - first);
        pool->materialize(grant, count, pages);
        tables->publish(execution_rows[sequence].handle(), first,
                        std::span<const DeviceKVPageLease>(pages).subspan(first),
                        RankStreams(stream));
        // A replay on a different stream must see the row before it can address the new pages.
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        count_backed();
        return true;
    }

    void build_pool() {
        const auto plane = [&](DType dtype, std::int32_t leading) {
            return KVPlaneGeometry{dtype, leading, kv_heads, 256, 1, 0};
        };
        const std::int32_t key_code   = kv_code_bytes(kvfmt.key.coding);
        const std::int32_t value_code = kv_code_bytes(kvfmt.value.coding);
        KVPageGeometry geometry;
        geometry.page_tokens        = page_tokens;
        geometry.device_plane_order = PagedKVPlaneOrder::PageMajor;
        for (const VisitPlan& p : visits) {
            if (!p.full || p.store >= 0) { continue; }
            if (kvfmt.sealed()) {
                for (const bool values : {false, true}) {
                    geometry.planes.push_back(
                        plane(DType::U8, std::int32_t(models::SealedSequences::position_bytes(
                                                          kvfmt.storage, this->geometry(), values) /
                                                      std::size_t(kv_heads))));
                }
                continue;
            }
            geometry.planes.push_back(
                plane(kvfmt.key.coding == KvCoding::Int8G64 ? DType::I8 : DType::U8, key_code));
            geometry.planes.push_back(plane(DType::U8, kv_scale_bytes(kvfmt.key.coding)));
            geometry.planes.push_back(
                plane(kvfmt.value.coding == KvCoding::Int8G64 ? DType::I8 : DType::U8, value_code));
            geometry.planes.push_back(plane(DType::U8, kv_scale_bytes(kvfmt.value.coding)));
        }
        LayoutBuilder builder;
        const auto pool_layout = plan_device_kv_page_pool(
            builder, {.page_group_count = pool_pages, .geometry = std::move(geometry)});
        const auto tables_layout =
            plan_kv_execution_tables(builder, {.logical_page_capacity = lane_pages,
                                               .table_rows = std::int32_t(options.sequences)});
        const std::size_t bytes = builder.finish(256);
        pool_buffer             = std::make_unique<DeviceBuffer>(bytes);
        pool_buffer->fill(0); // every table entry and page byte is defined from startup
        pool   = std::make_unique<DeviceKVPagePool>(DeviceSpan{pool_buffer->p, bytes}, pool_layout);
        tables = std::make_unique<KVExecutionTablePool>(DeviceSpan{pool_buffer->p, bytes},
                                                        tables_layout, *pool);
        execution_rows.resize(options.sequences);
        owned_leases.resize(options.sequences);
        page_reservations.clear();
        for (std::uint32_t s = 0; s < options.sequences; ++s) {
            execution_rows[s] = tables->acquire(int(s));
            owned_leases[s].reserve(lane_pages);
            page_reservations.push_back(pool->make_empty_reservation());
        }
        if (kvfmt.sealed()) {
            models::SealedPagePool pages{
                .table = static_cast<const std::int32_t*>(tables->matrix().data),
                .pages = std::int32_t(pool_pages),
                .find  = [this](std::uint32_t sequence, std::uint32_t page) {
                    const KVPlaneByteRange held =
                        pool->plane_page_range(0, owned_leases[sequence].at(page).handle());
                    const auto at = static_cast<const std::uint8_t*>(held.base) -
                                    static_cast<const std::uint8_t*>(pool->plane(0).data);
                    return std::uint32_t(std::size_t(at) / held.bytes);
                }};
            sealed = models::SealedSequences(kvfmt.storage, this->geometry(),
                                             std::int32_t(options.sequences), global_slots, true,
                                             std::move(pages));
        }
        kv_bytes += bytes;
        kv_fixed += bytes - page_group_bytes * pool_pages;
        count_backed();
    }

    // ---- Full-attention visits' rows
    // -------------------------------------------------------------

    [[nodiscard]] ops::AttentionHeadGeometry geometry() const {
        return {.head_dim = kD, .query_heads = query_heads, .kv_heads = kv_heads};
    }

    // Bytes of one position of a sequence in a full visit, K and V of every head: F16 halves, a
    // quantized row's codes and scales, or a share of the sealed pages.
    [[nodiscard]] std::size_t full_position_bytes() const {
        if (kvfmt.sealed()) {
            return models::SealedSequences::position_bytes(kvfmt.storage, geometry(), false) +
                   models::SealedSequences::position_bytes(kvfmt.storage, geometry(), true);
        }
        const std::size_t heads = std::size_t(kv_heads);
        if (!kvfmt.quantized()) { return 2 * heads * kD * sizeof(__half); }
        return heads *
               std::size_t(kv_code_bytes(kvfmt.key.coding) + kv_scale_bytes(kvfmt.key.coding) +
                           kv_code_bytes(kvfmt.value.coding) + kv_scale_bytes(kvfmt.value.coding));
    }

    // A full cache's areas, by position: the F16 caches (always those of a drafter's layer), the
    // quantized planes or the sealed pages.
    template <class Plan>
    [[nodiscard]] static auto full_areas(Plan& p) -> std::vector<decltype(&p.k)> {
        if (p.k_codes.p == nullptr) { return {&p.k, &p.v}; }
        if (p.k_scales.p == nullptr) { return {&p.k_codes, &p.v_codes}; }
        return {&p.k_codes, &p.k_scales, &p.v_codes, &p.v_scales};
    }

    [[nodiscard]] models::SealedSequences::Layer sealed_layer(const VisitPlan& p) const {
        const auto pages = [&](const KvArea& area, int plane) {
            return static_cast<std::uint8_t*>(
                paged ? pool->plane(std::size_t(p.pool_plane + plane)).data : area.p);
        };
        return {.keys   = pages(p.k_codes, 0),
                .values = pages(p.v_codes, 1),
                .edges  = static_cast<std::uint8_t*>(p.edges.p)};
    }

    // Seals the pages that `sequence`'s rows [first, end) completed, once a decode step or a
    // verification's kept rows are the sequence's.
    void seal_rows(std::uint32_t sequence, std::uint32_t first, std::uint32_t end) {
        if (!kvfmt.sealed() || first / page_tokens == end / page_tokens) { return; }
        std::vector<models::SealedSequences::Layer> full;
        for (const VisitPlan& p : visits) {
            if (p.full && p.store < 0) { full.push_back(sealed_layer(p)); }
        }
        sealed.seal(full, sequence, first, end, stream);
    }

    std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

    // The visit whose caches each visit of `schedule` uses (VisitPlan::store): -1, its own, or
    // with --loop-kv the core layer's last pass for an earlier pass of a full-attention core layer
    // (LastFull) or of any core layer (LastAll).
    [[nodiscard]] std::vector<int>
    loop_stores(const std::vector<std::pair<std::uint32_t, std::uint32_t>>& schedule) const {
        std::vector<int> out(schedule.size(), -1);
        if (options.loop_kv == LoopKvCache::PerPass) { return out; }
        if (config.num_passes < 2) {
            throw std::invalid_argument("Inkling 2: --loop-kv needs a looped core; this model runs "
                                        "its layers once");
        }
        std::map<std::uint32_t, int> last; // a core layer's last-pass visit
        for (std::size_t v = 0; v < schedule.size(); ++v) {
            const auto [layer, pass] = schedule[v];
            if (config.core(layer) && pass + 1 == config.num_passes) { last[layer] = int(v); }
        }
        for (std::size_t v = 0; v < schedule.size(); ++v) {
            const auto [layer, pass] = schedule[v];
            const bool shared =
                config.full_attention[layer] || options.loop_kv == LoopKvCache::LastAll;
            if (config.core(layer) && pass + 1 < config.num_passes && shared) {
                out[v] = last.at(layer);
            }
        }
        return out;
    }

    ~Impl() {
        if (delivery || growing) { ninfer::wait_for_stream(stream); }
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
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- Workspace -------------------------------------------------------------------------------

    static constexpr int kHeadRows = 64; // LM-head columns per FP32 plane pass

    // Rows of a decode or verification call: a decode step of every sequence (up to
    // ops::kMaximumDecodeRows), a verification of up to kMaxVectorColumns.
    [[nodiscard]] int decode_rows() const {
        return std::max<int>(std::min<int>(int(options.sequences), ops::kMaximumDecodeRows),
                             std::min<int>(gguf::kMaxVectorColumns, int(verify_drafts) + 1));
    }

    // Proposals of a block drafter for up to eight sequences at once; a decode step of more rows
    // commits its rows to their lanes eight at a time.
    static constexpr std::uint32_t kSpineRows = 8;

    // Bytes of one q8_1 vector activation of rows of width k, 256-aligned.
    static std::size_t q8_bytes(int k, int t) {
        return round_up(gguf::vector_activation_bytes(k, t), kAlign);
    }

    // The k-slice sums of a visit's largest FP32 product call past kernels::kGemvRows rows: the
    // controllers' down (three inputs over [x; m]) and up products (six over the rank), the two
    // taps, the sinks and the router.
    [[nodiscard]] std::size_t product_split_floats() const {
        const int rank = int(config.gate_rank);
        return std::max({kernels::gemm_split_floats(3, 2 * hidden),
                         kernels::gemm_split_floats(6, rank), kernels::gemm_split_floats(2, hidden),
                         kernels::gemm_split_floats(1, hidden)});
    }

    std::size_t plan_workspace() const {
        const std::size_t t = max_moe_tokens();
        const std::size_t h = hidden;
        const std::size_t q_floats = std::size_t(query_heads) * kD;
        const std::size_t width    = config.moe_intermediate_size;
        const std::size_t rank     = config.gate_rank;
        std::size_t query_rows = 0, gguf_scratch = 0, bf16_plane = 0;
        for (const LayerPlan& p : layers) {
            query_rows = std::max<std::size_t>(query_rows, p.query_rows);
            // A BF16 query part writes a plane of its own rows: the relative feature's (visit) or
            // project_f32's scratch for another part.
            for (const Weight& part : p.query) {
                if (part.qtype == QType::BF16 && part.n != p.query_rows) {
                    bf16_plane = std::max<std::size_t>(bf16_plane, part.n);
                }
            }
            for (const Weight* m : {&p.key, &p.value}) {
                if (m->qtype == QType::BF16) { bf16_plane = std::max<std::size_t>(bf16_plane, m->n); }
            }
            std::vector<const Weight*> products{&p.key, &p.value, &p.output};
            for (const Weight& part : p.query) { products.push_back(&part); }
            for (const Weight* m : products) {
                if (!is_gguf(m->qtype)) { continue; }
                const ops::detail::GgufShape shape{m->qtype, m->n, m->k};
                gguf_scratch = std::max(gguf_scratch, ops::detail::gguf_project_workspace_bytes(
                                                          {&shape, 1}, 1, int(t)));
            }
        }
        if (is_gguf(head_tiles.qtype)) {
            const ops::detail::GgufShape hs{head_tiles.qtype, head_tiles.n, head_tiles.k};
            gguf_scratch = std::max(
                gguf_scratch, ops::detail::gguf_project_workspace_bytes({&hs, 1}, 1, kHeadRows));
        }
        gguf_scratch += round_up(t * bf16_plane * 4, kAlign);
        std::size_t bytes = 0;
        const auto add    = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        // Call scope.
        add(kPool * t * h * 4);           // residual states
        add(3 * t * h * 2);               // attention inputs, BF16
        add(3 * t * h * 4);               // attention inputs, FP32
        add(3 * t * h * 4);               // raw mixes
        add(4 * t * h * 4);               // messages
        add(t * h * 2);                   // MoE input BF16 (and the final rows)
        add(t * h * 4);                   // MoE input FP32
        add(t * h * 4);                   // MoE raw mix
        if (options.dspark) {             // the drafter's stored taps
            add((model.dspark_config()->target_visits.size() - 1) * t * h * 4);
            if (options.sampled_drafts) { // a sampled step's row and its sampler
                add(std::size_t(vocab) * 4);
                add(ops::sampling_workspace_capacity_bytes(std::min(vocab, sample_domain()), 1, 1));
            }
        }
        // Visit scope.
        add(t * query_rows * 4);          // [Q; gate; relative]
        add(t * 2 * kvd * 4);             // raw K, V
        add(t * 2 * kvd * 4 / kD * kTaps); // dynamic taps
        add(t * query_heads * 4);         // sinks
        add(product_split_floats() * 4);  // the FP32 products' k-slice sums
        add(t * q_floats * 4);            // q
        add(t * query_heads * 16 * 4);    // r
        add(kernels::attention_workspace_floats(int(t), query_heads, 1) * 4); // far field states
        add(t * q_floats * 2);            // attention out BF16
        add(t * h * 4);                   // output product
        // A quantized or sealed visit's F16 staging, and a sealed one's calls and its BF16 output
        // beside a q8_1 one.
        if (kvfmt.staged() || kvfmt.sealed()) { add(t * 2 * kvd * 2); }
        if (kvfmt.sealed()) {
            add(std::max(sealed.workspace_bytes(1, int(t)),
                         sealed.workspace_bytes(decode_rows(), 1)));
            add(std::size_t(decode_rows()) * q_floats * 2);
        }
        // Controllers of three inputs: [rms x; rms m] (up to kGemvRows rows; their two scales past
        // that), the rank's hidden state, forget and gain.
        add(3 * std::min<std::size_t>(t, kernels::kGemvRows) * 2 * h * 4);
        add(3 * t * 2 * 4);
        add(3 * t * rank * 4);
        add(2 * 3 * t * h * 4);
        // The head runs after the final layer has released its expert scratch.
        const std::size_t plane = round_up(std::size_t(kHeadRows) * head_tiles.n * 4, kAlign);
        add(kHeadRows * h * 2);
        if (cd_logits) { add(ops::loop_cd_logits_workspace_bytes(kHeadRows)); }
        std::size_t moe = 0;
        {
            const std::size_t pairs = t * config.top_k_experts;
            moe += round_up(pairs * 4, kAlign) * 3;                   // ids, weights, pair scales
            moe += round_up(t * config.num_experts * 4, kAlign);      // logits
            moe += round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign);
            moe += round_up(pairs * width * 2, kAlign);
            const std::size_t vt = std::min<std::size_t>(t, CpuExperts::kMaxTokens);
            const std::size_t vp = vt * config.top_k_experts;
            const std::size_t vector =
                round_up(gguf::vector_activation_bytes(int(h), int(vt)), kAlign) +
                round_up(gguf::vector_activation_bytes(int(width), int(vp)), kAlign) +
                round_up(vt * h * 8, kAlign);
            const std::size_t matrix =
                round_up(ExpertMatrixScratch::activation_bytes(int(h), int(width), int(pairs)), kAlign);
            moe += round_up(ExpertMatrixScratch::product_bytes(h, width, pairs), kAlign);
            moe += std::max(vector, matrix);
            if (model.expert_parallel()) {
                moe += round_up(pairs * 4, kAlign) +
                       round_up(gguf::moe_routing_bytes(int(config.num_experts), int(pairs)), kAlign) +
                       round_up(t * h * 8, kAlign);
            }
        }
        const std::size_t decode = kernels::attention_workspace_floats(
            decode_rows(), query_heads, std::max(decode_splits_full, decode_splits_sliding)) * 4;
        return bytes + std::max(moe, plane) + round_up(decode, kAlign) + gguf_scratch +
               (16u << 20);
    }

    // ---- Expert parallelism ----------------------------------------------------------------------

    [[nodiscard]] int max_moe_tokens() const {
        return std::max({int(options.prefill_chunk), int(options.sequences),
                         gguf::kMaxVectorColumns});
    }

    // A MoE call's packed input: the activation the experts read (a call of up to 8 tokens with a
    // q8_1 form: that form; others: BF16 [T][H]), then the ids, weights and pair scales,
    // 256-aligned.
    struct ExpertInput {
        std::size_t activation = 0, ids = 0, weights = 0, scales = 0, bytes = 0;
    };

    // `q8`: the call carries its q8_1 vector form (up to 8 tokens), which it then sends instead
    // of its BF16 rows.
    [[nodiscard]] ExpertInput expert_input(int t, bool q8) const {
        const std::size_t pairs = std::size_t(t) * config.top_k_experts;
        ExpertInput out;
        out.activation = q8 ? gguf::vector_activation_bytes(hidden, t) : std::size_t(t) * hidden * 2;
        out.ids     = round_up(out.activation, kAlign);
        out.weights = out.ids + round_up(pairs * 4, kAlign);
        out.scales  = out.weights + round_up(pairs * 4, kAlign);
        out.bytes   = out.scales + pairs * 4;
        return out;
    }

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
            round_up(pairs * w * 2, kAlign) +
            round_up(ExpertMatrixScratch::product_bytes(h, w, pairs), kAlign);
        const std::size_t vector =
            round_up(gguf::vector_activation_bytes(int(w), int(vector_pairs)), kAlign);
        const std::size_t matrix =
            round_up(ExpertMatrixScratch::activation_bytes(int(h), int(w), int(pairs)), kAlign);
        return bytes + std::max(vector, matrix) + (std::size_t(1) << 20);
    }

    void allocate_expert_peers() {
        if (!model.expert_parallel()) { return; }
        const int t = max_moe_tokens();
        const std::size_t input =
            std::max(expert_input(t, false).bytes, expert_input(gguf::kMaxVectorColumns, true).bytes);
        const std::size_t part = std::size_t(t) * hidden * 8;
        expert_pack            = DeviceBuffer(input);
        expert_exchange        = std::make_unique<ExpertParallelExchange>(device, input, part);
        expert_peers.resize(device.size());
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding bind(device, r);
            CUDA_CHECK(cudaStreamCreateWithFlags(&expert_peers[r].stream, cudaStreamNonBlocking));
            expert_peers[r].workspace = std::make_unique<WorkspaceArena>(expert_part_bytes(t));
        }
        divide_head();
    }

    void divide_head() {
        const int columns = gguf::kMaxVectorColumns;
        // Only the q8_1 decode head divides; a model with BF16 matrices has no such calls.
        if (bf16_rows) { return; }
        if (!models::DividedHead::divides(head, device.size())) { return; }
        const auto speed        = rank_copy_bandwidth(device);
        const auto free         = rank_free_bytes(device);
        const std::size_t input = gguf::vector_activation_bytes(hidden, columns);
        double speeds           = 0;
        for (const double v : speed) { speeds += v; }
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

    // The SiTU middles of a call's pairs from their FP32 [gate; up] rows.
    void situ(const float* gu, int pairs, const float* pair_scale, __nv_bfloat16* middle,
              cudaStream_t on) const {
        const int width = int(config.moe_intermediate_size);
        kernels::situ_rows(gu, 2 * std::int64_t(width), pairs, width, pair_scale, config.gate_cap,
                           config.up_cap, middle, on);
    }

    // The same middles as the down product's vector activation `act` (vector_activation_bytes of
    // width x pairs).
    void situ_q8(const float* gu, int pairs, const float* pair_scale, void* act,
                 cudaStream_t on) const {
        const int width = int(config.moe_intermediate_size);
        auto* base      = static_cast<std::byte*>(act);
        const std::size_t scales = gguf::vector_activation_scales_offset(width, pairs);
        kernels::situ_q8(gu, 2 * std::int64_t(width), pairs, width, pair_scale, config.gate_cap,
                         config.up_cap, reinterpret_cast<std::int8_t*>(base),
                         reinterpret_cast<half2*>(base + scales), on);
    }

    // The same middles as the down product's matrix activation `act` (moe_matrix_activation_bytes
    // of width x pairs, routing order) for weights of type `down`, without the BF16 plane.
    void situ_matrix(const float* gu, int pairs, const float* pair_scale, gguf::GgmlType down,
                     const gguf::MoeRouting& routing, void* act, cudaStream_t on) const {
        const int width = int(config.moe_intermediate_size);
        kernels::situ_matrix(
            gu, 2 * std::int64_t(width), pairs, width, pair_scale, config.gate_cap, config.up_cap,
            gguf::moe_matrix_activation(down, width, options.nvfp4_a4), routing, act, on);
    }

    // A BF16 or MXFP8 layer's routed experts over the pairs of `routing`: FP32 [gate; up] rows
    // `gu`, their SiTU middles, then each pair's FP32 product row in `rows` ([pairs][hidden]).
    void dense_experts(bool mxfp8, const void* const* tables, const gguf::MoeRouting& routing,
                       int max_active, const __nv_bfloat16* x, float* gu, __nv_bfloat16* middle,
                       const float* pair_scale, int pairs, float* rows, cudaStream_t on) const {
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        if (mxfp8) {
            ops::mxfp8_expert_rows(tables + 2 * e, tables, 2 * width, hidden, routing.bounds,
                                       routing.sorted, routing.active, routing.active_count,
                                       max_active, pairs, x, k, gu, on);
            situ(gu, pairs, pair_scale, middle, on);
            ops::mxfp8_expert_rows(tables + 3 * e, tables + e, hidden, width, routing.bounds,
                                       routing.sorted, routing.active, routing.active_count,
                                       max_active, pairs, middle, 1, rows, on);
        } else {
            ops::bf16_expert_rows(tables + 2 * e, 2 * width, hidden, routing.bounds,
                                      routing.sorted, routing.active, routing.active_count,
                                      max_active, pairs, x, k, gu, on);
            situ(gu, pairs, pair_scale, middle, on);
            ops::bf16_expert_rows(tables + 3 * e, hidden, width, routing.bounds, routing.sorted,
                                      routing.active, routing.active_count, max_active, pairs,
                                      middle, 1, rows, on);
        }
    }

    // One rank's part of a MoE call of layer `p`: the call's pairs routed to the experts the rank
    // holds (rank `rank` of LayerPlan::expert_held), through its `tables`, weighted into the 2^-32
    // fixed-point sum `fixed` ([T][H]). A vector call (vector_call(): up to 8 tokens, or a wide
    // decode call) reads its q8_1 activation `act`, other calls their BF16 rows `x`.
    void expert_part(const LayerPlan& p, std::size_t rank, const void* const* tables,
                     const void* act, const __nv_bfloat16* x, const std::int32_t* ids, const float* weights,
                     const float* pair_scale, int t, unsigned long long* fixed,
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
        const gguf::MoeTable gate_up{tables + 2 * e, p.gate_up_row_bytes, 2 * width, hidden,
                                     p.gate_up_aligned16, options.nvfp4_a4};
        const gguf::MoeTable down{tables + 3 * e, p.down_row_bytes, hidden, width, p.down_aligned16,
                                  options.nvfp4_a4};
        const int max_active = std::max(1, std::min(pairs, p.expert_held_count[rank]));
        auto* middle =
            static_cast<__nv_bfloat16*>(space.alloc_bytes(std::size_t(pairs) * width * 2).data);
        auto* gu = static_cast<float*>(
            space.alloc_bytes(ExpertMatrixScratch::product_bytes(hidden, width, pairs)).data);
        if (p.bf16 || p.mxfp8) {
            auto* rows = gu;
            dense_experts(p.mxfp8, tables, routing, max_active, x, gu, middle, pair_scale, pairs,
                          rows, on);
            gguf::moe_weighted_rows(rows, mine, weights, t, k, hidden, fixed, on);
            return;
        }
        if (act != nullptr) {
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
            void* act2      = space.alloc_bytes(gguf::vector_activation_bytes(width, pairs)).data;
            CUDA_CHECK(cudaMemsetAsync(fixed, 0, std::size_t(t) * hidden * 8, on));
            // Another rank's pairs keep zero rows; their middles are never read.
            CUDA_CHECK(cudaMemsetAsync(gu, 0, std::size_t(pairs) * 2 * width * 4, on));
            gguf::MoeOutput rows;
            rows.f32 = gu;
            gguf::moe_vector_product(p.gate_up_type, gate_up, routing, max_active, k, k, act, t,
                                     rows, chunk, on);
            situ_q8(gu, pairs, pair_scale, act2, on);
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            gguf::moe_vector_product(p.down_type, down, routing, max_active, 1, k, act2, pairs, out,
                                     chunk, on);
            return;
        }
        void* rows_act =
            space.alloc_bytes(ExpertMatrixScratch::activation_bytes(hidden, width, pairs)).data;
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(p.gate_up_type, hidden, options.nvfp4_a4), x, routing,
            pairs, k, rows_act, on);
        gguf::moe_matrix_product(p.gate_up_type, gate_up, routing, max_active, pairs, true,
                                 rows_act, gu, on);
        void* act2 = rows_act;
        situ_matrix(gu, pairs, pair_scale, p.down_type, routing, act2, on);
        auto* rows = gu;
        gguf::moe_matrix_product(p.down_type, down, routing, max_active, pairs, true, act2, rows,
                                 on);
        gguf::moe_weighted_rows(rows, mine, weights, t, k, hidden, fixed, on);
    }

    // Expert parallelism's MoE call after rank 0 has routed it: the input goes to every other
    // rank, each runs its part while rank 0 runs its own, and the parts' exact fixed-point sum
    // becomes the residual's product.
    void experts_parallel(const LayerPlan& p, const __nv_bfloat16* x, const void* act,
                          const std::int32_t* ids, const float* weights, const float* pair_scale,
                          int t, kernels::ResidualArgs& residual) {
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
        CUDA_CHECK(cudaMemcpyAsync(pack + layout.scales, pair_scale, pairs * 4,
                                   cudaMemcpyDeviceToDevice, stream));
        const std::size_t slot = expert_exchange->send(pack, layout.bytes, stream);
        for (std::size_t r = 1; r < device.size(); ++r) {
            RankBinding bind(device, r);
            ExpertPeer& peer = expert_peers[r];
            auto* input      = static_cast<std::byte*>(
                expert_exchange->receive(r, layout.bytes, slot, peer.stream));
            expert_part(p, r, static_cast<const void* const*>(p.peer_tables[r].p),
                        act != nullptr ? input : nullptr,
                        reinterpret_cast<const __nv_bfloat16*>(input),
                        reinterpret_cast<const std::int32_t*>(input + layout.ids),
                        reinterpret_cast<const float*>(input + layout.weights),
                        reinterpret_cast<const float*>(input + layout.scales), t,
                        static_cast<unsigned long long*>(expert_exchange->part(r)), *peer.workspace,
                        peer.stream);
            expert_exchange->reply(r, part, slot, peer.stream);
        }
        auto* fixed = static_cast<unsigned long long*>(workspace->alloc_bytes(part).data);
        expert_part(p, 0, static_cast<const void* const*>(p.tables.p), act, x,
                    ids, weights, pair_scale, t, fixed, *workspace, stream);
        std::vector<const unsigned long long*> parts;
        for (void* received : expert_exchange->collect(part, slot, stream)) {
            parts.push_back(static_cast<const unsigned long long*>(received));
        }
        gguf::add_fixed_parts(fixed, parts.data(), int(parts.size()), std::int64_t(t) * hidden,
                              stream);
        residual.fixed = fixed;
    }

    // ---- Shared pieces ---------------------------------------------------------------------------

    struct Q8Act {
        void* base = nullptr;
        kernels::Q8Rows rows;
    };
    static Q8Act q8_view(void* base, int k, int t) {
        Q8Act q;
        q.base    = base;
        q.rows.qs = static_cast<std::int8_t*>(base);
        q.rows.ds = reinterpret_cast<half2*>(static_cast<std::uint8_t*>(base) +
                                             gguf::vector_activation_scales_offset(k, t));
        return q;
    }
    Q8Act alloc_q8(int k, int t, int count = 1) {
        return q8_view(workspace->alloc_bytes(std::size_t(count) * q8_bytes(k, t)).data, k, t);
    }

    // out[:, c] = W x_c for the q8_1 rows x: FP32 columns `column_stride` apart, from row `row`.
    void vector_f32(const void* x, const Weight& w, int t, float* out, int column_stride,
                    int row = 0) {
        gguf::VectorOutput o;
        o.f32           = out + row;
        o.column_stride = column_stride;
        gguf::vector_product(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), w.n, w.k, x,
                             t, o, stream);
    }

    // out[:, c] = W x_c for BF16 rows x [K, T]: FP32 columns `column_stride` apart, from `row`.
    // A BF16 W (rows a multiple of 4) multiplies through Linear's A16 route, which writes 16-byte
    // aligned [N, T] planes: straight into `out` when it is one, else into a scratch plane whose
    // first min(N, column_stride - row) rows of each column are then copied out.
    void project_f32(const Tensor& x, const Weight& w, float* out, int column_stride, int row = 0) {
        project_f32(x, w, out, column_stride, row, *workspace, stream);
    }
    void project_f32(const Tensor& x, const Weight& w, float* out, int column_stride, int row,
                     WorkspaceArena& work, cudaStream_t on) const {
        if (w.qtype == QType::BF16) {
            if (w.n % 4 != 0) {
                throw std::invalid_argument("inkling2: a BF16 matrix of rows not a multiple of 4");
            }
            const int t = x.ne[1];
            if (column_stride == w.n && reinterpret_cast<std::uintptr_t>(out + row) % 16 == 0) {
                Tensor y(out + row, DType::FP32, {w.n, t});
                ops::linear(x, w, y, on);
                return;
            }
            auto scope  = work.scope();
            auto* plane = static_cast<float*>(work.alloc_bytes(std::size_t(w.n) * t * 4).data);
            Tensor y(plane, DType::FP32, {w.n, t});
            ops::linear(x, w, y, on);
            const int kept = std::min(w.n, column_stride - row);
            CUDA_CHECK(cudaMemcpy2DAsync(out + row, std::size_t(column_stride) * 4, plane,
                                         std::size_t(w.n) * 4, std::size_t(kept) * 4,
                                         std::size_t(t), cudaMemcpyDeviceToDevice, on));
            return;
        }
        ops::detail::GgufProduct product;
        product.weight   = &w;
        product.f32      = out;
        product.f32_rows = column_stride;
        product.row      = row;
        ops::detail::gguf_project(x, {&product, 1}, work, on);
    }

    // Rows ids[0, n) of the token table or the head as FP32 rows `ld` apart, every value exact.
    void table_rows(const Weight& w, const std::int32_t* ids, int n, float* out, std::int64_t ld,
                    cudaStream_t on) const {
        if (w.qtype == QType::BF16) {
            kernels::bf16_rows_f32(static_cast<const __nv_bfloat16*>(w.qdata), w.k, ids, n, out, ld,
                                   on);
            return;
        }
        gguf::dequantize_rows(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), w.k, ids, n,
                              out, ld, on);
    }

    // W x into FP32 [T][column_stride] from row `row`, x in the call's form: q8_1 rows (up to 8)
    // or BF16 rows. A BF16 W multiplies the BF16 rows in either form (a call of q8_1 rows writes
    // them too where attention_bf16 needs them).
    void product(const Weight& w, const void* xq, const __nv_bfloat16* x, int t, float* out,
                 int column_stride, int row = 0) {
        if (xq != nullptr && w.qtype != QType::BF16) {
            vector_f32(xq, w, t, out, column_stride, row);
            return;
        }
        if (x == nullptr) {
            throw std::logic_error("inkling2: a BF16 product of a call without BF16 rows");
        }
        project_f32(Tensor(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.k, t}), w, out,
                    column_stride, row);
    }

    // product() for a layer's projections of one call: the GGUF matrices with q8_1 inputs of one
    // block type and row size share a launch (ops::detail::gguf_vector_project); the others run
    // one at a time.
    struct Projection {
        const Weight* w;
        const void* xq;
        const __nv_bfloat16* x;
        float* out;
        int column_stride;
        int row;
    };
    void products(std::span<const Projection> list, int t) {
        std::vector<ops::detail::GgufVectorProduct> queued;
        queued.reserve(list.size());
        for (const Projection& p : list) {
            if (p.xq == nullptr || p.w->qtype == QType::BF16) {
                product(*p.w, p.xq, p.x, t, p.out, p.column_stride, p.row);
                continue;
            }
            ops::detail::GgufVectorProduct& q = queued.emplace_back();
            q.weight            = p.w;
            q.activation        = p.xq;
            q.out.f32           = p.out + p.row;
            q.out.column_stride = p.column_stride;
        }
        if (!queued.empty()) { ops::detail::gguf_vector_project(queued, t, stream); }
    }

    static constexpr std::size_t kStagingRegions = 4;

    // Tokens, positions, and when given sequences and branch starts, to the device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {}) {
        staged->synchronize();
        auto* host = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (a.size() > rows || b.size() > rows || c.size() > rows || g.size() > rows) {
            throw std::invalid_argument("inkling2 executor: staging overflow");
        }
        std::copy(a.begin(), a.end(), host);
        std::copy(b.begin(), b.end(), host + rows);
        std::copy(c.begin(), c.end(), host + 2 * rows);
        std::copy(g.begin(), g.end(), host + 3 * rows);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens.p, host, a.size() * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_positions.p, host + rows, b.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        if (!c.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_sequences.p, host + 2 * rows, c.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        if (!g.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(d_starts.p, host + 3 * rows, g.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
        }
        staged->record(stream);
    }

    // ---- The forward pass ------------------------------------------------------------------------

    // One sequence's rows of a shared prompt pass (forward_pieces): its first row in the call, its
    // rows and its first position.
    struct CallPiece {
        std::uint32_t sequence = 0;
        int row = 0, t = 0, first = 0;
    };

    // A call's rows and the buffers that live across its visits.
    struct Call {
        int t     = 0;
        bool q8   = false; // up to 8 rows: the vector kernels' q8_1 activations
        bool chunk = false;
        std::uint32_t sequence = 0; // a prompt chunk's
        int first = 0;              // a prompt chunk's first position
        int kept  = 0;              // a prompt chunk's rows the sequence keeps
        bool keep = false;          // a decode or verification call keeps its rows' history
        int row_group = 1;          // a verification's rows a full visit's attention block takes
        bool one               = false;      // a verification's rows are one sequence's
        std::span<const std::uint32_t> branches; // a branch pass's rows a branch, after the shared
        kernels::Rows rows;
        States states;
        // The attention's three normed inputs (input 0 alone when `distinct` is 1): BF16 rows,
        // their q8_1 activations and FP32 rows; the raw mixes (a later pass's core visits); the
        // messages; the MoE input in the same forms.
        int distinct = 1;
        bool inputs_ready = false;
        __nv_bfloat16* in_bf16 = nullptr;
        Q8Act in_q;
        std::size_t in_q_stride = 0;
        float* in_f32 = nullptr;
        float* raw    = nullptr;
        float* messages = nullptr;
        __nv_bfloat16* ffn_bf16 = nullptr;
        Q8Act ffn_q;
        float* ffn_f32 = nullptr;
        float* ffn_raw = nullptr;
        std::int64_t plane = 0; // elements of one [T][H] plane
        // DSpark: the stored taps ([taps - 1] planes; the last tap is the final hidden, in ffn_f32)
        // and the rows [0, spark_rows) whose drafter caches the call writes.
        float* spark_taps = nullptr;
        int spark_rows    = 0;
        // A call of at most kernels::kSplitRows rows: the split depth mixes' scratch.
        float* split = nullptr;
        // A visit of more than kernels::kGemvRows rows: its FP32 products' k-slice sums.
        float* product_split = nullptr;
        bool guess   = false; // a decode call that reads its visits' guessed experts ahead
        bool guessed = false; // the guess stream has work of this call to join
        // A shared prompt pass: its pieces, in row order (empty: a call of one sequence).
        std::vector<CallPiece> pieces;
    };

    [[nodiscard]] const void* input_q(const Call& c, int i) const {
        if (!c.q8) { return nullptr; }
        return static_cast<const std::byte*>(c.in_q.base) + std::size_t(i) * c.in_q_stride;
    }

    // The depth mix over the states (the blocks so far and the current state).
    kernels::MixArgs mix_args(const Call& c, const float* queries, int count) const {
        kernels::MixArgs m;
        const States& s = c.states;
        int n           = 0;
        for (const int b : s.blocks) { m.states[n++] = s.buffers[b]; }
        m.states[n++]  = s.buffers[s.cur];
        m.count        = n;
        m.queries      = queries;
        m.query_count  = count;
        m.tokens       = c.t;
        m.hidden       = hidden;
        m.eps          = eps;
        m.query_stride = c.plane;
        m.split        = c.split;
        return m;
    }

    // The attention inputs of visit v as the visit's mix gives them: normed into the input buffers,
    // or raw for its controllers. Layer 0 reads the current state alone.
    kernels::MixArgs attention_mix(Call& c, std::size_t v) {
        const VisitPlan& vp = visits[v];
        const LayerPlan& lp = layers[vp.layer];
        kernels::MixArgs m  = mix_args(c, lp.attention_mix, lp.mix_queries);
        if (vp.control) {
            m.raw = c.raw;
            return m;
        }
        if (lp.full) {
            m.norm[0] = lp.query_norm;
            m.norm[1] = lp.key_norm;
            m.norm[2] = lp.value_norm;
        } else {
            m.norm[0] = lp.input_norm;
        }
        set_outputs(c, m.out, m.out_q, m.f32, m.q8_stride, c.in_bf16, c.in_q, c.in_q_stride,
                    c.in_f32);
        return m;
    }

    // A call of BF16 rows writes them; a call of q8_1 rows writes those, and the BF16 rows where it
    // holds them (`bf16` null otherwise: its attention inputs with attention_bf16).
    void set_outputs(const Call& c, __nv_bfloat16*& out, kernels::Q8Rows& out_q, float*& f32,
                     std::int64_t& q8_stride, __nv_bfloat16* bf16, const Q8Act& q,
                     std::size_t q_stride, float* rows) const {
        if (c.q8) {
            out_q     = q.rows;
            q8_stride = std::int64_t(q_stride);
        }
        out = bf16;
        f32 = rows;
    }

    // The FFN input of visit v's MoE: normed, or raw for its controller.
    kernels::MixArgs ffn_mix(Call& c, std::size_t v) {
        const VisitPlan& vp = visits[v];
        const LayerPlan& lp = layers[vp.layer];
        kernels::MixArgs m  = mix_args(c, lp.ffn_mix, 1);
        if (vp.control) {
            m.raw = c.ffn_raw;
            return m;
        }
        m.norm[0] = lp.ffn_norm;
        std::int64_t unused = 0;
        set_outputs(c, m.out, m.out_q, m.f32, unused, c.ffn_bf16, c.ffn_q, 0, c.ffn_f32);
        return m;
    }

    // The output's mix: the final norm into the MoE input's BF16 or q8_1 rows.
    // With the DSpark or DFlash2 drafter its FP32 rows too (the drafter's last tap), in the MoE
    // input's.
    kernels::MixArgs output_mix_args(Call& c) {
        kernels::MixArgs m = mix_args(c, output_mix, 1);
        m.norm[0]          = final_norm;
        std::int64_t unused = 0;
        float* none         = nullptr;
        set_outputs(c, m.out, m.out_q, none, unused, c.ffn_bf16, c.ffn_q, 0,
                    spark || spine_final_tap >= 0 ? c.ffn_f32 : nullptr);
        return m;
    }

    // Whether visit v + 1's attention mix can run inside visit v's last residual update: the
    // states it reads are the ones visit v leaves.
    [[nodiscard]] bool fuses_next(std::size_t v) const {
        return v + 1 < visits.size() && !visits[v + 1].restart && !visits[v + 1].reference_start &&
               visits[v + 1].layer > 0;
    }

    // The controllers of `count` inputs: x[i] + its message, through the layer's controllers
    // `which[i]`, normed with norm[i] into the outputs (query_stride and q8_stride apart).
    void control(const Call& c, const LayerPlan& lp, int count, const std::array<const float*, 3>& x,
                 const std::array<const float*, 3>& message, const std::array<int, 3>& which,
                 const std::array<const float*, 3>& norm, __nv_bfloat16* out_bf16,
                 const Q8Act& out_q, std::size_t q_stride, float* out_f32) {
        auto scope    = workspace->scope();
        const int t   = c.t, r = int(config.gate_rank);
        // Past kGemvRows rows the down products scale the inputs' rows as they load them; up to
        // kGemvRows the vector kernels read the concat rows.
        const bool tiled = t > kernels::kGemvRows;
        auto* concat     = tiled ? nullptr
                                 : static_cast<float*>(workspace->alloc_bytes(
                                       std::size_t(count) * t * 2 * hidden * 4).data);
        auto* scales     = tiled ? static_cast<float*>(
                                       workspace->alloc_bytes(std::size_t(count) * t * 2 * 4).data)
                                 : nullptr;
        auto* state   = static_cast<float*>(workspace->alloc_bytes(std::size_t(count) * t * r * 4).data);
        auto* forget  = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(count) * c.plane * 4).data);
        auto* gain    = static_cast<float*>(
            workspace->alloc_bytes(std::size_t(count) * c.plane * 4).data);
        kernels::ControlInputs ci;
        kernels::ControlApply ca;
        for (int i = 0; i < count; ++i) {
            ci.x[i] = ca.x[i] = x[i];
            ci.message[i] = ca.message[i] = message[i];
            ca.forget[i] = forget + i * c.plane;
            ca.gain[i]   = gain + i * c.plane;
            ca.norm[i]   = norm[i];
        }
        ci.count = ca.count = count;
        ci.tokens = ca.tokens = t;
        ci.hidden = ca.hidden = hidden;
        ci.concat = concat;
        ci.scales = scales;
        kernels::control_inputs(ci, stream);
        // Every input's down product in one launch, then their forget and gain products in one.
        kernels::GemvBatch down, up;
        for (int i = 0; i < count; ++i) {
            const int w = which[i];
            float* h    = state + std::int64_t(i) * t * r;
            down.w[i]   = lp.control_down[w];
            down.x[i]   = tiled ? nullptr : concat + std::int64_t(i) * t * 2 * hidden;
            down.out[i] = h;
            up.w[2 * i]       = lp.control_forget[w];
            up.x[2 * i]       = h;
            up.out[2 * i]     = forget + i * c.plane;
            up.w[2 * i + 1]   = lp.control_gain[w];
            up.x[2 * i + 1]   = h;
            up.out[2 * i + 1] = gain + i * c.plane;
        }
        down.count = count;
        up.count   = 2 * count;
        if (tiled) {
            kernels::control_down(r, down, ci, c.product_split, stream);
        } else {
            kernels::gemm_f32_batch(r, t, 2 * hidden, down, c.product_split, stream);
        }
        kernels::gemm_f32_batch(hidden, t, r, up, c.product_split, stream);
        ca.eps          = eps;
        ca.query_stride = c.plane;
        set_outputs(c, ca.out, ca.out_q, ca.f32, ca.q8_stride, out_bf16, out_q, q_stride, out_f32);
        kernels::control_apply(ca, stream);
    }

    // The embedding rows of the staged tokens, normed, into the call's first state. An image's
    // rows then take the place of their tokens' rows as the tower made them, without the norm.
    void embed(Call& c, std::span<const ImageRows> images, const std::int32_t* ids = nullptr) {
        States& s = c.states;
        s.cur     = 0;
        float* h  = s.buffers[0];
        table_rows(embedding, ids != nullptr ? ids : static_cast<const std::int32_t*>(d_tokens.p),
                   c.t, h, hidden, stream);
        kernels::rms_norm(h, embedding_norm, hidden, c.t, eps, nullptr, stream, {}, h);
        // A piece at a time through the device rows, each copy ordered after the placement before.
        for (const ImageRows& piece : images) {
            const int count = int(piece.embeddings.size() / std::size_t(hidden));
            CUDA_CHECK(cudaMemcpyAsync(d_media.p, piece.embeddings.data(),
                                       piece.embeddings.size() * 2, cudaMemcpyHostToDevice,
                                       stream));
            kernels::place_rows(static_cast<const __nv_bfloat16*>(d_media.p), count, hidden,
                                h + std::int64_t(piece.row) * hidden, stream);
        }
    }

    // ---- The vision tower -----------------------------------------------------------------------

    void plan_vision() {
        if (!model.vision()) {
            throw std::invalid_argument("inkling2 executor: images need the model's vision tower");
        }
        tower = std::make_unique<VisionTower>(model, options.vision_max_patches);
        const VisionConfig& vc = tower->config();
        // The tower consumes the patches before it writes the rows. Prompt
        // placement reuses the same storage after encoding has finished.
        const auto row_values   = std::size_t(vc.max_image_tokens) * hidden;
        const auto patch_values = std::size_t(options.vision_max_patches) * vc.patch_features();
        d_media                 = DeviceBuffer(std::max(row_values, patch_values) * 2);
    }

    [[nodiscard]] std::uint64_t vision_owned_bytes() const noexcept {
        if (!tower) { return 0; }
        return tower->owned_bytes() + d_media.bytes;
    }

    std::uint32_t encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                               std::span<std::uint16_t> rows) {
        if (!tower) { throw std::invalid_argument("inkling2 encode_image: no vision tower"); }
        const VisionConfig& vc  = tower->config();
        const std::uint32_t span = VisionTower::span_rows(grid_w, grid_h);
        if (grid_w <= 0 || grid_h <= 0 || grid_w % 2 != 0 || grid_h % 2 != 0 ||
            std::uint64_t(grid_w) * std::uint64_t(grid_h) > options.vision_max_patches ||
            patches.size() != std::size_t(grid_w) * grid_h * vc.patch_features() ||
            span > vc.max_image_tokens || rows.size() < std::size_t(span) * hidden) {
            throw std::invalid_argument("inkling2 encode_image: invalid image");
        }
        CUDA_CHECK(cudaMemcpyAsync(d_media.p, patches.data(), patches.size() * 2,
                                   cudaMemcpyHostToDevice, stream));
        workspace->reset();
        tower->encode(static_cast<const __nv_bfloat16*>(d_media.p), grid_w, grid_h,
                      static_cast<__nv_bfloat16*>(d_media.p), *workspace, stream);
        CUDA_CHECK(cudaMemcpyAsync(rows.data(), d_media.p, std::size_t(span) * hidden * 2,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        return span;
    }

    // Checks a call's images against its t rows.
    void check_images(std::span<const ImageRows> images, int t) const {
        if (images.empty()) { return; }
        if (!tower) { throw std::invalid_argument("inkling2 forward: images need the vision tower"); }
        std::size_t next = 0;
        for (const ImageRows& piece : images) {
            const std::size_t count = piece.embeddings.size() / std::size_t(hidden);
            if (count == 0 || piece.embeddings.size() % std::size_t(hidden) != 0 || piece.row < next ||
                piece.row + count > std::size_t(t) || count > tower->config().max_image_tokens) {
                throw std::invalid_argument("inkling2 forward: image rows outside the call or out "
                                            "of order");
            }
            next = piece.row + count;
        }
    }

    // Rows of the call whose history a prompt chunk keeps: the last kHistory the sequence keeps.
    [[nodiscard]] std::pair<int, int> kept_history(const Call& c) const {
        return {std::max(0, c.kept - kR), c.kept};
    }

    // The rows of `part` over a sealed visit's pages and edge store (`p`, the visit's own or the
    // one it stores into, `earlier`): queries [T][query heads][128], staged keys and values [T][KV
    // heads][128], the output [T][query heads * 128]. A prompt chunk's kept rows run in one call,
    // then each branch's in its own, which continues the sequence from the shared ones.
    void sealed_attention(const VisitPlan& p, const Call& part, bool earlier, float* q, __half* k,
                          __half* v, const ops::sealed::AttentionTerms& terms, __nv_bfloat16* out) {
        const auto layer = sealed_layer(p);
        const auto run   = [&](std::int64_t row, int width, int batch, bool branch) {
            if (width == 0) { return; }
            models::SealedSequences::Call call;
            call.queries =
                Tensor(q + row * query_heads * kD, DType::FP32, {kD, query_heads, width, batch});
            call.keys      = Tensor(k + row * kvd, DType::FP16, {kD, kv_heads, width, batch});
            call.values    = Tensor(v + row * kvd, DType::FP16, {kD, kv_heads, width, batch});
            call.positions = part.rows.positions + row;
            call.sequences = part.rows.sequences != nullptr
                                   ? part.rows.sequences
                                   : static_cast<const std::int32_t*>(d_lanes.p) + part.rows.sequence;
            call.width     = width;
            call.batch     = batch;
            call.scale     = 1.0f / std::sqrt(float(kD));
            call.terms     = terms;
            call.terms.sinks += row * terms.sink_stride;
            call.terms.bias.rows += row * query_heads * 16;
            call.terms.gate.data =
                static_cast<const float*>(terms.gate.data) + row * terms.gate.stride;
            call.branch = branch || earlier;
            call.out    = out + row * query_heads * kD;
            sealed.attend(layer, call, *workspace, stream);
        };
        if (!part.chunk) {
            run(0, part.one ? part.t : 1, part.one ? 1 : part.t, false);
            return;
        }
        const int kept = part.branches.empty() ? part.t : part.rows.shared;
        run(0, kept, 1, false);
        if (!earlier && kept <= int(page_tokens)) {
            sealed.seal({&layer, 1}, part.sequence, std::uint32_t(part.first),
                        std::uint32_t(part.first + kept), stream);
        }
        int row = kept;
        for (const std::uint32_t width : part.branches) {
            run(row, int(width), 1, true);
            row += int(width);
        }
    }

    kernels::History site(std::size_t v, int offset) const {
        kernels::History h;
        h.ring        = static_cast<float*>(history.p) + std::int64_t(v) * kR * slot_floats + offset;
        h.seq_stride  = std::int64_t(visits.size()) * kR * slot_floats;
        h.slot_stride = slot_floats;
        h.slots       = kR;
        return h;
    }

    // A shared pass's piece as a prompt chunk of its own sequence: its rows' slice of the call's
    // planes (which keep the call's stride), its positions and its rows' history.
    [[nodiscard]] Call piece_call(const Call& c, const CallPiece& pc) const {
        Call p;
        p.t        = pc.t;
        p.chunk    = true;
        p.sequence = pc.sequence;
        p.first    = pc.first;
        p.kept     = pc.t;
        p.rows           = c.rows;
        p.rows.positions = c.rows.positions + pc.row;
        p.rows.sequences = nullptr;
        p.rows.sequence  = int(pc.sequence);
        p.rows.tokens    = pc.t;
        p.rows.chunk     = true;
        p.rows.first     = pc.first;
        p.rows.shared    = 0;
        p.rows.starts    = nullptr;
        p.plane          = c.plane;
        const std::int64_t at = std::int64_t(pc.row) * hidden;
        const auto slice = [at](auto* base) { return base != nullptr ? base + at : nullptr; };
        p.states = c.states;
        for (float*& buffer : p.states.buffers) { buffer = slice(buffer); }
        p.distinct   = c.distinct;
        p.in_bf16    = slice(c.in_bf16);
        p.in_f32     = slice(c.in_f32);
        p.raw        = slice(c.raw);
        p.messages   = slice(c.messages);
        p.ffn_bf16   = slice(c.ffn_bf16);
        p.ffn_f32    = slice(c.ffn_f32);
        p.ffn_raw    = slice(c.ffn_raw);
        p.spark_taps = slice(c.spark_taps);
        p.spark_rows = pc.t;
        p.split      = c.split;
        return p;
    }

    void visit(Call& c, std::size_t v) {
        const VisitPlan& vp = visits[v];
        const LayerPlan& lp = layers[vp.layer];
        States& s           = c.states;
        const int t         = c.t;
        auto scope          = workspace->scope();
        c.product_split     = t > kernels::kGemvRows
                                  ? static_cast<float*>(
                                        workspace->alloc_bytes(product_split_floats() * 4).data)
                                  : nullptr;
        if (vp.save_prelude) {
            s.prelude_blocks = s.blocks;
            s.prelude_cur    = s.cur;
        } else if (vp.restart) {
            s.bank.assign(s.blocks.begin() + std::ptrdiff_t(s.prelude_blocks.size() + 1),
                          s.blocks.end());
            s.bank_last     = s.cur;
            s.blocks        = s.prelude_blocks;
            s.cur           = s.prelude_cur;
            c.inputs_ready  = false;
        } else if (vp.reference_start) {
            // LoopCD-Logits's reference coda: from the states the reference pass's core left.
            s.blocks = std::move(s.ref_blocks);
            s.cur    = s.ref_cur;
            s.ref_blocks.clear();
            s.ref_cur      = -1;
            c.inputs_ready = false;
        }
        if (vp.control) {
            // The messages of the previous pass's states, one per input.
            kernels::MixArgs m;
            int n = 0;
            for (const int b : s.bank) { m.states[n++] = s.buffers[b]; }
            m.states[n++]  = s.buffers[s.bank_last];
            m.count        = n;
            m.queries      = lp.loop_queries;
            m.query_count  = 4;
            m.tokens       = t;
            m.hidden       = hidden;
            m.query_stride = c.plane;
            m.raw          = c.messages;
            m.split        = c.split;
            kernels::mix(m, stream);
        }
        // The attention's inputs.
        if (!c.inputs_ready) {
            if (vp.layer == 0) {
                kernels::rms_norm(s.buffers[s.cur], lp.input_norm, hidden, t, eps, c.in_bf16,
                                  stream, c.q8 ? c.in_q.rows : kernels::Q8Rows{}, c.in_f32);
            } else {
                kernels::mix(attention_mix(c, v), stream);
            }
        }
        c.inputs_ready = false;
        if (vp.control) {
            const float* x0 = c.raw;
            const float* x1 = lp.full ? c.raw + c.plane : c.raw;
            const float* x2 = lp.full ? c.raw + 2 * c.plane : c.raw;
            const std::array<const float*, 3> norms =
                lp.full ? std::array<const float*, 3>{lp.query_norm, lp.key_norm, lp.value_norm}
                        : std::array<const float*, 3>{lp.input_norm, lp.input_norm, lp.input_norm};
            control(c, lp, 3, {x0, x1, x2},
                    {c.messages, c.messages + c.plane, c.messages + 2 * c.plane}, {0, 1, 2}, norms,
                    c.in_bf16, c.in_q, c.in_q_stride, c.in_f32);
            c.distinct = 3;
        } else {
            c.distinct = lp.full ? 3 : 1;
        }
        const int ki = c.distinct == 3 ? 1 : 0, vi = c.distinct == 3 ? 2 : 0;
        const auto bf16_in = [&](int i) {
            return c.in_bf16 != nullptr ? c.in_bf16 + i * c.plane : nullptr;
        };
        const auto f32_in = [&](int i) { return c.in_f32 + i * c.plane; };

        // Projections.
        const int q_floats = query_heads * kD, rel = int(config.relative_width);
        auto* qgr = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * lp.query_rows * 4).data);
        auto* kv  = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * 2 * kvd * 4).data);
        auto* sinks = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * query_heads * 4).data);
        // The relative feature's rows: in the product's at column 2 q_floats, or, from a BF16
        // matrix of its own (Linear's A16 route writes whole [N][T] planes), a plane of their own.
        const float* relative        = qgr + 2 * q_floats;
        std::int64_t relative_stride = lp.query_rows;
        std::vector<Projection> qkv;
        for (std::size_t i = 0, row = 0; i < lp.query.size(); row += lp.query[i].n, ++i) {
            const Weight& part = lp.query[i];
            if (part.qtype == QType::BF16 && int(row) == 2 * q_floats && part.n == query_heads * rel &&
                part.n != lp.query_rows) {
                auto* plane = static_cast<float*>(
                    workspace->alloc_bytes(std::size_t(t) * part.n * 4).data);
                qkv.push_back({&part, input_q(c, 0), bf16_in(0), plane, part.n, 0});
                relative        = plane;
                relative_stride = part.n;
                continue;
            }
            qkv.push_back({&part, input_q(c, 0), bf16_in(0), qgr, lp.query_rows, int(row)});
        }
        qkv.push_back({&lp.key, input_q(c, ki), bf16_in(ki), kv, 2 * kvd, 0});
        qkv.push_back({&lp.value, input_q(c, vi), bf16_in(vi), kv, 2 * kvd, kvd});
        products(qkv, t);
        if (guesses(c, v)) { read_ahead(c, v); }
        kernels::gemm_f32(query_heads, t, hidden, lp.sinks, f32_in(0), sinks, c.product_split,
                          stream);
        float* taps = nullptr;
        const int tap_columns = 2 * kv_heads * kTaps;
        if (lp.full) {
            taps = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * tap_columns * 4).data);
            // The key and value taps in one batch: gemm_f32_batch computes both exactly as
            // gemm_f32 does (per-entry weights, activations and output columns).
            kernels::GemvBatch tap_batch;
            tap_batch.w[0]     = lp.key_taps;
            tap_batch.x[0]     = f32_in(ki);
            tap_batch.out[0]   = taps;
            tap_batch.w[1]     = lp.value_taps;
            tap_batch.x[1]     = f32_in(vi);
            tap_batch.out[1]   = taps + kv_heads * kTaps;
            tap_batch.count    = 2;
            kernels::gemm_f32_batch(kv_heads * kTaps, t, hidden, tap_batch, c.product_split, stream,
                                    0, tap_columns);
        }
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        auto* r = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * query_heads * rel * 4).data);
        // K and V into the cache, in the launch that also writes Q: a prompt chunk's sliding visit
        // attends over the staging ring (the window before the chunk comes over from the
        // sequence's ring, the chunk's keys land there, and the window that ends the chunk's kept
        // rows goes back). A full visit of an mxfp8 run encodes its rows into its planes there;
        // one of rk8v4 or rk4v4 stages them as F16 (one slot per row) for kv_store to encode, and a
        // sealed one for its own calls.
        // The caches are the visit's own, or (--loop-kv) the core's last pass's (`kvp`). A shared
        // pass runs this, and the attention, piece by piece, each over its own sequence.
        const VisitPlan& kvp = vp.store >= 0 ? visits[std::size_t(vp.store)] : vp;
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * kD;
        const bool staging   = c.chunk && !vp.full;
        const bool quantized = vp.full && kvfmt.quantized();
        const bool seals                = vp.full && kvfmt.sealed();
        KvPlaneView k_view, v_view; // a quantized full visit's planes, else null codings
        if (quantized) {
            // Paged full visits read and write through the pool's planes and the store visit's
            // execution-table row; every other quantized visit (elastic full planes, fixed
            // rings) is dense.
            const auto view = [&](const KvArea& codes, const KvArea& scales, KvCoding coding,
                                  int pool_plane) {
                KvPlaneView plane;
                plane.codes =
                    paged && vp.full
                        ? static_cast<std::uint8_t*>(pool->plane(std::size_t(pool_plane)).data)
                        : static_cast<std::uint8_t*>(codes.p);
                plane.scales =
                    paged && vp.full
                        ? static_cast<std::uint8_t*>(pool->plane(std::size_t(pool_plane) + 1).data)
                        : static_cast<std::uint8_t*>(scales.p);
                plane.code_row  = kv_code_bytes(coding);
                plane.scale_row = kv_scale_bytes(coding);
                plane.code_head  = std::int64_t(kvp.slots) * plane.code_row;
                plane.scale_head = std::int64_t(kvp.slots) * plane.scale_row;
                plane.code_seq  = plane.code_head * kv_heads;
                plane.scale_seq = plane.scale_head * kv_heads;
                plane.coding    = coding;
                if (paged && vp.full) {
                    plane.block_table  = static_cast<const std::int32_t*>(tables->matrix().data);
                    plane.table_stride = lane_pages;
                    plane.code_page    = std::int64_t(page_tokens) * kv_heads * plane.code_row;
                    plane.scale_page   = std::int64_t(page_tokens) * kv_heads * plane.scale_row;
                }
                return plane;
            };
            k_view = view(kvp.k_codes, kvp.k_scales, kvfmt.key.coding, kvp.pool_plane);
            v_view = view(kvp.v_codes, kvp.v_scales, kvfmt.value.coding, kvp.pool_plane + 2);
        }
        // The pieces of a shared pass, else the call itself (row 0).
        std::vector<std::pair<Call, int>> parts;
        if (c.pieces.empty()) {
            parts.emplace_back(c, 0);
        } else {
            for (const CallPiece& pc : c.pieces) { parts.emplace_back(piece_call(c, pc), pc.row); }
        }
        int widest = 0;
        for (const auto& [part, row] : parts) { widest = std::max(widest, part.t); }
        // The F16 staging of an rk8v4, rk4v4 or sealed visit (one slot per row of a part), and a
        // full visit's far-field states once a part needs them, for the widest part.
        __half* kv_stage = nullptr;
        if ((quantized && !kvfmt.mxfp8()) || seals) {
            kv_stage = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(widest) * 2 * kvd * 2).data);
        }
        float* far = nullptr;
        // Attention.
        __nv_bfloat16* attn = nullptr;
        Q8Act attn_q;
        if (c.q8) { attn_q = alloc_q8(q_floats, t); }
        if (!c.q8 || seals) {
            attn = static_cast<__nv_bfloat16*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 2).data);
        }
        for (const auto& [part, row] : parts) {
            const int pt = part.t;
            kernels::QueryArgs qa;
            qa.qgr             = qgr + std::int64_t(row) * lp.query_rows;
            qa.stride          = lp.query_rows;
            qa.relative        = relative + std::int64_t(row) * relative_stride;
            qa.relative_stride = relative_stride;
            qa.tokens          = pt;
            qa.heads           = query_heads;
            qa.query_clip      = lp.query_clip;
            qa.relative_clip   = lp.relative_clip;
            qa.qk_clip         = config.qk_clip;
            qa.rel_clip        = config.relative_clip;
            qa.log_scale       = lp.full;
            qa.alpha           = config.log_scale_alpha;
            qa.floor           = float(config.log_scale_floor);
            qa.positions       = part.rows.positions;
            qa.q_out           = q + std::int64_t(row) * q_floats;
            qa.r_out           = r + std::int64_t(row) * query_heads * rel;
            const std::int64_t seq_offset = std::int64_t(part.sequence) * kvp.seq_stride;
            kernels::RingCopyArgs keep;
            keep.kv_heads = kv_heads;
            kernels::KvArgs ka;
            ka.rows        = part.rows;
            ka.kv          = kv + std::int64_t(row) * 2 * kvd;
            ka.kv_stride   = 2 * kvd;
            ka.k_taps      = taps != nullptr ? taps + std::int64_t(row) * tap_columns : nullptr;
            ka.v_taps      = taps != nullptr ? ka.k_taps + kv_heads * kTaps : nullptr;
            ka.taps_stride = tap_columns;
            ka.k_conv      = lp.key_conv;
            ka.v_conv      = lp.value_conv;
            ka.k_history   = site(v, 0);
            ka.v_history   = site(v, kvd);
            ka.keep        = part.keep;
            ka.kv_heads    = kv_heads;
            ka.qk_clip     = config.qk_clip;
            ka.eps         = eps;
            if (quantized && kvfmt.mxfp8()) {
                ka.k_plane = k_view;
                ka.v_plane = v_view;
            } else if (quantized) {
                ka.k_cache     = kv_stage;
                ka.v_cache     = kv_stage + std::size_t(pt) * kvd;
                ka.seq_stride  = 0;
                ka.head_stride = std::int64_t(pt) * kD;
                ka.ring        = 0;
                ka.row_slots   = true;
            } else if (seals) {
                // Row by row, each row's heads in order.
                ka.k_cache     = kv_stage;
                ka.v_cache     = kv_stage + std::size_t(pt) * kvd;
                ka.seq_stride  = 0;
                ka.head_stride = kD;
                ka.slot_stride = kvd;
                ka.ring        = 0;
                ka.row_slots   = true;
            } else if (staging) {
                keep.src_k           = static_cast<const __half*>(kvp.k.p) + seq_offset;
                keep.src_v           = static_cast<const __half*>(kvp.v.p) + seq_offset;
                keep.dst_k           = static_cast<__half*>(staging_k.p);
                keep.dst_v           = static_cast<__half*>(staging_v.p);
                keep.src_head_stride = kvp.head_stride;
                keep.dst_head_stride = stage_stride;
                keep.src_ring        = kvp.ring;
                keep.dst_ring        = prefill_ring;
                keep.begin           = std::max(0, part.first - window);
                keep.end             = part.first;
                kernels::ring_copy(keep, stream);
                ka.k_cache     = static_cast<__half*>(staging_k.p);
                ka.v_cache     = static_cast<__half*>(staging_v.p);
                ka.seq_stride  = 0;
                ka.head_stride = stage_stride;
                ka.ring        = prefill_ring;
            } else {
                ka.k_cache     = static_cast<__half*>(kvp.k.p);
                ka.v_cache     = static_cast<__half*>(kvp.v.p);
                ka.seq_stride  = kvp.seq_stride;
                ka.head_stride = kvp.head_stride;
                ka.ring        = kvp.ring;
            }
            kernels::attention_inputs(qa, ka, stream);
            if (quantized && kvfmt.staged()) {
                kernels::KvStoreArgs stores[2];
                const __half* srcs[2] = {ka.k_cache, ka.v_cache};
                const KvPlaneView* planes[2] = {&k_view, &v_view};
                for (int i = 0; i < 2; ++i) {
                    stores[i].rows            = part.rows;
                    stores[i].src             = srcs[i];
                    stores[i].src_head_stride = std::int64_t(pt) * kD;
                    stores[i].rows_count      = pt;
                    stores[i].heads           = kv_heads;
                    stores[i].dst             = *planes[i];
                }
                kernels::kv_store_pair(stores[0], stores[1], stream);
            }
            if (part.chunk) {
                const auto [begin, end] = kept_history(part);
                kernels::keep_history(ka.kv, 2 * kvd, 2 * kvd, part.rows.positions, begin, end,
                                      site(v, 0), int(part.sequence), stream);
            }
            if (seals) {
                ops::sealed::AttentionTerms terms;
                terms.sinks       = sinks + std::int64_t(row) * query_heads;
                terms.sink_stride = query_heads;
                terms.bias        = {.rows   = qa.r_out,
                                     .table  = lp.distances,
                                     .extent = std::int32_t(config.relative_extent)};
                terms.gate        = {.data   = qgr + std::int64_t(row) * lp.query_rows + q_floats,
                                     .type   = ops::sealed::RowType::Fp32,
                                     .stride = lp.query_rows};
                sealed_attention(kvp, part, vp.store >= 0, qa.q_out, ka.k_cache, ka.v_cache, terms,
                                 attn + std::int64_t(row) * q_floats);
                continue;
            }
            kernels::AttentionArgs aa;
            aa.rows        = part.rows;
            aa.q           = qa.q_out;
            aa.r           = qa.r_out;
            aa.sinks       = sinks + std::int64_t(row) * query_heads;
            aa.sink_stride = query_heads;
            aa.table       = lp.distances;
            aa.extent      = int(lp.full ? config.relative_extent : config.sliding_window);
            aa.k_cache     = ka.k_cache;
            aa.v_cache     = ka.v_cache;
            aa.k_plane     = k_view;
            aa.v_plane     = v_view;
            aa.seq_stride  = ka.seq_stride;
            aa.head_stride = ka.head_stride;
            aa.ring        = ka.ring;
            aa.window      = lp.full ? 0 : window;
            aa.query_heads = query_heads;
            aa.kv_heads    = kv_heads;
            aa.scale       = 1.0f / std::sqrt(float(kD));
            aa.splits      = part.chunk ? 1 : (lp.full ? decode_splits_full : decode_splits_sliding);
            // A prompt chunk far enough into a full visit runs its far field on tensor cores.
            if (part.chunk && lp.full && ka.ring == 0 &&
                part.first > int(config.relative_extent)) {
                if (far == nullptr) {
                    far = static_cast<float*>(workspace->alloc_bytes(
                        kernels::attention_workspace_floats(widest, query_heads, 1) * 4).data);
                }
                aa.far = far;
            }
            if (!part.chunk && lp.full && ka.ring == 0 && part.row_group > 1) {
                // The groups: at most ceil(t / row_group), one more for each further sequence.
                aa.row_group  = part.row_group;
                aa.row_groups = std::min(pt, (pt + part.row_group - 1) / part.row_group +
                                                 std::min(pt, int(options.sequences)) - 1);
            }
            if (!part.chunk && aa.splits > 1) {
                aa.partial = static_cast<float*>(workspace->alloc_bytes(
                    kernels::attention_workspace_floats(pt, query_heads, aa.splits) * 4).data);
            }
            aa.gate        = qgr + std::int64_t(row) * lp.query_rows + q_floats;
            aa.gate_stride = lp.query_rows;
            aa.out         = attn != nullptr ? attn + std::int64_t(row) * q_floats : nullptr;
            aa.out_q       = attn_q.rows;
            kernels::attention(aa, stream);
            // A ring another pass shares takes back only the last pass's window: an earlier
            // pass's rows past position `first + kept - ring` would land in the slots of the
            // window before the chunk, which the next pass still copies in.
            if (staging && part.kept > 0 && vp.store < 0) {
                kernels::RingCopyArgs back = keep;
                std::swap(back.src_head_stride, back.dst_head_stride);
                std::swap(back.src_ring, back.dst_ring);
                back.src_k = static_cast<const __half*>(staging_k.p);
                back.src_v = static_cast<const __half*>(staging_v.p);
                back.dst_k = static_cast<__half*>(kvp.k.p) + seq_offset;
                back.dst_v = static_cast<__half*>(kvp.v.p) + seq_offset;
                back.begin = std::max(0, part.first + part.kept - window);
                back.end   = part.first + part.kept;
                kernels::ring_copy(back, stream);
            }
        }
        if (seals && c.q8) {
            gguf::quantize_vector_activation(attn, q_floats, t, nullptr, attn_q.base, stream);
        }
        auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(c.plane) * 4).data);
        product(lp.output, c.q8 ? attn_q.base : nullptr, attn, t, y, hidden);
        if (options.directions) {
            if (c.pieces.empty()) {
                directions.project(vp.layer, DirectionSite::Attention, y, false, t,
                                   c.rows.sequences, c.rows.sequence, stream);
            } else {
                for (const CallPiece& piece : c.pieces) {
                    directions.project(vp.layer, DirectionSite::Attention,
                                       y + std::size_t(piece.row) * hidden, false, piece.t, nullptr,
                                       piece.sequence, stream);
                }
            }
        }
        // The attention's residual update, then the MoE input's mix.
        if (vp.start) {
            s.blocks.push_back(s.cur);
            s.cur = s.acquire();
        }
        {
            kernels::ResidualArgs ra;
            ra.rows    = c.rows;
            ra.y       = y;
            ra.conv    = lp.output_conv;
            ra.history = site(v, 2 * kvd);
            ra.keep    = c.keep;
            ra.start   = vp.start;
            ra.cur     = s.buffers[s.cur];
            ra.hidden  = hidden;
            ra.mix     = ffn_mix(c, v);
            piece_residual(c, ra, y);
        }
        if (vp.control) {
            control(c, lp, 1, {c.ffn_raw, nullptr, nullptr}, {c.messages + 3 * c.plane, nullptr, nullptr},
                    {3, 0, 0}, {lp.ffn_norm, nullptr, nullptr}, c.ffn_bf16, c.ffn_q, 0, c.ffn_f32);
        }
        // The routed experts, then their residual update and the next visit's mix (or the
        // output's after the last visit).
        kernels::ResidualArgs ra;
        ra.rows    = c.rows;
        ra.conv    = lp.moe_conv;
        ra.history = site(v, 2 * kvd + hidden);
        ra.keep    = c.keep;
        ra.cur     = s.buffers[s.cur];
        ra.hidden  = hidden;
        ra.mix.split = c.split;
        if (v + 1 < visits.size() && guesses(c, v + 1)) { guess(c, v + 1); }
        experts(lp, c, ra);
        // The model's last visit, or the reference coda's.
        const bool last     = v + 1 == main_visits || v + 1 == visits.size();
        const bool cd_end   = options.loop_cd_omega != 0.0F && config.core(vp.layer) &&
                            vp.layer + 1 == config.core_end;
        const bool contrast = cd_end && !cd_logits && vp.pass + 1 == config.num_passes;
        if (contrast) {
            // LoopCD rewrites the states the next mix reads: that mix runs after it.
        } else if (last) {
            ra.mix = output_mix_args(c);
        } else if (fuses_next(v)) {
            ra.mix         = attention_mix(c, v + 1);
            c.inputs_ready = true;
        }
        piece_residual(c, ra, nullptr);
        if (cd_end && vp.pass == options.loop_cd_reference) {
            s.ref_cur = s.cur;
            if (cd_logits) {
                s.ref_blocks = s.blocks;
            } else {
                s.ref_blocks.assign(s.blocks.begin() +
                                        std::ptrdiff_t(s.prelude_blocks.size() + 1),
                                    s.blocks.end());
            }
        }
        if (cd_logits && cd_end && vp.pass + 1 == config.num_passes) {
            // The coda reads no earlier pass: the bank's states make room for the reference's.
            s.bank.clear();
            s.bank_last = -1;
        }
        if (contrast) {
            kernels::LoopContrast lc;
            lc.cur     = s.buffers[s.cur];
            lc.ref_cur = s.buffers[s.ref_cur];
            const std::size_t first = s.prelude_blocks.size() + 1;
            for (std::size_t j = first; j < s.blocks.size(); ++j) {
                lc.blocks[lc.count]     = s.buffers[s.blocks[j]];
                lc.ref_blocks[lc.count] = s.buffers[s.ref_blocks.at(j - first)];
                ++lc.count;
            }
            lc.tokens = t;
            lc.hidden = hidden;
            lc.omega  = options.loop_cd_omega;
            kernels::loop_contrast(lc, stream);
            // The coda's blocks may take the reference's states (stream-ordered after this).
            s.ref_cur = -1;
            s.ref_blocks.clear();
            if (last) { kernels::mix(output_mix_args(c), stream); }
        }
    }

    // A residual update of call c (ra.y the product, else ra's MoE output) and the mix ra carries:
    // in one launch, its prompt chunk's history kept after it; for a shared pass, each piece's
    // update over its own sequence's history, then the mix over every row.
    void piece_residual(const Call& c, kernels::ResidualArgs& ra, const float* y) {
        if (c.pieces.empty()) {
            kernels::residual(ra, stream);
            if (c.chunk) {
                const auto [begin, end] = kept_history(c);
                kernels::keep_products(ra, begin, end, stream);
            }
            return;
        }
        const int k = ra.top_k;
        for (const CallPiece& pc : c.pieces) {
            const Call part          = piece_call(c, pc);
            const std::int64_t at    = std::int64_t(pc.row) * hidden;
            kernels::ResidualArgs pa = ra;
            pa.rows                  = part.rows;
            pa.y                     = y != nullptr ? y + at : nullptr;
            pa.fixed                 = ra.fixed != nullptr ? ra.fixed + at : nullptr;
            pa.moe_rows    = ra.moe_rows != nullptr ? ra.moe_rows + at * k : nullptr;
            pa.moe_weights = ra.moe_weights != nullptr ? ra.moe_weights + std::int64_t(pc.row) * k
                                                       : nullptr;
            pa.cur         = ra.cur + at;
            pa.mix         = kernels::MixArgs{};
            pa.mix.split   = ra.mix.split;
            kernels::residual(pa, stream);
            const auto [begin, end] = kept_history(part);
            kernels::keep_products(pa, begin, end, stream);
        }
        if (ra.mix.query_count > 0) { kernels::mix(ra.mix, stream); }
    }

    // Whether visit v of call c reads its guessed experts ahead.
    [[nodiscard]] bool guesses(const Call& c, std::size_t v) const {
        return c.guess && v > 0 && !visits[v].reference_start && guess_layer[visits[v].layer] != 0;
    }

    // Visit v's router on the MoE input of the visit before (c.ffn_f32, which the main stream does
    // not rewrite before read_ahead(v) waits for this): its guess_budget best experts.
    void guess(Call& c, std::size_t v) {
        const LayerPlan& lp = layers[visits[v].layer];
        const int e         = int(config.num_experts);
        CUDA_CHECK(cudaEventRecord(guess_fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(guess_stream, guess_fork, 0));
        auto* logits = static_cast<float*>(guess_logits.p);
        kernels::gemm_f32(e, 1, hidden, lp.router, c.ffn_f32, logits, nullptr, guess_stream);
        ops::moe_guess_experts(logits, lp.router_bias, 1, e, guess_budget,
                               static_cast<std::int32_t*>(guess_ids.p) + v * guess_budget,
                               guess_stream);
        CUDA_CHECK(cudaEventRecord(guess_done, guess_stream));
        c.guessed = true;
    }

    // Visit v's guessed experts into L2 on the guess stream, beside the main stream's attention;
    // the main stream may then rewrite the MoE input the guess read.
    void read_ahead(Call& c, std::size_t v) {
        const LayerPlan& lp = layers[visits[v].layer];
        const int e         = int(config.num_experts);
        const int width     = int(config.moe_intermediate_size);
        CUDA_CHECK(cudaEventRecord(guess_fork, stream));
        CUDA_CHECK(cudaStreamWaitEvent(guess_stream, guess_fork, 0));
        const auto* const* tables = static_cast<const void* const*>(lp.tables.p);
        ops::ExpertPrefetch pf;
        pf.tables[0]   = tables + 2 * e;
        pf.bytes[0]    = std::int64_t(2 * width) * lp.gate_up_row_bytes;
        pf.tables[1]   = tables + 3 * e;
        pf.bytes[1]    = std::int64_t(hidden) * lp.down_row_bytes;
        pf.projections = 2;
        pf.experts     = e;
        pf.ids         = static_cast<const std::int32_t*>(guess_ids.p) + v * guess_budget;
        pf.count       = guess_budget;
        ops::moe_expert_prefetch(pf, guess_stream);
        CUDA_CHECK(cudaStreamWaitEvent(stream, guess_done, 0));
    }

    // Whether block p's decode calls can miss experts: host or disk experts while the device cache
    // holds fewer slots than this rank's experts of every delivered layer. A cache that holds them
    // all serves calls as resident experts do. Its slots change only between calls, so every rank
    // and step of one call reads the same answer.
    [[nodiscard]] bool experts_can_miss(const LayerPlan& p) const {
        return p.delivery_layer >= 0 && delivery &&
               std::uint64_t(delivery->memory().cache_slots) < delivered_experts;
    }

    // Whether call c runs layer p's routed experts on the vector kernels into the exact fixed-point
    // sum, the cached experts while the missing ones arrive and the CPU's share beside them: a call
    // with q8_1 rows (up to 8 tokens) always, a wider decode call of GGUF experts that can miss
    // (experts_can_miss) when the CPU computes the layer's share (its misses then go to the CPU and
    // the bus, not as the whole layer), or else where the vector kernels are no slower than both
    // products on the matrix kernel (gguf::moe_vector_call_pays). Resident or wholly cached experts
    // take the matrix kernel past 8 tokens: on an A40 the vector kernels' rounds of 16 to 64
    // requests were up to a fifth slower there end to end, against the route table's op
    // measurements.
    [[nodiscard]] bool vector_call(const LayerPlan& p, const Call& c) const {
        if (c.q8) { return true; }
        if (c.chunk || bf16_rows || p.bf16 || p.mxfp8 || c.t <= gguf::kMaxVectorColumns ||
            c.t > CpuExperts::kMaxTokens || !experts_can_miss(p)) {
            return false;
        }
        if (cpu_experts && cpu_experts->supports(std::size_t(p.delivery_layer))) { return true; }
        const std::int64_t pairs   = std::int64_t(c.t) * config.top_k_experts;
        const std::int64_t experts = config.num_experts;
        return gguf::moe_vector_call_pays(p.gate_up_type, p.down_type, hidden,
                                          int(config.moe_intermediate_size), pairs, experts);
    }

    // The routed experts of layer `p` for the call's MoE input; their product lands where the
    // residual update `ra` reads it.
    void experts(const LayerPlan& p, Call& c, kernels::ResidualArgs& ra) {
        const int t = c.t;
        const int e = int(config.num_experts), k = int(config.top_k_experts);
        const int width = int(config.moe_intermediate_size);
        const int pairs = t * k;
        auto* ids        = static_cast<std::int32_t*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* weights    = static_cast<float*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* pair_scale = static_cast<float*>(workspace->alloc_bytes(std::size_t(pairs) * 4).data);
        auto* logits     = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * e * 4).data);
        kernels::gemm_f32(e, t, hidden, p.router, c.ffn_f32, logits, c.product_split, stream);
        kernels::RouteArgs route;
        route.hidden        = hidden;
        route.tokens        = t;
        route.bias          = p.router_bias;
        route.experts       = e;
        route.top_k         = k;
        route.scale         = config.route_scale;
        route.gate_up_scale = p.gate_up_scale;
        route.down_scale    = p.down_scale;
        route.logits        = logits;
        route.ids           = ids;
        route.weights       = weights;
        route.pair_scale    = pair_scale;
        if (delivery && options.expert_route_bias > 0 &&
            (!c.chunk || options.expert_route_bias_prompts)) {
            route.held = delivery->route_bias(std::size_t(p.delivery_layer), options.expert_route_bias);
        }
        // A short call's route kernel also groups its pairs by expert.
        void* routing_space = workspace->alloc_bytes(gguf::moe_routing_bytes(e, pairs)).data;
        const bool sorted = t <= kernels::kSortedRouteRows && e <= kernels::kSortedRouteExperts;
        gguf::MoeRouting routing;
        if (sorted) {
            routing = gguf::moe_sorted_routes(routing_space, pairs, e);
            route.sorted = kernels::RouteSort{const_cast<std::int32_t*>(routing.bounds),
                                              const_cast<std::int32_t*>(routing.sorted),
                                              const_cast<std::int32_t*>(routing.active),
                                              const_cast<std::int32_t*>(routing.active_count),
                                              const_cast<std::int32_t*>(routing.tile_count),
                                              const_cast<std::int32_t*>(routing.tiles),
                                              routing.tile_capacity};
        }
        // The vector route's fixed-point sums start from zero in the route launch.
        const bool vector = vector_call(p, c);
        unsigned long long* fixed = nullptr;
        if (vector && !model.expert_parallel()) {
            fixed = static_cast<unsigned long long*>(
                workspace->alloc_bytes(std::size_t(t) * hidden * 8).data);
            route.zero       = fixed;
            route.zero_count = std::int64_t(t) * hidden;
        }
        kernels::route(route, stream);
        const void* act = c.q8 ? c.ffn_q.base : nullptr;
        if (vector && !c.q8) {
            // A wide vector call quantizes its BF16 rows, which every rank then reads.
            void* own = workspace->alloc_bytes(gguf::vector_activation_bytes(hidden, t)).data;
            gguf::quantize_vector_activation(c.ffn_bf16, hidden, t, nullptr, own, stream);
            act = own;
        }
        if (model.expert_parallel()) {
            experts_parallel(p, c.ffn_bf16, act, ids, weights, pair_scale, t, ra);
            return;
        }
        if (!sorted) { routing = gguf::moe_sort_routes(ids, pairs, e, routing_space, stream); }
        const bool cpu = cpu_experts && t <= CpuExperts::kMaxTokens && vector;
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
        const gguf::MoeTable gate_up{tables + 2 * e, p.gate_up_row_bytes, 2 * width, hidden,
                                     p.gate_up_aligned16, options.nvfp4_a4};
        const gguf::MoeTable down{tables + 3 * e, p.down_row_bytes, hidden, width, p.down_aligned16,
                                  options.nvfp4_a4};
        const int max_active = std::min(pairs, e);
        auto* gu = static_cast<float*>(
            workspace->alloc_bytes(ExpertMatrixScratch::product_bytes(hidden, width, pairs)).data);
        if (vector) {
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
            void* act2 = workspace->alloc_bytes(gguf::vector_activation_bytes(width, pairs)).data;
            gguf::MoeOutput rows;
            rows.f32 = gu;
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            const auto compute = [&](const gguf::MoeRouting& part) {
                gguf::moe_vector_product(p.gate_up_type, gate_up, part, max_active, k, k, act, t,
                                         rows, chunk, stream);
                situ_q8(gu, pairs, pair_scale, act2, stream);
                gguf::moe_vector_product(p.down_type, down, part, max_active, 1, k, act2, pairs,
                                         out, chunk, stream);
            };
            if (call) {
                // Both stages add to the same exact fixed-point sum, each over its experts of the
                // call's sorted routes. The middles of the other stage's pairs come from zero rows
                // and are never read.
                const auto stage = [&](const std::int32_t* set) {
                    gguf::MoeRouting part = routing;
                    part.active_count     = set;
                    part.active           = set + 1;
                    return part;
                };
                CUDA_CHECK(cudaMemsetAsync(gu, 0, std::size_t(pairs) * 2 * width * 4, stream));
                compute(stage(call->cached_experts));
                delivery->await(stream);
                compute(stage(call->missing_experts));
                if (call->cpu != nullptr) {
                    kernels::add_fixed(fixed, call->products, call->cpu, std::int64_t(t) * hidden,
                                       stream);
                }
            } else {
                compute(routing);
            }
            ra.fixed = fixed;
            return;
        }
        auto* middle = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(pairs) * width * 2).data);
        if (delivery) { delivery->await(stream); }
        if (p.bf16 || p.mxfp8) {
            auto* rows = gu;
            dense_experts(p.mxfp8, tables, routing, max_active, c.ffn_bf16, gu, middle, pair_scale,
                          pairs, rows, stream);
            ra.moe_rows    = rows;
            ra.moe_weights = weights;
            ra.top_k       = k;
            combine_rows(c, rows, ra);
            return;
        }
        void* rows_act =
            workspace->alloc_bytes(ExpertMatrixScratch::activation_bytes(hidden, width, pairs)).data;
        gguf::quantize_moe_matrix_activation(
            gguf::moe_matrix_activation(p.gate_up_type, hidden, options.nvfp4_a4), c.ffn_bf16,
            routing, pairs, k, rows_act, stream);
        gguf::moe_matrix_product(p.gate_up_type, gate_up, routing, max_active, pairs, true,
                                 rows_act, gu, stream);
        void* act2 = rows_act;
        situ_matrix(gu, pairs, pair_scale, p.down_type, routing, act2, stream);
        auto* rows = gu;
        gguf::moe_matrix_product(p.down_type, down, routing, max_active, pairs, true, act2, rows,
                                 stream);
        ra.moe_rows    = rows;
        ra.moe_weights = weights;
        ra.top_k       = k;
        combine_rows(c, rows, ra);
    }

    // A prompt chunk's residual update reads each row's MoE output at four lags (the conv's taps
    // lie in the chunk): the rows' weighted pair sums, formed once in place, bit for bit as the
    // update would form them. A decode call's earlier taps come from the history ring.
    void combine_rows(const Call& c, float* rows, kernels::ResidualArgs& ra) {
        if (!c.rows.chunk) { return; }
        kernels::combine_moe_rows(rows, ra.moe_weights, ra.top_k, hidden, c.t, stream);
        ra.moe_combined = true;
    }

    // The head of `rows` final-normed BF16 rows x into columns [0, rows) of `out` ([V] columns).
    void head_logits(const __nv_bfloat16* rows_x, int rows, __nv_bfloat16* out) {
        for (int at = 0; at < rows; at += kHeadRows) {
            const int n = std::min(kHeadRows, rows - at);
            auto scope  = workspace->scope();
            Tensor x(const_cast<__nv_bfloat16*>(rows_x) + std::int64_t(at) * hidden, DType::BF16,
                     {hidden, n});
            const int stride = head_tiles.n;
            auto* plane = static_cast<float*>(workspace->alloc_bytes(std::size_t(n) * stride * 4).data);
            project_f32(x, head_tiles, plane, stride);
            kernels::softcap_bf16(plane, stride, out + std::int64_t(at) * vocab, vocab, vocab, n,
                                  config.logit_softcap, stream);
        }
    }

    // The head of the last `rows` of t <= kMaxVectorColumns final-normed q8_1 rows into columns
    // [0, rows) of `out`.
    void head_logits_q8(const Q8Act& x, int t, int rows, __nv_bfloat16* out) {
        const float cap = config.logit_softcap;
        if (divided_head) {
            std::vector<cudaStream_t> streams{stream};
            for (std::size_t r = 1; r < expert_peers.size(); ++r) {
                streams.push_back(expert_peers[r].stream);
            }
            divided_head->project(
                x.base, gguf::vector_activation_bytes(hidden, t), rows, out, streams,
                [&](std::size_t, const void* input, const Weight& piece, int, float* plane,
                    __nv_bfloat16* out, cudaStream_t on) {
                    gguf::VectorOutput o;
                    o.f32           = plane;
                    o.column_stride = piece.n;
                    gguf::vector_product(ops::detail::gguf_type(piece.qtype), piece.qdata,
                                         row_bytes(piece), piece.n, piece.k, input, t, o, on);
                    kernels::softcap_bf16(plane + std::int64_t(t - rows) * piece.n, out,
                                          std::int64_t(rows) * piece.n, cap, on);
                });
            return;
        }
        auto scope  = workspace->scope();
        auto* plane = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * vocab * 4).data);
        vector_f32(x.base, head, t, plane, vocab);
        kernels::softcap_bf16(plane + std::int64_t(t - rows) * vocab, out,
                              std::int64_t(rows) * vocab, cap, stream);
    }

    // The head of call c's logit columns [at, at + n) of `rows`, its last `rows` final rows, into
    // columns [0, n) of `out`. A q8_1 call's rows (at most kMaxVectorColumns) are one part.
    void final_head(const Call& c, int rows, int at, int n, __nv_bfloat16* out) {
        static_assert(gguf::kMaxVectorColumns <= kHeadRows);
        if (c.q8) {
            head_logits_q8(c.ffn_q, c.t, rows, out);
        } else {
            head_logits(c.ffn_bf16 + std::int64_t(c.t - rows + at) * hidden, n, out);
        }
    }

    // The head of the last call's last `rows` final rows into logits_bf16 columns [0, rows); with
    // LoopCD-Logits the reference coda of every call, and the combination.
    void finish_logits(std::span<Call> calls, int rows) {
        const Call& last = calls.back();
        if (rows > 0) { final_head(last, rows, 0, rows, logits_out()); }
        if (!cd_logits) { return; }
        reference_coda(calls);
        combine_reference(rows, [&](__nv_bfloat16* out, int at, int n) {
            final_head(last, rows, at, n, out);
        });
    }

    [[nodiscard]] __nv_bfloat16* logits_out() const {
        return static_cast<__nv_bfloat16*>(logits_bf16.p);
    }

    // ---- LoopCD-Logits ----------------------------------------------------------------------------

    // The reference coda of `calls`, after their visits and the head: each coda layer once more,
    // from the states the reference pass's core left, over every row, whose keys, values and
    // histories its visits keep (a call without logits too); their read-ahead then joins.
    void reference_coda(std::span<Call> calls) {
        for (std::size_t v = main_visits; v < visits.size(); ++v) {
            for (Call& c : calls) { visit(c, v); }
        }
        for (Call& c : calls) { join_guesses(c); }
    }

    // LoopCD-Logits on logits_bf16 columns [0, columns): `head(out, at, n)` writes the reference
    // coda's head of columns [at, at + n) into columns [0, n) of `out`, kHeadRows at a time, and
    // each part combines with the model's.
    template <typename Head>
    void combine_reference(int columns, Head&& head) {
        auto* reference = static_cast<__nv_bfloat16*>(cd_reference_logits.p);
        const ops::LoopLaneOmega lanes{Tensor(cd_lane_omega.p, DType::FP32, {1}),
                                       Tensor(cd_lane_rows.p, DType::I32, {1}), kHeadRows};
        for (int at = 0; at < columns; at += kHeadRows) {
            const int n = std::min(kHeadRows, columns - at);
            head(reference, at, n);
            Tensor z(logits_out() + std::int64_t(at) * vocab, DType::BF16, {vocab, n});
            const Tensor r(reference, DType::BF16, {vocab, n});
            ops::loop_cd_logits(z, r, lanes, options.loop_cd_mode == LoopCdMode::Adaptive,
                                std::min(vocab, sample_domain()), *workspace, stream);
        }
    }

    // A call's last read-ahead joins the main stream (a captured graph ends joined).
    void join_guesses(const Call& c) {
        if (!c.guessed) { return; }
        CUDA_CHECK(cudaEventRecord(guess_done, guess_stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, guess_done, 0));
    }

    // ---- Prompt chunks ---------------------------------------------------------------------------

    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const std::uint32_t> branches = {},
                 std::uint32_t shared = 0, std::span<const ImageRows> images = {},
                 std::uint32_t state_at = 0) {
        const int t = int(tokens.size());
        if (std::uint32_t(t) > options.prefill_chunk && branches.empty() && images.empty()) {
            forward_span(sequence, tokens, logit_rows);
            return;
        }
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("inkling2 forward: invalid call");
        }
        const bool branching = !branches.empty();
        if (branching && (logit_rows != branches.size() || shared >= std::uint32_t(t) ||
                          std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                              std::uint64_t(t) - shared ||
                          std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("inkling2 forward_branches: invalid branches");
        }
        if (!images.empty() && branching) {
            throw std::invalid_argument("inkling2 forward_branches: images in a branch pass");
        }
        check_images(images, t);
        const std::uint32_t first = positions[sequence];
        if (first + std::uint32_t(t) > options.max_context) {
            throw std::invalid_argument("inkling2 forward: context capacity exceeded");
        }
        back(sequence, first + std::uint32_t(t));
        std::vector<std::int32_t> pos(t), starts;
        for (int i = 0; i < t; ++i) { pos[i] = std::int32_t(first) + i; }
        if (branching) {
            starts.resize(t);
            for (std::size_t b = 0, row = shared; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + shared + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        stage(tokens, pos, {}, starts);
        workspace->reset();
        auto scope = workspace->scope();
        Call c;
        c.t        = t;
        // A branch pass gathers its branches' last rows from the BF16 final rows.
        c.q8       = t <= gguf::kMaxVectorColumns && !branching && !bf16_rows;
        c.chunk    = true;
        c.sequence = sequence;
        c.first    = int(first);
        c.kept     = branching ? int(shared) : t;
        c.rows.positions = static_cast<const std::int32_t*>(d_positions.p);
        c.rows.sequence  = int(sequence);
        c.rows.tokens    = t;
        c.rows.chunk     = true;
        c.rows.first     = int(first);
        c.rows.shared    = int(shared);
        c.rows.starts    = branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        c.branches       = branches;
        // The drafter's taps of the rows the sequence keeps that lie within its window before
        // `state_at` (or the end of the kept rows): earlier positions leave the ring before any
        // checkpoint or draft reads them.
        const std::int64_t tap_end =
            state_at == 0 ? std::int64_t(first) + c.kept : std::int64_t(state_at);
        const int tap_first =
            !spine
                ? c.kept
                : int(std::clamp<std::int64_t>(
                      tap_end - std::int64_t(spine->window()) - std::int64_t(first), 0, c.kept));
        const int tap_rows = c.kept - tap_first;
        c.plane = std::int64_t(t) * hidden;
        c.spark_rows = c.kept;
        run_with_taps(c, images, tap_first, tap_rows);
        if (tap_rows > 0) {
            spine->commit(spine->lane(sequence), first + std::uint32_t(tap_first), 0,
                          std::uint32_t(tap_rows), stream);
        }
        if (branching) {
            // Each branch's last row to the front, in branch order.
            auto* rows        = c.ffn_bf16;
            const auto gather = [&] {
                std::size_t row = shared;
                for (std::size_t b = 0; b < branches.size(); ++b) {
                    row += branches[b];
                    if (row - 1 == b) { continue; }
                    CUDA_CHECK(cudaMemcpyAsync(
                        rows + std::int64_t(b) * hidden, rows + std::int64_t(row - 1) * hidden,
                        std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, stream));
                }
            };
            gather();
            head_logits(rows, int(logit_rows), logits_out());
            if (cd_logits) {
                reference_coda({&c, 1});
                gather();
                combine_reference(int(logit_rows), [&](__nv_bfloat16* out, int at, int n) {
                    head_logits(rows + std::int64_t(at) * hidden, n, out);
                });
            }
            positions[sequence]  = first + shared;
            ring_floor[sequence] = first + shared;
            return;
        }
        finish_logits({&c, 1}, int(logit_rows));
        positions[sequence]  = first + std::uint32_t(t);
        ring_floor[sequence] = first + std::uint32_t(t);
    }

    // A prompt span of several chunks, visit by visit (prompt_step()): every chunk passes a visit
    // before any passes the next, so the visit's wide expert calls bring the experts the cache
    // lacks into one layer bank for every chunk of the span while the delivery fetches the next
    // visit's. Each chunk is a call of its own whose buffers (states, inputs, taps) live across
    // the span's visits, in memory borrowed from an elastic expert cache (borrow_span) or else in
    // the workspace. A chunk's visits read and write only its call and its sequence's caches,
    // rings and histories, which each visit has advanced through the chunks before it, so a span
    // computes the bits its chunks would one after another; the logit rows are the last chunk's.
    void forward_span(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, const ScoreRows& score = {}) {
        const int n = int(tokens.size());
        const int c = int(score.chunk(options.prefill_chunk, kMaxLogitRows));
        const int last_t = n - (n - 1) / c * c;
        if (sequence >= options.sequences || std::uint32_t(n) > span_tokens ||
            logit_rows > std::min<std::uint32_t>(std::uint32_t(last_t), kMaxLogitRows)) {
            throw std::invalid_argument("inkling2 forward: invalid prompt span");
        }
        const std::uint32_t start = positions[sequence];
        if (start + std::uint32_t(n) > options.max_context) {
            throw std::invalid_argument("inkling2 forward: context capacity exceeded");
        }
        back(sequence, start + std::uint32_t(n));
        DeviceBuffer borrowed;
        if (span_borrow) {
            borrowed = borrow_span(std::uint32_t(n));
            if (!borrowed.p) {
                // The cache cannot lend the span's buffers now: its chunks one after another,
                // which compute the same bits.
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
        std::vector<std::int32_t> pos(n);
        for (int i = 0; i < n; ++i) { pos[i] = std::int32_t(start) + i; }
        stage(tokens, pos, {});
        workspace->reset();
        auto scope        = workspace->scope();
        std::size_t taken = 0;
        const auto take   = [&](std::size_t bytes) -> void* {
            if (!borrowed.p) { return workspace->alloc_bytes(bytes).data; }
            void* at = static_cast<std::byte*>(borrowed.p) + taken;
            taken += round_up(bytes, kAlign);
            return at;
        };
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        const auto* d_ids = static_cast<const std::int32_t*>(d_tokens.p);
        std::vector<Call> calls(std::size_t((n + c - 1) / c));
        for (std::size_t k = 0; k < calls.size(); ++k) {
            const int row    = int(k) * c;
            Call& call       = calls[k];
            call.t           = std::min(c, n - row);
            call.q8          = call.t <= gguf::kMaxVectorColumns && !bf16_rows;
            call.chunk       = true;
            call.sequence    = sequence;
            call.first       = int(start) + row;
            call.kept        = call.t;
            call.rows.positions = d_pos + row;
            call.rows.sequence  = int(sequence);
            call.rows.tokens    = call.t;
            call.rows.chunk     = true;
            call.rows.first     = call.first;
            call.plane          = std::int64_t(call.t) * hidden;
            call.spark_rows     = call.t;
            place_call(call, take);
            embed(call, {}, d_ids + row);
        }
        for (std::size_t v = 0; v < main_visits; ++v) {
            for (Call& call : calls) {
                visit(call, v);
                if (spark && spark->tap_after[v] >= 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        call.spark_taps + std::int64_t(spark->tap_after[v]) * call.plane,
                        call.states.buffers[call.states.cur], std::size_t(call.plane) * 4,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (spark) {
            for (Call& call : calls) { spark_inject(call); }
        }
        finish_logits(calls, int(logit_rows));
        for (std::size_t k = 0; k < calls.size(); ++k) {
            const Call& call     = calls[k];
            const std::size_t at = k * std::size_t(c);
            if (!score.before(at + std::size_t(call.t))) { continue; }
            final_head(call, call.t, 0, call.t, logits_out());
            score.hand(at, row_logits(std::size_t(call.t)));
        }
        give_back(borrowed);
        positions[sequence]  = start + std::uint32_t(n);
        ring_floor[sequence] = start + std::uint32_t(n);
    }

    // Executor::score.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        const ScoreRows rows{.take = &take, .first = first_row};
        // LoopCD-Logits combines the logits of a call's rows while they are all at hand, so its
        // calls keep to one head call's rows.
        const bool spans       = span_tokens != 0 && !cd_logits;
        const std::size_t step = spans ? span_tokens : tokens.size();
        for (std::size_t at = 0; at < tokens.size(); at += step) {
            const auto part = tokens.subspan(at, std::min(step, tokens.size() - at));
            if (spans) {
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

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("inkling2 forward_pieces: invalid call");
        }
        std::vector<CallPiece> pieces;
        std::vector<std::int32_t> tokens, pos;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("inkling2 forward_pieces: invalid piece");
            }
            seen[piece.sequence] = 1;
            const std::uint32_t first = positions[piece.sequence];
            if (first + piece.tokens.size() > options.max_context) {
                throw std::invalid_argument("inkling2 forward: context capacity exceeded");
            }
            pieces.push_back(CallPiece{.sequence = piece.sequence,
                                       .row      = int(tokens.size()),
                                       .t        = int(piece.tokens.size()),
                                       .first    = int(first)});
            tokens.insert(tokens.end(), piece.tokens.begin(), piece.tokens.end());
            for (std::size_t i = 0; i < piece.tokens.size(); ++i) {
                pos.push_back(std::int32_t(first + i));
            }
        }
        if (tokens.size() > options.prefill_chunk) {
            throw std::invalid_argument("inkling2 forward_pieces: more tokens than a prompt chunk");
        }
        for (const CallPiece& pc : pieces) {
            back(pc.sequence, std::uint32_t(pc.first + pc.t));
        }
        const int t = int(tokens.size());
        stage(tokens, pos, {});
        workspace->reset();
        auto scope = workspace->scope();
        Call c;
        c.t        = t;
        c.q8       = false; // a piece's rows gather from the BF16 final rows
        c.chunk    = true;
        c.sequence = pieces.front().sequence;
        c.first    = pieces.front().first;
        c.kept     = t;
        c.rows.positions = static_cast<const std::int32_t*>(d_positions.p);
        c.rows.sequence  = int(c.sequence);
        c.rows.tokens    = t;
        c.rows.chunk     = true;
        c.rows.first     = c.first;
        c.plane          = std::int64_t(t) * hidden;
        c.spark_rows     = t;
        c.pieces         = pieces;
        // The drafter's taps of each piece's rows within its window: one run of rows from the
        // first piece's first tap on, each piece's part committed to its lane.
        const auto tap_from = [&](const CallPiece& pc) {
            return !spine ? pc.t
                          : int(std::clamp<std::int64_t>(
                                std::int64_t(pc.t) - std::int64_t(spine->window()), 0, pc.t));
        };
        const int tap_first = spine ? pieces.front().row + tap_from(pieces.front()) : t;
        run_with_taps(c, {}, tap_first, t - tap_first);
        for (const CallPiece& pc : pieces) {
            const int from = tap_from(pc);
            if (spine && from < pc.t) {
                spine->commit(spine->lane(pc.sequence), std::uint32_t(pc.first + from),
                              std::uint32_t(pc.row + from - tap_first), std::uint32_t(pc.t - from),
                              stream);
            }
        }
        // Each logit piece's last row to the front, in piece order; a piece's last row lies at or
        // past its index, so no copy overwrites a later one's source.
        auto* rows        = c.ffn_bf16;
        const auto gather = [&] {
            int column = 0;
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                if (!in[i].logits) { continue; }
                const int row = pieces[i].row + pieces[i].t - 1;
                if (row != column) {
                    CUDA_CHECK(cudaMemcpyAsync(rows + std::int64_t(column) * hidden,
                                               rows + std::int64_t(row) * hidden,
                                               std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                               stream));
                }
                ++column;
            }
            return column;
        };
        const int columns = gather();
        if (columns > 0) { head_logits(rows, columns, logits_out()); }
        if (cd_logits) {
            reference_coda({&c, 1});
            if (columns > 0) {
                gather();
                combine_reference(columns, [&](__nv_bfloat16* out, int at, int n) {
                    head_logits(rows + std::int64_t(at) * hidden, n, out);
                });
            }
        }
        for (const CallPiece& pc : pieces) {
            positions[pc.sequence]  = std::uint32_t(pc.first + pc.t);
            ring_floor[pc.sequence] = std::uint32_t(pc.first + pc.t);
        }
    }

    // run() with the DSpine drafter's taps of rows [tap_first, tap_first + tap_rows): each
    // visit's output state.
    // The buffers call c (its t, q8 and plane set) keeps across its visits, from `take`, which
    // hands out `bytes` at a time.
    template <typename Take>
    void place_call(Call& c, Take&& take) const {
        const int t = c.t;
        for (int i = 0; i < kPool; ++i) {
            c.states.buffers[i] = static_cast<float*>(take(std::size_t(c.plane) * 4));
        }
        if (c.q8) {
            c.in_q_stride = q8_bytes(hidden, t);
            c.in_q        = q8_view(take(3 * q8_bytes(hidden, t)), hidden, t);
            c.ffn_q       = q8_view(take(q8_bytes(hidden, t)), hidden, t);
            if (attention_bf16) {
                c.in_bf16 = static_cast<__nv_bfloat16*>(take(std::size_t(3) * c.plane * 2));
            }
        } else {
            c.in_bf16  = static_cast<__nv_bfloat16*>(take(std::size_t(3) * c.plane * 2));
            c.ffn_bf16 = static_cast<__nv_bfloat16*>(take(std::size_t(c.plane) * 2));
        }
        c.in_f32   = static_cast<float*>(take(std::size_t(3) * c.plane * 4));
        c.raw      = static_cast<float*>(take(std::size_t(3) * c.plane * 4));
        c.messages = static_cast<float*>(take(std::size_t(4) * c.plane * 4));
        c.ffn_f32  = static_cast<float*>(take(std::size_t(c.plane) * 4));
        c.ffn_raw  = static_cast<float*>(take(std::size_t(c.plane) * 4));
        if (spark) {
            c.spark_taps = static_cast<float*>(take(std::size_t(spark->taps - 1) * c.plane * 4));
        }
        if (t <= kernels::kSplitRows) {
            c.split = static_cast<float*>(take(kernels::mix_split_floats(t, hidden) * 4));
        }
    }

    void run_with_taps(Call& c, std::span<const ImageRows> images, int tap_first, int tap_rows) {
        place_call(c, [&](std::size_t bytes) { return workspace->alloc_bytes(bytes).data; });
        embed(c, images);
        c.guess = guess_budget > 0 && c.t == 1 && !c.chunk && c.q8;
        const bool ahead_call = ahead != nullptr && !c.chunk && c.q8;
        for (std::size_t v = 0; v < main_visits; ++v) {
            if (ahead_call) { read_weights_ahead(v, c.t, c.guess); }
            visit(c, v);
            if (spine) {
                store_tap(spine_tap_after[v], c.states.buffers[c.states.cur], tap_first, tap_rows);
            }
            if (spark && spark->tap_after[v] >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(c.spark_taps + std::int64_t(spark->tap_after[v]) * c.plane,
                                           c.states.buffers[c.states.cur],
                                           std::size_t(c.plane) * 4, cudaMemcpyDeviceToDevice,
                                           stream));
            }
        }
        join_guesses(c);
        if (ahead_call) { ahead->join(stream); }
        if (spark && c.pieces.empty()) {
            spark_inject(c);
        } else if (spark) {
            for (const CallPiece& pc : c.pieces) { spark_inject(piece_call(c, pc)); }
        }
        if (spine) { store_tap(spine_final_tap, c.ffn_f32, tap_first, tap_rows); }
    }

    // ---- Decode ----------------------------------------------------------------------------------

    // One token per row; tokens, positions and sequences already staged on the device. With
    // `keep` (a decode step) each row's drafter taps go into its sequence's lane; a verification
    // keeps them for commit(). Both keep every row's convolution history (positions a later call
    // rewrites when commit() keeps fewer).
    // With `one` the rows are one sequence's, which a sealed visit reads in one pass over its
    // pages.
    void decode_body(int b, bool keep, int row_group = 1, bool one = false) {
        workspace->reset();
        auto scope = workspace->scope();
        Call c;
        c.t              = b;
        c.row_group      = row_group;
        c.one            = one;
        // Up to kMaxVectorColumns rows take the vector kernels' q8_1 rows, a decode step of more
        // (up to ops::kMaximumDecodeRows) a prompt chunk's BF16 rows and matrix kernels.
        c.q8             = !bf16_rows && b <= gguf::kMaxVectorColumns;
        c.keep           = true;
        c.rows.positions = static_cast<const std::int32_t*>(d_positions.p);
        c.rows.sequences = static_cast<const std::int32_t*>(d_sequences.p);
        c.rows.tokens    = b;
        c.plane          = std::int64_t(b) * hidden;
        c.spark_rows     = b;
        run_with_taps(c, {}, 0, spine ? b : 0);
        finish_logits({&c, 1}, b);
        if (spine && keep) {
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

    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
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
            throw std::invalid_argument("inkling2 decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + i, sequences[i]) != 0) {
                throw std::invalid_argument("inkling2 decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("inkling2 decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1); }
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

    // ---- Speculative rounds ----------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}) {
        const int n = int(sequences.size());
        if (verify_drafts == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("inkling2 verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("inkling2 verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > gguf::kMaxVectorColumns) {
            throw std::invalid_argument("inkling2 verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("inkling2 verify: invalid sequence");
            }
            if (positions[s] + row_widths[j] > options.max_context) {
                throw std::invalid_argument("inkling2 verify: context capacity exceeded");
            }
            for (std::uint32_t i = 0; i < row_widths[j]; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        for (int j = 0; j < n; ++j) { back(sequences[j], positions[sequences[j]] + row_widths[j]); }
        stage(tokens, pos, seq);
        // A full visit's attention reads each key tile once for up to four rows of a sequence.
        const bool one = n == 1;
        run_graph((one || !kvfmt.sealed() ? 16 : 32) + std::uint32_t(rows),
                  [&] { decode_body(rows, false, std::min(rows, kernels::kMaxRowGroup), one); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("inkling2 commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("inkling2 commit: invalid row");
            }
        }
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
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> configs = {},
               std::span<const std::int32_t> lengths       = {}) {
        if ((!configs.empty() || !lengths.empty()) &&
            (configs.size() != sequences.size() || lengths.size() != sequences.size())) {
            throw std::invalid_argument("inkling2 draft: invalid samplers");
        }
        if (spark) {
            if (anchors.size() != sequences.size() || drafts.size() != sequences.size() * k ||
                confidence.size() != drafts.size()) {
                throw std::invalid_argument("inkling2 draft: invalid call");
            }
            for (std::size_t j = 0; j < sequences.size(); ++j) {
                spark_draft(sequences[j], anchors[j], drafts.subspan(j * k, k),
                            confidence.subspan(j * k, k), configs.empty() ? nullptr : &configs[j],
                            lengths.empty() ? 0 : lengths[j]);
            }
            return;
        }
        if (!spine) { throw std::logic_error("inkling2: an executor without a drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("inkling2 draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        // A Gumbel row's DFlash2 drafts are the drafter's own draws under the target's keys there.
        const bool gumbel = std::any_of(
            configs.begin(), configs.end(),
            [](const ops::SamplingConfig& c) { return c.draw == ops::kSampleDrawGumbel; });
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream,
                     gumbel ? configs : std::span<const ops::SamplingConfig>{});
    }

    void warm_up() {
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16), 2);
        forward(0, prompt, 1);
        if (spine) {
            const std::uint32_t s     = 0;
            const std::int32_t anchor = 2;
            for (std::uint32_t k = 1; k <= options.draft_tokens; ++k) {
                std::vector<std::int32_t> drafts(k);
                std::vector<float> confidence(k);
                draft({&s, 1}, {&anchor, 1}, k, drafts, confidence);
            }
        }
        if (spark) {
            // The round's graph: its first run loads the kernels, the second captures it.
            std::vector<std::int32_t> drafts(options.draft_tokens);
            std::vector<float> confidence(options.draft_tokens);
            for (int pass = 0; pass < 2; ++pass) { spark_draft(0, 2, drafts, confidence); }
            if (options.sampled_drafts) {
                ops::SamplingConfig sampler;
                sampler.temperature = 1.0F;
                for (int pass = 0; pass < 2; ++pass) {
                    spark_draft(0, 2, drafts, confidence, &sampler, 1);
                }
            }
        }
        positions[0] = 0;
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> tokens;
        const auto warm_lanes = paged ? std::min(options.sequences, pool_pages) : options.sequences;
        for (std::uint32_t b = 1; b <= std::min<std::uint32_t>(warm_lanes, 8); ++b) {
            sequences.push_back(b - 1);
            tokens.push_back(2);
            for (int pass = 0; pass < 2; ++pass) {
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
        if (delivery) {
            delivery->drain();
            delivery->prime(options.expert_profile ? &*options.expert_profile : nullptr);
            std::lock_guard lock(expert_stats_mutex);
            expert_startup_stats = delivery->stats();
        }
    }

    // ---- Checkpoints and images ------------------------------------------------------------------

    // What a visit holds of one sequence beside rows by position, (start, bytes) of K and V: a
    // sliding visit's rings or a sealed full visit's edge store; nothing for another full visit.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const VisitPlan& p,
                                                                    std::uint32_t sequence) const {
        if (p.full && p.edges.p == nullptr) { return {}; }
        if (p.full) {
            const std::size_t bytes = models::SealedSequences::edge_bytes(geometry()) / 2;
            auto* edges             = static_cast<std::uint8_t*>(p.edges.p) + 2 * bytes * sequence;
            return {{edges, bytes}, {edges + bytes, bytes}};
        }
        const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
        return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
    }

    [[nodiscard]] std::size_t sequence_history_bytes() const {
        return visits.size() * kR * std::size_t(slot_floats) * 4;
    }

    // Every cache a sequence's state holds: the visits' own (not those another visit's stand
    // for), then the DSpark drafter's layers'.
    [[nodiscard]] std::vector<const VisitPlan*> cache_plans() const {
        std::vector<const VisitPlan*> out;
        for (const VisitPlan& p : visits) {
            if (p.store < 0) { out.push_back(&p); }
        }
        if (spark) {
            for (const SparkLayer& l : spark->layers) { out.push_back(&l.cache); }
        }
        return out;
    }

    // One sequence's ring of the recurrent head's contexts.
    [[nodiscard]] std::size_t spark_context_bytes() const {
        return std::size_t(kR) * hidden * 4;
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) { throw std::logic_error("inkling2: an executor without checkpoints"); }
        if (spine) {
            const std::uint32_t live = spine->lane(sequence), kept = spine->lane(sequence, 1);
            spine->copy_lane(save ? live : kept, save ? kept : live, stream);
        }
        for (const VisitPlan* p : cache_plans()) {
            const auto rings = ring_buffers(*p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                auto* kept = static_cast<std::uint8_t*>(p->checkpoint[i].p) + sequence * rings[i].second;
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first,
                                           save ? rings[i].first : kept, rings[i].second,
                                           cudaMemcpyDeviceToDevice, stream));
            }
        }
        if (spark) {
            const std::size_t ring_bytes = spark_context_bytes();
            auto* live = static_cast<std::uint8_t*>(spark->contexts.p) + sequence * ring_bytes;
            auto* kept = static_cast<std::uint8_t*>(spark->contexts_kept.p) + sequence * ring_bytes;
            CUDA_CHECK(cudaMemcpyAsync(save ? kept : live, save ? live : kept, ring_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
        }
        const std::size_t bytes = sequence_history_bytes();
        auto* live = static_cast<std::uint8_t*>(history.p) + sequence * bytes;
        auto* kept = static_cast<std::uint8_t*>(history_kept.p) + sequence * bytes;
        CUDA_CHECK(cudaMemcpyAsync(save ? kept : live, save ? live : kept, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    // The blocks an image at `position` starts with.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    // The full-attention visits' rows of `tokens` positions.
    [[nodiscard]] std::uint64_t full_bytes(std::uint32_t tokens) const {
        std::uint64_t bytes = 0;
        for (const VisitPlan* p : cache_plans()) {
            if (p->pool_plane >= 0) {
                bytes += std::uint64_t(tokens) * full_position_bytes();
            } else if (p->full) {
                for (const KvArea* area : full_areas(*p)) {
                    bytes += std::uint64_t(area->rows) * tokens * area->position_bytes;
                }
            }
        }
        return bytes;
    }

    [[nodiscard]] std::uint64_t image_bytes(std::uint32_t position) const {
        std::uint64_t bytes = sequence_history_bytes() + full_bytes(position);
        for (const VisitPlan* p : cache_plans()) {
            for (const auto& r : ring_buffers(*p, 0)) { bytes += r.second; }
        }
        if (spark) { bytes += spark_context_bytes(); }
        return bytes + (spine ? spine->image_bytes(position) : 0);
    }

    void copy_image(std::uint32_t sequence, std::uint32_t position, std::span<std::byte* const> pages,
                    std::size_t page_bytes, bool save, bool checkpoint,
                    std::size_t first_page = 0) {
        if (page_bytes == 0 || pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("inkling2 image: pages do not hold the image");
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
        // Each head's positions [begin, end) of a full-attention visit, or every head's of its
        // sealed pages.
        const auto full = [&](const VisitPlan& p, std::size_t begin, std::size_t end) {
            if (p.pool_plane >= 0) {
                // Keep the dense image's plane, head, token order, including a partial
                // last page. A stored prefix is independent of the physical page IDs.
                for (int plane = 0; plane < (kvfmt.sealed() ? 2 : 4); ++plane) {
                    const auto coding = plane < 2 ? kvfmt.key.coding : kvfmt.value.coding;
                    const auto row    = kvfmt.sealed()
                                            ? sealed.position_bytes(plane == 1)
                                            : std::size_t(plane % 2 ? kv_scale_bytes(coding)
                                                                    : kv_code_bytes(coding));
                    for (int h = 0; h < (kvfmt.sealed() ? 1 : kv_heads); ++h) {
                        for (auto pos = begin; pos < end;) {
                            const auto page = owned_leases[sequence].at(pos / page_tokens).handle();
                            const auto range = pool->plane_page_range(p.pool_plane + plane, page);
                            auto* ptr = static_cast<std::uint8_t*>(const_cast<void*>(range.base));
                            const auto n = std::min(end - pos, page_tokens - pos % page_tokens);
                            copy(ptr + (h * page_tokens + pos % page_tokens) * row, n * row);
                            pos += n;
                        }
                    }
                }
                return;
            }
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
            for (const VisitPlan* p : cache_plans()) {
                if (p->full) { full(*p, begin, begin + kImageBlockTokens); }
            }
        }
        for (const VisitPlan* p : cache_plans()) {
            if (p->full) { full(*p, whole, position); }
            const auto rings = ring_buffers(*p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                std::uint8_t* device =
                    checkpoint ? static_cast<std::uint8_t*>(p->checkpoint[i].p) + sequence * rings[i].second
                               : rings[i].first;
                copy(device, rings[i].second);
            }
        }
        if (spark) {
            const std::size_t ring_bytes = spark_context_bytes();
            copy(static_cast<std::uint8_t*>(checkpoint ? spark->contexts_kept.p : spark->contexts.p) +
                     sequence * ring_bytes,
                 ring_bytes);
        }
        const std::size_t bytes = sequence_history_bytes();
        copy(static_cast<std::uint8_t*>(checkpoint ? history_kept.p : history.p) + sequence * bytes,
             bytes);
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
            throw std::invalid_argument("inkling2 load_image: invalid image");
        }
        back(sequence, image.position);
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

    // A position's state lies in the rings while the sequence has written fewer positions past it
    // than the sliding rings hold beyond the window and a round's drafts, and than the histories
    // hold beyond the convolutions' three earlier inputs and a round's drafts; and, in a sealed
    // cache, than its edge store holds.
    [[nodiscard]] std::int64_t rewind_slack() const {
        const std::int64_t drafts = std::int64_t(verify_drafts);
        const std::int64_t slack  = std::min<std::int64_t>(std::int64_t(ring) - window - drafts,
                                                           kR - (kTaps - 1) - drafts);
        return kvfmt.sealed() ? std::min<std::int64_t>(
                                    slack, models::SealedSequences::rewind_reach(verify_drafts))
                              : slack;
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

void Executor::set_lora(unsigned slot, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    lora_keys_.at(slot) = key;
    if (!impl_->options.directions) { return; }
    impl_->directions.set(slot, scales, impl_->stream);
}


const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    return ExecutorMemory{.kv_bytes        = impl_->kv_bytes,
                          .kv_backed_bytes = impl_->kv_backed.load(std::memory_order_relaxed),
                          .kv_grows        = impl_->growing,
                          .kv_pages        = impl_->pool_pages,
                          .kv_peak_bytes   = impl_->kv_peak.load(std::memory_order_relaxed),
                          .history_bytes   = impl_->history_bytes,
                          .workspace_bytes = impl_->workspace_bytes,
                          .vision_encode_bytes = impl_->tower ? impl_->tower->workspace_bytes() : 0,
                          .vision_owned_bytes  = impl_->vision_owned_bytes(),
                          .drafter_bytes       = impl_->spine   ? impl_->spine->device_bytes()
                                                 : impl_->spark ? impl_->spark->bytes
                                                                : 0,
                          .experts =
                              impl_->delivery ? impl_->delivery->memory() : ExpertDeliveryMemory{}};
}

bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->reserve_pages_impl(sequence, tokens);
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    auto& pages = impl_->owned_leases.at(sequence);
    const auto count = (std::uint64_t(tokens) + kPagedKVPageSize - 1) / kPagedKVPageSize;
    if (count >= pages.size()) { return; }
    CUDA_CHECK(ninfer::wait_for_stream(impl_->stream));
    pages.erase(pages.begin() + static_cast<std::ptrdiff_t>(count), pages.end());
    impl_->count_backed();
}

bool Executor::paged_kv() const noexcept { return impl_->paged; }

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

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return static_cast<std::uint32_t>(impl_->owned_leases.at(sequence).size());
}

std::uint32_t Executor::kv_pool_pages() const noexcept { return memory().kv_pages; }

std::uint32_t Executor::pages_for(std::uint32_t, std::uint32_t tokens) const {
    return static_cast<std::uint32_t>((std::uint64_t(tokens) + kPagedKVPageSize - 1) /
                                      kPagedKVPageSize);
}

std::uint32_t Executor::vocab() const noexcept { return std::uint32_t(impl_->vocab); }

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    return impl_->image_bytes(position);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    auto image = impl_->save_image(sequence, at, pages, page_bytes, first_page);
    image.lora = lora_key(sequence);
    return image;
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->full_bytes(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    lora_keys_.at(sequence) = image.lora;
    impl_->load_image(sequence, image, pages, page_bytes);
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)  = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->ring_floor.at(sequence) = 0;
    if (!keep_pages || !impl_->paged) { impl_->release(sequence); }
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
                       std::uint32_t logit_rows, std::span<const ImageRows> images,
                       std::uint32_t state_at) {
    impl_->forward(sequence, tokens, logit_rows, {}, 0, images, state_at);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) { impl_->forward_pieces(pieces); }

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    impl_->score(sequence, tokens, first_row, take);
}

std::uint32_t Executor::prompt_step() const noexcept {
    return impl_->span_tokens != 0 ? impl_->span_tokens : impl_->options.prefill_chunk;
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    impl_->forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), lengths);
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
        throw std::invalid_argument("inkling2 logits: invalid row count");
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
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> configs,
                     std::span<const std::int32_t> lengths) {
    impl_->draft(sequences, anchors, k, drafts, confidence, configs, lengths);
}

std::uint32_t Executor::block_drafts() const noexcept {
    if (impl_->spark) { return std::uint32_t(impl_->spark->block - 1); }
    return impl_->spine && impl_->spine->dflash2() ? impl_->spine->block_size() - 1 : 0;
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

bool Executor::vision() const noexcept { return impl_->tower != nullptr; }

std::uint32_t Executor::encode_image(std::span<const std::uint16_t> patches, int grid_w, int grid_h,
                                     std::span<std::uint16_t> out) {
    return impl_->encode_image(patches, grid_w, grid_h, out);
}

} // namespace ninfer::models::inkling2
