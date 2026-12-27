#include "models/dspine/proposal_tree.h"
#include "models/muse_glimmer/executor.h"
#include "models/legacy_query_span.h"
#include "kvmem/host_kv_storage.hpp"
#include "kvmem/raw_kv_store.hpp"
#include "kvmem/kvmem_store.hpp"
#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/graph_recall.hpp"
#include "models/legacy_recall.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime_api.h>
#include "models/muse_glimmer/lora.h"
#include "models/muse_glimmer/draft_vocab.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/image_blocks.h"
#include "core/paged_kv_page.h"
#include "core/pdl_scope.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "models/dspine/runtime.h"
#include "models/kv_page_pool.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/rank_team.h"
#include "models/muse_glimmer/vision.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "models/sealed_sequences.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/nvfp4_decode.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/weight_input.h"
#include "ops/common/device_route_lookup.h"
#include "ops/kv_cache/row128_rotate.h"
#include "ops/linear/gguf/ggml_fattn.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::models::muse_glimmer {
namespace {

struct HostKvBuffer {
    void* host = nullptr, *dev = nullptr;
    std::size_t bytes = 0;
};

struct HostPlanes {
    kvmem::HostKvStorage storage;
    kvmem::HostKvRecord record;
    std::uint8_t* base = nullptr, *device = nullptr;
    std::size_t used = 0;

    HostPlanes(std::size_t capacity, std::size_t total)
        : storage(capacity), record(storage.allocate(total)) {
        base = record.writable_data();
        std::memset(base, 0, total);
        CUDA_CHECK(cudaHostRegister(base, total, cudaHostRegisterMapped | cudaHostRegisterPortable));
        void* ptr = nullptr;
        const auto rc = cudaHostGetDevicePointer(&ptr, base, 0);
        if (rc != cudaSuccess) {
            cudaHostUnregister(base);
            CUDA_CHECK(rc);
        }
        device = static_cast<std::uint8_t*>(ptr);
    }
    HostPlanes(const HostPlanes&) = delete;
    ~HostPlanes() { cudaHostUnregister(base); }
    HostKvBuffer take(std::size_t bytes) {
        if (bytes > record.size() - used) throw std::logic_error("Glimmer host plane overflow");
        HostKvBuffer view{base + used, device + used, bytes};
        used += bytes;
        return view;
    }
};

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

// The projection of `ids`, rows of one stored parent when there are several; `a16` keeps its
// activations BF16 whatever its recipe permits.
ops::SingleProjectionWeight projection(const Model& model, std::initializer_list<WeightId> ids,
                                       bool a16 = false) {
    std::vector<ops::WeightInput> inputs;
    for (const WeightId id : ids) { inputs.push_back(model.input(id)); }
    if (inputs.size() > 1 && !ops::joins(inputs)) {
        throw std::invalid_argument("muse_glimmer: projection parts are not one stored parent");
    }
    ops::SingleProjectionWeight w =
        inputs.size() == 1 ? ops::prepare_linear_weight(inputs.front())
                           : ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs));
    if (a16) { w.policy = ops::LinearPolicy::A16Only; }
    return w;
}

// An NVFP4 projection of whole 128-row tiles and 64-value groups, which the int8 tensor cores take.
bool takes_nvfp4_int8(const ops::SingleProjectionWeight& w) {
    return w.weight.qtype == QType::NVFP4 && w.weight.n % 128 == 0 && w.weight.k % 64 == 0;
}

// --nvfp4-w4a8-int: such a projection runs on the int8 tensor cores at every width.
void route_nvfp4_int8(ops::SingleProjectionWeight& w) {
    if (takes_nvfp4_int8(w)) { w.policy = ops::LinearPolicy::AllowNvfp4Int8; }
}

// --int4-w4a8: a packed INT4 projection in the tensor cores' order takes INT8 activations at every
// width.
void route_int4_int8(ops::SingleProjectionWeight& w) {
    if (w.weight.qtype == QType::FRACTIONAL_Q4_G256_MMA) {
        w.policy = ops::LinearPolicy::AllowA8Int;
    }
}

// The rows of several projections of one input, one part after the other: one part where they are
// rows of one stored parent (the release's formats), a part per projection where each is a matrix
// of its own (a GGUF's blocks, whose format differs from matrix to matrix).
struct JointProjection {
    std::vector<ops::SingleProjectionWeight> parts;
    int rows = 0;

    [[nodiscard]] bool nvfp4() const {
        return parts.size() == 1 && parts.front().weight.qtype == QType::NVFP4;
    }
};

JointProjection joint_projection(const Model& model, std::initializer_list<WeightId> ids,
                                 bool a16 = false) {
    JointProjection out;
    const bool blocks = std::all_of(ids.begin(), ids.end(), [&](WeightId id) {
        return is_gguf(contiguous_weight_region(model.weight(id).view).parent->geometry.format);
    });
    if (blocks) {
        for (const WeightId id : ids) { out.parts.push_back(projection(model, {id}, a16)); }
    } else {
        out.parts.push_back(projection(model, ids, a16));
    }
    for (const auto& part : out.parts) { out.rows += part.weight.n; }
    return out;
}

// A context-sized cache plane: rows of `row_bytes`, `rows` of them for each owner (a sequence's
// KV heads), `position_bytes` a position, zeroed. Owned whole, or a growable region whose granules
// come from the shared device KV page pool as far as each owner's grant reaches (Impl::back).
struct KvArea {
    DeviceBuffer owned;
    HostKvBuffer host_owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0, row_bytes = 0, position_bytes = 0;
    int rows = 0;

    KvArea() = default;
    KvArea(std::size_t owners, int rows_per_owner, std::size_t row, std::size_t position,
           const KvPagePool* pool = nullptr, bool host_vmm = false, int device = 0,
           HostPlanes* host_mapped = nullptr)
        : bytes(owners * std::size_t(rows_per_owner) * row), row_bytes(row),
          position_bytes(position), rows(rows_per_owner) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else if (host_vmm) {
            region = GrowableRegion(bytes, GrowableRegion::Options{.device = device, .host_vmm = true});
            p      = region.data();
        } else if (host_mapped != nullptr) {
            host_owned = host_mapped->take(bytes);
            p = host_owned.dev;
        } else {
            owned = DeviceBuffer(bytes);
            owned.fill(0);
            p = owned.p;
        }
    }
    // Device bytes the area holds whatever its owners reach (none: a pool's).
    [[nodiscard]] std::size_t fixed_bytes() const noexcept {
        return (region || host_owned.host != nullptr) ? 0 : bytes;
    }
    [[nodiscard]] std::size_t host_bytes() const noexcept { return host_owned.bytes; }
};

struct LayerPlan {
    bool full = false;
    // This full-attention layer's KV lives in pinned Host VMM (--kv-host-vmm/--muse-kv-resident).
    bool host_kv = false;
    JointProjection qkvg, gate_up;
    ops::SingleProjectionWeight output, down;
    const float *input_norm = nullptr, *post_attention_norm = nullptr, *ffn_norm = nullptr,
                *post_ffn_norm = nullptr;
    kernels::TailDirections attention_lora{}, mlp_lora{};
    // The ablation's directions (null: none in this sublayer) and strengths.
    const float *attention_direction = nullptr, *mlp_direction = nullptr;
    float attention_strength = 0.0f, mlp_strength = 0.0f;
    // The F16 K and V caches: [sequences][kv heads][slots][D]. A quantized run's full block
    // (kv_format.h) stores its rows' codes and scales instead, K then V, each [sequences][kv
    // heads][slots][bytes of a row], seen by the kernels through k_plane and v_plane. A sealed
    // run's keeps its pages in k_codes and v_codes, a row a sequence, beside its edge store
    // (models/sealed_sequences.h).
    KvArea k, v;
    DeviceBuffer res_k, res_v;
    KvArea k_codes, k_scales, v_codes, v_scales;
    KvPlaneView k_plane, v_plane;
    DeviceBuffer edges;
    int slots = 0, ring = 0;
    std::int64_t seq_stride = 0, head_stride = 0; // elements of a cache (and of its staging)
    // The checkpoint of every sequence's rings, or of its edge store in a sealed full block
    // (snapshot()), allocated with the cache: K, then V.
    std::vector<DeviceBuffer> checkpoint;
};

// One device staging slot for a Host-VMM full-attention layer during decode: one sequence's
// quantized planes (codes and scales per K/V) or F16 caches, with the same layout as a layer's
// own KvArea on the host so kv_load/view strides carry over unchanged.
struct HostKvStage {
    void* k_codes = nullptr;
    void* k_scales = nullptr;
    void* v_codes = nullptr;
    void* v_scales = nullptr;
    void* k = nullptr;
    void* v = nullptr;
    KvPlaneView k_plane, v_plane;
};

// Graph keys: a decode step's rows, kVerifyKey + a verification's rows, kSealedVerifyKey + the
// rows of a sealed run's verification of several sequences (each a call of its own).
constexpr std::uint32_t kVerifyKey       = 1000;
constexpr std::uint32_t kSealedVerifyKey = 2000;
// A verification width may occur on both sides of the INT8 pairing threshold.
constexpr std::uint32_t kPairVerifyKey   = 3000;
constexpr std::uint32_t kTreeVerifyKey   = 4000;
// KVMem full-route decode graphs (flash attention over the route-gathered F16 rows).
constexpr std::uint32_t kFlashDecodeKey     = 5000;
constexpr std::uint32_t kFlashPairVerifyKey = 6000;
constexpr std::uint32_t kFlashVerifyKey     = 7000;

// The positions a sequence can take back beyond a round's drafts: its rings hold this many past
// the window (rewind_slack()).
constexpr std::uint32_t kRewindSlack = 64;
// Host-VMM decode staging copies the prefix in fixed blocks of this many positions, so a captured
// CUDA Graph's prefix copy stays valid while the sequence moves inside one block; the newly
// written tail rows are copied by a device-position kernel that needs no recapture.
constexpr std::uint32_t kHostDmaBucketTokens = 1024;

struct GraphEntry {
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    bool warmed   = false; // ran once eagerly, so every kernel is loaded before the capture
    bool captured = false; // captured (on every rank of a team; rank 0 holds the executable)
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    const TextConfig& config;
    cudaStream_t stream = nullptr;
    // Tensor parallelism: this Impl's rank of `team` (none: one device), its device, and how many
    // ranks hold KV heads (a prefix of them), whose partials an o-projection sums.
    std::size_t rank      = 0;
    RankTeam* team        = nullptr;
    int device_id         = 0;
    std::size_t attending = 1;
    std::uint64_t page_budget = 0; // this rank's bytes of the KV page pool
    // The drafter's window and whether it taps the final-normed rows, on every rank: a prompt
    // pass's control flow follows them, while rank 0 alone holds the drafter.
    std::int64_t tap_window = 0;
    bool final_tap          = false;
    // Media reach this rank: rank 0 encodes them, and every rank takes their rows.
    bool receives_media           = false;
    std::size_t media_max_patches = 0;
    [[nodiscard]] bool root() const noexcept { return rank == 0; }
    // Set while a prompt pass of more than kNarrowPassRows rows runs under fast_prefill
    // (PromptRoutes): project() takes its routes. A narrower pass (the span that closes the
    // reasoning, a short turn) keeps the default routes: the int8 kernel pads its token tile to 128
    // columns, and an RTX 4090 ran passes of 16 to 64 rows slower on it than on the default route
    // (docs/muse-glimmer.md#fast-prefill).
    static constexpr int kNarrowPassRows = 64;
    bool prompt_routes = false;
    struct PromptRoutes {
        Impl& impl;
        PromptRoutes(Impl& i, int rows) : impl(i) {
            impl.prompt_routes = impl.options.fast_prefill && rows > kNarrowPassRows;
        }
        ~PromptRoutes() { impl.prompt_routes = false; }
        PromptRoutes(const PromptRoutes&)            = delete;
        PromptRoutes& operator=(const PromptRoutes&) = delete;
    };
    int hidden = 0, query_heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, padded_vocab = 0,
        ring = 0, global_slots = 0, window = 0, width = 0, qkvg_rows = 0;
    // A prompt chunk's sliding-window attention needs the window before it and the chunk itself:
    // a ring of prefill_ring slots that every sequence's chunks share, one block at a time
    // (staging_k/v), while each sequence keeps only its last `ring` positions (the window, a
    // round's drafts and kRewindSlack).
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
    // Full-attention layers whose KV lives in pinned Host VMM, and the two device staging slots
    // that decode copies each layer's prefix into (overlapped with the previous layer's work).
    std::vector<std::size_t> host_kv_layers;
    std::vector<std::unique_ptr<HostKvStage>> host_kv_stages;
    std::vector<std::unique_ptr<DeviceBuffer>> host_stage_owned;
    DeviceBuffer host_stage_extra; // quantized scale planes beside aliased code planes
    std::size_t host_staging_bytes = 0;
    // Prompt-path staging capacity (full-attention mask and F16 stage slots). Normally the whole
    // context; for a long context on a small card a bounded capacity is kept and longer prompt
    // pieces attend directly from the quantized planes.
    std::size_t prompt_alloc_slots = 0;
    bool bounded_prompt            = false;
    // Host-VMM decode staging slots: 2 for overlapped transfer, 1 when only one full-context
    // slot fits, 0 when decode reads the host planes directly.
    int host_stage_count = 0;
    cudaStream_t host_copy_stream = nullptr;
    // One ready/done event pair per Host-VMM full layer, so a captured decode graph can fork and
    // join the copy stream at each layer without reusing one event for two nodes.
    std::vector<cudaEvent_t> host_layer_ready;
    std::vector<cudaEvent_t> host_layer_done;
    cudaEvent_t host_fork_event = nullptr;
    // Optional single staging buffer for prefill's side-stream prefix prefetch.
    std::unique_ptr<HostKvStage> prefill_stage;
    std::unique_ptr<DeviceBuffer> prefill_stage_buf;
    cudaEvent_t prefill_stage_ready = nullptr;
    cudaEvent_t prefill_stage_free  = nullptr;
    DeviceBuffer d_identity; // 0, 1, ...: a decode call's row r takes staging slot r
    // A sealed run's full blocks (kv.sealed()): their calls, and 0, kv_heads, 2 kv_heads, ...: the
    // slots that lay a call's staged keys and values out row by row.
    models::SealedSequences sealed;
    DeviceBuffer d_row_slots;
    float eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.0f, multiplier = 1.0f, cap = 1.0f;
    // Optional device-only shared KV page pool behind the full-attention areas.
    std::unique_ptr<KvPagePool> pages;
    std::vector<LayerPlan> layers;
    std::unique_ptr<HostPlanes> host_planes;
    std::uint64_t host_kv_bytes = 0;
    bool mean_kv = false;
    int mean_pages = 0, generation_window = 0, gather_slots = 0, route_decode_slots = 0;
    std::int64_t gather_head_stride = 0;
    std::unique_ptr<kvmem::RawKvStore> statistics;
    std::unique_ptr<kvmem::KvMemStore> selector;
    std::unique_ptr<kvmem::PageSoftmaxCuda> query_scorer;
    kvmem::RawKvStoreConfig statistics_config{};
    kvmem::KvMemStoreConfig selector_config{};
    std::vector<int> selected_ids;
    DeviceBuffer mean_ids, sum_scratch, scorer_workspace, d_compact_slot, d_pos_scalar;
    // Decode-time re-retrieval: the full-attention Q rows of recent committed generation tokens
    // (a device ring, with a temporary buffer for verification rows copied in on commit).
    DeviceBuffer decode_q_ring, decode_q_temp;
    // --kvmem-prefill-window: bounded F16 staging and chunk masks for full-attention prompt
    // passes (Muse KVMem with quantized KV); the opening preamble pages stay staged in every
    // window.
    bool windowed_prefill = false;
    std::size_t prefill_stage_slots = 0;

    // Pages selected after the last prompt chunk's probe pass, attended by its second pass.
    std::vector<std::uint32_t> prefill_extra_pages;
    bool prefill_probe_pass = false;
    // Windowed prefill quality: carry a bounded set of structural keep pages and the last
    // probe's hot pages into every later chunk, refreshed by periodic probe passes during the
    // prompt (the final chunk still uses the request's query rows as before).
    std::vector<std::uint32_t> prefill_carry_pages;
    std::uint32_t prefill_carry_cap = 96;
    std::uint32_t prefill_probe_interval = 0;
    std::uint32_t prefill_next_probe = 0;
    float* query_host = nullptr;
    float* sum_host = nullptr;
    std::vector<std::vector<float>> query_rows;
    std::vector<std::uint32_t> query_counts;
    std::uint32_t query_begin = 0, query_count = 0;
    std::vector<std::uint32_t> active_pages;
    bool decode_route_full = false;
    std::uint32_t tail_page = 0;
    // --kvmem-keep: structural logical pages of the current prompt (64-token pages).
    std::vector<std::uint32_t> keep_system_pages, keep_tool_pages, keep_task_pages,
        keep_brief_pages, keep_sink_pages;
    // Hot selected pages kept across decode-pressure trims (bounded sticky pool).
    std::vector<std::uint32_t> sticky_pages;
    std::uint32_t registered_tokens = 0;
    std::uint32_t mean_stats_written = 0;
    std::uint32_t mean_stats_max_blocks = 0;
    std::uint64_t last_prompt_hash = 0;
    bool have_prompt_hash = false;
    bool preserve_selection = false;
    bool resident_dirty = true;
    std::uint32_t resident_tail_start = 0;
    // Decode-time re-retrieval state: at each decode pressure boundary the selector is refreshed
    // with the Mean-K scores of the last `decode_probe_rows` generated tokens' queries.
    bool decode_refresh = false;
    std::uint32_t decode_probe_rows = 64;
    std::uint32_t decode_probe_temp_rows = 0;
    std::uint32_t decode_q_origin = 0;
    bool decode_q_origin_valid = false;
    std::uint64_t decode_refresh_count = 0;
    void* pinned_query = nullptr;
    std::size_t pinned_query_bytes = 0;
    kernels::TokenRows embedding;
    std::optional<Weight>
        gguf_table; // the token table in a GGUF's blocks, read in place of `embedding`
    ops::SingleProjectionWeight head;
    // DFlash2 draft vocabulary: the listed tokens' selector codebook rows and token -> row map
    // on the device. The target head and the whole codebooks stay where they are: the head on
    // the device (shortlisted rows read through Weight::output_rows), the whole codebooks in
    // mapped host memory for any token the shortlist does not hold.
    bool dflash_shortlist                = false;
    std::uint32_t dflash_shortlist_rows = 0; // listed base tokens
    std::uint32_t dflash_head_rows      = 0; // base + 1024 context rows, rounded up to 128
    std::uint64_t dflash_shortlist_bytes = 0;
    DeviceBuffer dflash_shortlist_ids,   // I32 [base]: the listed token ids
        dflash_head_ids,                 // I32 [head rows]: row -> token id (head gather / remap)
        dflash_head_valid,               // I32 [head rows]: 1 for a row in use, else 0
        dflash_shortlist_pred, dflash_shortlist_succ, dflash_shortlist_row_of;
    // Host state of the draft vocabulary's context-row ring (tokens conversations use that the
    // list lacks, oldest replaced first): the base list stays listed; context rows append to the
    // head's row map (and read their selector rows from the whole mapped host codebooks).
    std::vector<std::uint8_t> dflash_scored; // token: 0 unlisted, 1 base, 2 context
    std::vector<std::int32_t> dflash_ring;
    std::uint64_t dflash_ring_at = 0;
    std::vector<std::int32_t> dflash_head_ids_host, dflash_head_valid_host;
    bool dflash_head_dirty = false;
    const float* final_norm = nullptr;
    DeviceBuffer inv_freq;
    std::vector<std::uint32_t> positions;
    // The position at which each sequence's rings last came from a prompt, a checkpoint or an
    // image: they hold the window before it and what the sequence wrote since (rewind()).
    std::vector<std::uint32_t> ring_floor;
    ImageFloors image_floors;
    // Device staging: tokens, positions, sequences for up to max(prefill_chunk, decode rows). A
    // branch pass's rows: d_slots, the position whose cache slot each takes; d_starts, its
    // branch's first row.
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots, d_starts;
    DeviceBuffer lora_vectors, lora_owners, lora_scales;
    std::vector<std::array<std::uint64_t, 2>> lora_keys;
    std::unique_ptr<PinnedHostBuffer> h_staging;
    // Recorded after the staging copies: the next stage() rewrites the pinned buffer only once
    // the previous copies have read it (a prompt chunk that keeps no logits is not synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;
    DeviceBuffer logits_bf16;
    std::unique_ptr<WorkspaceArena> workspace;
    std::size_t workspace_bytes = 0;
    std::uint64_t kv_bytes      = 0;
    int decode_splits_full = 1, decode_splits_sliding = 1;
    std::array<bool, 2> paired_rows{}; // 8 and 16 rows
    std::map<std::uint32_t, GraphEntry> graphs;
    std::uint32_t graph_host_bucket = 0;
    bool graph_host_bucket_valid   = false;
    std::vector<std::uint32_t> verify_widths; // rows per sequence of the last verify()
    // The DFlash2 drafter's ring and features (ExecutorOptions::dflash2): every pass stores its
    // taps of the rows it computes; a sequence's kept rows go into its lane. spine_tap_after[li]:
    // the tap block li's output is (the next block's input); spine_final_tap: the final-normed
    // rows' tap; -1 where the drafter reads none.
    std::unique_ptr<dspine::Runtime> spine;
    std::vector<int> spine_tap_after;
    int spine_final_tap = -1;

    // Media (ExecutorOptions::image_cells, frame_cells): the tower shares the text arena.
    // One buffer holds a group's patches, then its rows. rows_owner identifies
    // the group that can still reuse these rows across prompt chunks.
    struct Media {
        std::vector<qwen3_5::VisionItem> items;
        std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
        std::size_t next = 0;
        std::optional<CudaEventTimer> timer;
        bool timed      = false;
        double prior_ms = 0;
    };
    struct RowsOwner {
        std::uint32_t sequence = ~0U;
        std::size_t item = 0, unit = 0;
    };
    std::unique_ptr<VisionTower> tower;
    DeviceBuffer media_io;
    std::size_t media_io_bytes = 0, vision_workspace_bytes = 0;
    std::uint32_t media_rows_capacity = 0;
    int video_pool = 1;
    std::size_t patch_features = 0;
    RowsOwner rows_owner;
    std::vector<Media> media;

    Impl(const Model& m, DeviceContext& d, ExecutorOptions o, std::size_t r = 0,
         RankTeam* t = nullptr)
        : model(m), device(d), options(o), config(m.config()), rank(r), team(t) {
        if (options.sequences == 0 || options.prefill_chunk == 0 || options.max_context == 0) {
            throw std::invalid_argument("muse_glimmer executor: invalid options");
        }
        if (team == nullptr ? device.size() != 1 || model.ranks() != 1
                            : model.ranks() != device.size() || rank >= device.size()) {
            throw std::invalid_argument("Muse Glimmer runs on one device, or with "
                                        "--tensor-parallel on every device it was loaded over");
        }
        if (options.max_context > config.max_position_embeddings) {
            throw std::invalid_argument("muse_glimmer executor: a context past the model's " +
                                        std::to_string(config.max_position_embeddings) +
                                        " positions");
        }
        static_assert(kMaxLookupDrafts + 1 <= kMaxLogitRows);
        if (options.draft_tokens > kMaxDrafts || options.lookup_tokens > kMaxLookupDrafts) {
            throw std::invalid_argument("muse_glimmer executor: at most " +
                                        std::to_string(kMaxDrafts) + " DFlash2 drafts or " +
                                        std::to_string(kMaxLookupDrafts) + " lookup drafts a round");
        }
        if (options.dflash2 &&
            (!model.dflash2() || options.draft_tokens == 0 ||
             options.draft_tokens + 1 > model.dflash2_config()->block_size)) {
            throw std::invalid_argument("muse_glimmer executor: DFlash2 drafting needs the "
                                        "artifact's drafter and 1 to its block less one drafts a "
                                        "round");
        }
        if (!options.dflash2 && options.draft_tokens != 0) {
            throw std::invalid_argument("muse_glimmer executor: drafts need the DFlash2 drafter");
        }
        if (options.draft_tree > 31) { throw std::invalid_argument("tree exceeds 31 nodes"); }
        verify_drafts = std::max({options.draft_tokens, options.lookup_tokens, options.draft_tree});
        stream    = team != nullptr ? device.rank(rank).stream : device.stream;
        device_id = device.rank(rank).device;
        // This rank's KV heads with their query heads, and its run of the MLP rows: every one of
        // them on one device.
        const TensorShare& share = model.share(rank);
        kv            = kv_format(options.kv_cache);
        const bool host_kv_requested = options.kv_host_vmm || options.kv_host_auto;
        if (host_kv_requested && options.sequences != 1) {
            throw std::invalid_argument(
                "Muse Glimmer --kv-host-vmm/--muse-kv-resident supports one sequence");
        }
        if (host_kv_requested && kv.sealed()) {
            throw std::invalid_argument(
                "Muse Glimmer --kv-host-vmm/--muse-kv-resident does not support sealed KV");
        }
        mean_kv = options.kvmem_selected_tokens != 0;
        if (mean_kv && host_kv_requested) {
            throw std::invalid_argument(
                "Muse Glimmer KVMem and host-resident KV cannot be combined");
        }
        // Longer sealed calls publish completed pages before speculative commit.
        if (kv.sealed() && options.lookup_tokens > 63) {
            throw std::invalid_argument("Muse Glimmer with sealed KV accepts at most 63 lookup drafts");
        }
        hidden        = int(config.hidden_size);
        kv_heads      = int(share.kv_head_end - share.kv_head_begin);
        query_heads   = kv_heads * int(config.num_attention_heads / config.num_key_value_heads);
        head_dim      = int(config.head_dim);
        vocab         = int(config.vocab_size);
        padded_vocab  = int(config.padded_vocab_size);
        window        = int(config.sliding_window);
        width         = int(share.mlp_end - share.mlp_begin);
        qkvg_rows     = 2 * (query_heads + kv_heads) * head_dim;
        if (mean_kv) {
            if (options.draft_tree || options.per_layer) {
                throw std::invalid_argument(
                    "Muse Glimmer KVMem currently supports the Legacy strategy without a draft tree");
            }
            const int full_layers = int(std::count(config.full_attention.begin(),
                                                   config.full_attention.end(), true));
            if (options.sequences != 1 || model.ranks() != 1 || kv.sealed() ||
                options.kv_host_vmm || options.kv_host_auto || head_dim != 128 ||
                full_layers != 13 ||
                options.kvmem_selected_tokens % 64 || options.kvmem_selected_tokens < 128 ||
                options.kv_reserve_tokens < 64 || options.kv_reserve_tokens % 64 ||
                options.kv_host_bytes == 0) {
                throw std::invalid_argument(
                    "Muse Glimmer KVMem Mean-K needs one non-sealed KV stream, 13 global layers, "
                    "and 64-token aligned budget/reserve");
            }
        }
        if (mean_kv) {
            options.kv_page_budget_bytes = 0;
            page_budget = 0;
            const int slots = int(round_up(options.max_context + 1, 256));
            const std::uint32_t max_blocks = std::uint32_t(slots / 64);
            mean_pages = std::min(options.kvmem_selected_tokens / 64, max_blocks);
            generation_window = std::min(options.kv_reserve_tokens, unsigned(slots));
            gather_slots = mean_pages * 64 + generation_window + int(verify_drafts);
            // Flash attention over the gathered decode rows takes a whole number of 256-slot
            // blocks; its fixed mask marks the valid route prefix.
            route_decode_slots = int(round_up(std::size_t(gather_slots) + 256, 256));
            gather_head_stride = std::int64_t(route_decode_slots) * head_dim;
            selected_ids.assign(route_words(), 0);
            mean_ids = DeviceBuffer(selected_ids.size() * sizeof(int));
            mean_ids.fill(0);
            d_compact_slot = DeviceBuffer(std::size_t(verify_drafts + 1) * sizeof(int));
            d_compact_slot.fill(0);
            d_pos_scalar = DeviceBuffer(sizeof(int));
            d_pos_scalar.fill(0);
            statistics_config.n_layer = 13;
            statistics_config.n_embd_k = std::uint32_t(kv_heads * head_dim);
            statistics_config.block_tokens = 64;
            selector_config.lrfu = options.kvmem_lrfu;
            selector_config.lrfu_lambda = options.kvmem_lrfu_lambda;
            selector_config.lrfu_top_fraction = options.kvmem_lrfu_top_fraction;
            selector_config.block_tokens = 64;
            selector_config.select_budget = std::uint32_t(mean_pages * 64);
            selector_config.sink_blocks = options.sink_tokens / 64;
            selector_config.recent_blocks = options.recent_tokens / 64;
            statistics = std::make_unique<kvmem::RawKvStore>(statistics_config);
            selector = std::make_unique<kvmem::KvMemStore>(selector_config);
            const auto scorer_bytes = kvmem::PageSoftmaxCuda::workspace_bytes(
                max_blocks, std::uint32_t(query_heads), std::uint32_t(kv_heads),
                std::uint32_t(head_dim));
            scorer_workspace = DeviceBuffer(scorer_bytes);
            query_scorer = std::make_unique<kvmem::PageSoftmaxCuda>(
                device_id, scorer_workspace.p, scorer_bytes, max_blocks,
                std::uint32_t(query_heads), std::uint32_t(kv_heads), std::uint32_t(head_dim));
            mean_stats_max_blocks = max_blocks;
            sum_scratch = DeviceBuffer(
                std::size_t(13) * max_blocks * kv_heads * head_dim * sizeof(float));
            const std::size_t q_bytes =
                std::size_t(options.prefill_chunk) * query_heads * head_dim * sizeof(float);
            CUDA_CHECK(cudaHostAlloc(&pinned_query, q_bytes, cudaHostAllocPortable));
            query_host = static_cast<float*>(pinned_query);
            pinned_query_bytes = q_bytes;
            const std::size_t sum_bytes =
                std::size_t(13) * max_blocks * kv_heads * head_dim * sizeof(float);
            CUDA_CHECK(cudaHostAlloc(&sum_host, sum_bytes, cudaHostAllocPortable));
            query_rows.assign(13, {});
            query_counts.assign(13, 0);
            // Decode-time re-retrieval: on by default with KVMem. The query rows of decoded or
            // accepted tokens are kept in a small device ring; at every decode pressure boundary
            // the selector is refreshed from them (and the completed blocks' Mean-K sums).
            decode_refresh = true;
            if (const char* env = std::getenv("GLIMMER_DECODE_REFRESH")) {
                if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0) {
                    decode_refresh = false;
                }
            }
            decode_probe_rows = 64;
            if (const char* env = std::getenv("GLIMMER_DECODE_PROBE_ROWS")) {
                const unsigned long parsed = std::strtoul(env, nullptr, 10);
                if (parsed <= 256UL) { decode_probe_rows = std::uint32_t(parsed); }
            }
            decode_probe_rows = std::min<std::uint32_t>(decode_probe_rows, options.prefill_chunk);
            if (decode_probe_rows < 8) { decode_refresh = false; }
            if (decode_refresh) {
                const std::size_t q_floats = std::size_t(query_heads) * head_dim;
                decode_probe_temp_rows = std::max<std::uint32_t>(1U, verify_drafts + 1U);
                const std::size_t ring_bytes =
                    std::size_t(13) * decode_probe_rows * q_floats * sizeof(float);
                const std::size_t temp_bytes =
                    std::size_t(13) * decode_probe_temp_rows * q_floats * sizeof(float);
                decode_q_ring = DeviceBuffer(ring_bytes);
                decode_q_ring.fill(0);
                decode_q_temp = DeviceBuffer(temp_bytes);
                kv_bytes += ring_bytes + temp_bytes;
            }
            if (std::getenv("GLIMMER_AUDIT_PAGES")) {
                std::fprintf(stderr, "Glimmer KVMem: decode refresh=%d rows=%u temp_rows=%u\n",
                             int(decode_refresh), decode_probe_rows, decode_probe_temp_rows);
            }
            std::fprintf(stderr,
                         "Glimmer KVMem: mean-k pages=%d sink=%u recent=%u reserve=%d lrfu=%d keep=%d prefill_window=%u\n",
                         mean_pages, options.sink_tokens, options.recent_tokens,
                         generation_window, int(options.kvmem_lrfu), int(options.kvmem_keep),
                         options.kvmem_prefill_window);
        }
        if (options.kvmem_device_tokens != 0 && options.kv_page_budget_bytes == 0) {
            std::uint64_t bytes_per_token = 0;
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                if (!config.full_attention[i]) { continue; }
                if (kv.quantized()) {
                    bytes_per_token += kv_code_bytes(kv.key) * std::size_t(kv_heads) +
                                       kv_scale_bytes(kv.key) * std::size_t(kv_heads) +
                                       kv_code_bytes(kv.value) * std::size_t(kv_heads) +
                                       kv_scale_bytes(kv.value) * std::size_t(kv_heads);
                } else {
                    bytes_per_token += 2 * std::size_t(kv_heads) * head_dim * sizeof(__half);
                }
            }
            options.kv_page_budget_bytes =
                std::uint64_t(options.kvmem_device_tokens) * bytes_per_token;
        }
        // A team divides the pool's budget as it divides the KV heads, so its pages hold the
        // positions one device's would.
        page_budget = options.kv_page_budget_bytes / config.num_key_value_heads * std::uint64_t(kv_heads);
        if (host_kv_requested && page_budget != 0) {
            throw std::invalid_argument(
                "Muse Glimmer --kv-host-vmm/--muse-kv-resident and --kv-page-budget are "
                "mutually exclusive");
        }
        if (team != nullptr) {
            attending = 0;
            for (std::size_t i = 0; i < model.ranks(); ++i) {
                attending += model.share(i).attends() ? 1 : 0;
            }
        }
        eps           = config.rms_norm_eps;
        post_eps      = config.post_norm_eps;
        q_scale       = config.qk_scale_factor;
        multiplier    = config.output_multiplier;
        cap           = config.final_logit_softcapping;
        options.prefill_chunk = std::min<std::uint32_t>(options.prefill_chunk, 4096);
        // A verification writes a round's drafts past the window before keeping only some: the
        // ring holds them without overwriting a key the window still needs, and kRewindSlack
        // positions more, which rewind() can take back (a banned word, a turn's tail).
        ring         = int(round_up(config.sliding_window + verify_drafts + kRewindSlack, 16));
        prefill_ring = int(round_up(config.sliding_window + options.prefill_chunk, 256));
        global_slots = int(round_up(options.max_context + 1, 256));
        windowed_prefill = mean_kv && kv.quantized() && options.kvmem_prefill_window > 0;
        prefill_stage_slots = std::size_t(global_slots);
        if (windowed_prefill) {
            const std::size_t want = std::size_t(options.kvmem_prefill_window) +
                                     options.prefill_chunk + 64 +
                                     (std::size_t(mean_pages) + 8U) * 64;
            prefill_stage_slots =
                std::min<std::size_t>(std::size_t(global_slots), round_up(want, 256));
            // Pages carried into every windowed chunk beyond the recent window: structural keep
            // pages first, then the top-scoring pages of the latest probe. A page is 64 tokens,
            // so the default caps the extra attention at 6,144 tokens per chunk.
            prefill_carry_cap = 96U;
            if (const char* env = std::getenv("GLIMMER_PREFILL_CARRY_PAGES")) {
                const unsigned long parsed = std::strtoul(env, nullptr, 10);
                if (parsed <= 1024UL) { prefill_carry_cap = std::uint32_t(parsed); }
            }
            prefill_carry_cap = std::min<std::uint32_t>(prefill_carry_cap, std::uint32_t(mean_pages));
            prefill_probe_interval = std::max<std::uint32_t>(
                64U, ((options.kvmem_prefill_window + 1U) / 2U + 63U) / 64U * 64U);
            if (const char* env = std::getenv("GLIMMER_PREFILL_PROBE_INTERVAL")) {
                const unsigned long parsed = std::strtoul(env, nullptr, 10);
                if (parsed >= 64UL && parsed <= (1UL << 24)) {
                    prefill_probe_interval = std::uint32_t(parsed / 64UL * 64UL);
                }
            }
        }
        positions.assign(options.sequences, 0);
        lora_keys.resize(options.sequences);
        if (const auto& edit = options.lora) {
            lora_vectors = DeviceBuffer(edit->vectors.size() * sizeof(float));
            lora_owners  = DeviceBuffer(edit->owners.size() * sizeof(std::uint32_t));
            lora_scales  = DeviceBuffer(options.sequences * edit->factors.size() * sizeof(float));
            lora_vectors.copy_from_host(edit->vectors.data(), lora_vectors.bytes);
            lora_owners.copy_from_host(edit->owners.data(), lora_owners.bytes);
            lora_scales.fill();
        }
        ring_floor.assign(options.sequences, 0);
        image_floors.assign(options.sequences);
        const auto& w         = model.weights();
        const RankWeights& rw = model.rank_weights(rank);
        {
            // Rows gathered, never multiplied: the stored matrix itself, without an input use.
            const Weight table = native_weight(model.weight(rw.token_embedding).view);
            const bool fractional = table.qtype == QType::FRACTIONAL_Q4_G256;
            const bool bf16       = table.qtype == QType::BF16;
            const bool nvfp4 = table.qtype == QType::NVFP4 && table.scales != nullptr &&
                               table.weight_scale_divisor > 0;
            const bool blocks = table.layout == QuantLayout::GgufBlocks;
            if (table.n != padded_vocab || table.k != hidden ||
                !(fractional || bf16 || nvfp4 || blocks)) {
                throw std::invalid_argument("muse_glimmer: expected NVFP4, fractional Q4, BF16 or "
                                            "GGUF table [" +
                                            std::to_string(padded_vocab) + ", " +
                                            std::to_string(hidden) + "]");
            }
            embedding.codes           = static_cast<const std::uint8_t*>(table.qdata);
            embedding.scales          = static_cast<const std::uint8_t*>(table.scales);
            embedding.rows            = table.n;
            embedding.k               = table.k;
            embedding.fractional = fractional;
            embedding.bf16            = bf16;
            if (nvfp4) { embedding.inverse_divisor = 1.0f / table.weight_scale_divisor; }
            if (blocks) { gguf_table = table; }
        }
        final_norm = fp32(model, rw.final_norm, hidden);
        if (root()) {
            head = projection(model, {w.output_head}, true);
            if (options.int4_int8) { route_int4_int8(head); }
            if (head.weight.n != padded_vocab || head.weight.k != hidden) {
                throw std::invalid_argument("muse_glimmer: the head must be [" +
                                            std::to_string(padded_vocab) + ", " +
                                            std::to_string(hidden) + "]");
            }
        }
        if (options.dflash2 && root()) { make_dflash_shortlist(); }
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
        const int sequences       = int(options.sequences);
        const std::size_t row_f16 = std::size_t(head_dim) * sizeof(__half);
        if (kv.sealed() && kv_heads > 0) {
            sealed = models::SealedSequences(kv.storage, geometry(), sequences, global_slots);
        }
        const auto* ablation        = model.ablation() ? &*model.ablation() : nullptr;
        const auto* ablation_config = model.ablation_config() ? &*model.ablation_config() : nullptr;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const LayerWeights& lw = rw.layers[i];
            LayerPlan p;
            p.full = config.full_attention[i];
            if (kv_heads > 0) {
                p.qkvg   = joint_projection(model, {lw.query, lw.key, lw.value, lw.gate});
                p.output = projection(model, {lw.output});
            }
            p.gate_up = joint_projection(model, {lw.mlp_gate, lw.mlp_up}, !options.nvfp4_a4);
            p.down    = projection(model, {lw.mlp_down}, !options.nvfp4_a4);
            if (options.draft_gemv_order &&
                (!options.dflash2 || options.sequences != 1 || model.ranks() != 1 ||
                 options.nvfp4_int8 || kv.quantized() || kv.sealed() ||
                 head.weight.qtype != QType::NVFP4 || !p.qkvg.nvfp4() ||
                 p.output.weight.qtype != QType::NVFP4 || !p.gate_up.nvfp4() ||
                 p.down.weight.qtype != QType::NVFP4)) {
                throw std::invalid_argument(
                    "--draft-gemv-order requires Muse DFlash2 with NVFP4 target weights, "
                    "one GPU, one slot, unsealed F16 KV and W4A16 decode");
            }
            if (options.nvfp4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_nvfp4_int8(part); }
                    route_nvfp4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_nvfp4_int8(part); }
                route_nvfp4_int8(p.down);
            }
            if (options.int4_int8) {
                if (kv_heads > 0) {
                    for (auto& part : p.qkvg.parts) { route_int4_int8(part); }
                    route_int4_int8(p.output);
                }
                for (auto& part : p.gate_up.parts) { route_int4_int8(part); }
                route_int4_int8(p.down);
            }
            if ((kv_heads > 0 && (p.qkvg.rows != qkvg_rows || p.output.weight.n != hidden)) ||
                p.gate_up.rows != 2 * width || p.down.weight.n != hidden) {
                throw std::invalid_argument("muse_glimmer: block " + std::to_string(i) +
                                            "'s projections do not have the config's shapes");
            }
            p.input_norm          = fp32(model, lw.input_norm, hidden);
            p.post_attention_norm = fp32(model, lw.post_attention_norm, hidden);
            p.ffn_norm            = fp32(model, lw.ffn_norm, hidden);
            p.post_ffn_norm       = fp32(model, lw.post_ffn_norm, hidden);
            if (const auto& edit = options.lora) {
                const auto directions = [&](Lora::Site site) {
                    kernels::TailDirections args;
                    args.vectors  = static_cast<const float*>(lora_vectors.p) +
                                    std::size_t(site.first) * hidden;
                    args.owners   = static_cast<const std::uint32_t*>(lora_owners.p) + site.first;
                    args.scales   = static_cast<const float*>(lora_scales.p);
                    args.count    = int(site.count);
                    args.adapters = int(edit->factors.size());
                    return args;
                };
                p.attention_lora = directions(edit->layers[i][0]);
                p.mlp_lora       = directions(edit->layers[i][1]);
            }
            if (ablation != nullptr) {
                p.attention_strength = ablation_config->attention_strength[i];
                p.mlp_strength       = ablation_config->mlp_strength[i];
                if (p.attention_strength != 0.0f) {
                    p.attention_direction = fp32(model, rw.attention_ablation->at(i), hidden);
                }
                if (p.mlp_strength != 0.0f) {
                    p.mlp_direction = fp32(model, rw.mlp_ablation->at(i), hidden);
                }
            }
            p.slots       = p.full ? global_slots : ring;
            p.ring        = p.full ? 0 : ring;
            p.head_stride = std::int64_t(p.slots) * head_dim;
            p.seq_stride  = p.head_stride * kv_heads;
            layers.push_back(std::move(p));
        }
        plan_vision();
        const int sms =
            team != nullptr ? device.rank(rank).multiprocessor_count() : device.multiprocessor_count();
        // Upper bounds: a step uses as many as its keys fill (a tile of 16 each), so the sliding
        // window's 2049 keys take 16 splits of eight tiles and a long full-attention context fills
        // a wave of the kernel.
        decode_splits_full    = std::clamp(2 * sms / std::max(1, kv_heads), 1, 128);
        decode_splits_sliding = 16;
        workspace_bytes       = std::max(plan_workspace(), vision_peak());
        int device_full_layers = 0;
        int full_layer_count   = 0;
        {
            // The caches are sized up front for every sequence's whole context: refuse with the
            // numbers rather than fail inside an allocation. Counted here: what grows with the
            // context or the sequences; the reserve covers the workspace, the CUDA graphs (some
            // captured while serving) and a margin.
            std::size_t needed = 0;
            const std::size_t f16_row = 2 * row_f16, full_row = full_row_bytes();
            // A rank past the KV heads holds no cache.
            const bool pooled         = page_budget != 0 && kv_heads > 0 && !mean_kv;
            const std::size_t granule = pooled ? vmm::granularity(device_id) : 0;
            if (pooled && granule != 0) {
                needed += page_budget / granule * granule;
            }
            full_layer_count = int(std::count(config.full_attention.begin(),
                                              config.full_attention.end(), true));
            const std::size_t full_heads = std::size_t(kv_heads) * std::size_t(sequences);
            const std::size_t full_layer_bytes =
                std::size_t(global_slots) * full_row * full_heads;
            // One Host-VMM layer's device staging slot holds one sequence's whole layer cache.
            const std::size_t full_stage_bytes =
                std::size_t(global_slots) * full_row * std::size_t(kv_heads);
            for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
                const std::size_t heads  = std::size_t(kv_heads) * std::size_t(sequences);
                const std::size_t copies = options.checkpoints ? 2 : 1;
                if (!config.full_attention[i]) {
                    needed += copies * std::size_t(ring) * f16_row * heads;
                }
                if (config.full_attention[i] && kv.sealed() && kv_heads > 0) {
                    needed += copies * models::SealedSequences::edge_bytes(geometry()) *
                              std::size_t(sequences);
                }
            }
            std::size_t planned_host_bytes = 0;
            if (mean_kv && kv_heads > 0) {
                const std::size_t heads = std::size_t(kv_heads) * std::size_t(sequences);
                planned_host_bytes = std::size_t(13) * std::size_t(global_slots) * full_row * heads;
                if (planned_host_bytes > options.kv_host_bytes) {
                    throw InsufficientMemory(
                        "Muse Glimmer KVMem Mean-K host KV needs " +
                        std::to_string(planned_host_bytes >> 20) + " MiB, above --kvmem-host-mib " +
                        std::to_string(options.kv_host_bytes >> 20) + " MiB");
                }
                needed += std::size_t(13) * std::size_t(route_decode_slots) * 2 * kv_heads * row_f16;
            }
            needed += std::size_t(prefill_ring) * 2 * kv_heads * row_f16;
            if (options.dflash2 && root()) {
                needed += dspine::Runtime::planned_bytes(*model.dflash2_config(), *model.dflash2(),
                                                         DType::FP32, spine_options());
                needed += dflash_shortlist_bytes;
            }
            needed += media_io_bytes;
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            // The auto tier keeps a little extra device memory free beside the graph reserve:
            // host-staged layers are cheap now, while a device running near its limit slows down
            // under WDDM's memory management.
            const std::size_t auto_slack =
                options.kv_host_auto ? std::size_t(128) << 20 : std::size_t(0);
            const std::size_t reserve = std::max(
                start_reserve(), workspace_bytes + launch_reserve() + auto_slack);
            const std::size_t chunk_slots =
                std::size_t(round_up(std::max<std::uint32_t>(options.prefill_chunk, 1U), 256));
            const auto prompt_block_bytes = [&](std::size_t slots) -> std::size_t {
                std::size_t bytes = 0;
                if (!kv.sealed() && kv_heads > 0) {
                    bytes += windowed_prefill
                                 ? std::size_t(options.prefill_chunk) * prefill_stage_slots * 2
                                 : std::size_t(options.prefill_chunk) * slots * 2;
                }
                if (kv_heads > 0 && (kv.quantized() || host_kv_requested || mean_kv)) {
                    const std::size_t stage_slots = windowed_prefill ? prefill_stage_slots : slots;
                    bytes += stage_slots * std::size_t(kv_heads) * f16_row;
                }
                return bytes;
            };
            const auto alias_codes_for = [&](std::size_t slots, int count) -> bool {
                if (!kv.quantized() || kv_heads <= 0 || count <= 0 ||
                    !(kv.quantized() || host_kv_requested || mean_kv)) {
                    return false;
                }
                const std::size_t area = std::size_t(kv_heads) * slots * row_f16;
                const std::size_t code_k = std::size_t(count) * std::size_t(kv_heads) *
                                           std::size_t(global_slots) *
                                           std::size_t(kv_code_bytes(kv.key));
                const std::size_t code_v = std::size_t(count) * std::size_t(kv_heads) *
                                           std::size_t(global_slots) *
                                           std::size_t(kv_code_bytes(kv.value));
                return code_k <= area && code_v <= area;
            };
            const auto host_stage_for = [&](std::size_t slots, int count) -> std::size_t {
                if (count <= 0 || kv_heads <= 0) { return 0; }
                if (kv.quantized() && alias_codes_for(slots, count)) {
                    return std::size_t(count) * std::size_t(kv_heads) *
                           std::size_t(global_slots) *
                           std::size_t(kv_scale_bytes(kv.key) + kv_scale_bytes(kv.value));
                }
                return std::size_t(count) * full_stage_bytes;
            };
            const std::size_t global_prompt_slots =
                windowed_prefill ? prefill_stage_slots : std::size_t(global_slots);
            std::size_t chosen_slots   = global_prompt_slots;
            std::size_t chosen_prompt  = 0;
            std::size_t chosen_host    = 0;
            int chosen_host_slots      = 0;
            bool chosen_bounded        = false;
            bool chosen                = false;
            bool chosen_all_device     = false;
            if (host_kv_requested && kv_heads > 0 && !windowed_prefill) {
                const std::size_t full_prompt = prompt_block_bytes(std::size_t(global_slots));
                if (options.kv_host_auto) {
                    const std::size_t all_device =
                        needed + full_prompt + std::size_t(full_layer_count) * full_layer_bytes;
                    if (all_device + reserve <= free_bytes) {
                        chosen_slots      = std::size_t(global_slots);
                        chosen_prompt     = full_prompt;
                        chosen_host_slots = 0;
                        chosen_host       = 0;
                        chosen_bounded    = false;
                        chosen            = true;
                        chosen_all_device = true;
                        device_full_layers = full_layer_count;
                        needed            = all_device;
                    }
                }
                if (!chosen) {
                    // A full staged prompt with two or one staging slot.
                    for (int hst = (full_layer_count > 0 ? 2 : 0); hst >= 0; --hst) {
                        if (full_layer_count == 0 && hst != 0) { continue; }
                        const std::size_t hb = host_stage_for(std::size_t(global_slots), hst);
                        if (needed + full_prompt + hb + reserve <= free_bytes) {
                            chosen_slots      = std::size_t(global_slots);
                            chosen_prompt     = full_prompt;
                            chosen_host_slots = hst;
                            chosen_host       = hb;
                            chosen_bounded    = false;
                            chosen            = true;
                            break;
                        }
                    }
                }
                if (!chosen) {
                    // Not enough room for a full-context prompt mask and F16 stage: bound their
                    // capacity and let longer prompt pieces attend the quantized planes directly.
                    const std::size_t min_slots =
                        std::min<std::size_t>(std::size_t(global_slots), chunk_slots);
                    const int max_hst = full_layer_count > 0 ? 2 : 0;
                    std::array<std::size_t, 3> max_caps{};
                    const std::size_t top = std::size_t(global_slots) > 256
                                                ? std::size_t(global_slots) - 256
                                                : 0;
                    for (int hst = 0; hst <= max_hst; ++hst) {
                        for (std::size_t cap = top; cap >= min_slots; cap -= 256) {
                            if (needed + prompt_block_bytes(cap) + host_stage_for(cap, hst) +
                                    reserve <=
                                free_bytes) {
                                max_caps[std::size_t(hst)] = cap;
                                break;
                            }
                            if (cap < min_slots + 256) { break; }
                        }
                    }
                    int best_hst = -1;
                    for (int hst = max_hst; hst >= 0; --hst) {
                        if (max_caps[std::size_t(hst)] >= 65536) {
                            best_hst = hst;
                            break;
                        }
                    }
                    if (best_hst < 0) {
                        for (int hst = 0; hst <= max_hst; ++hst) {
                            if (max_caps[std::size_t(hst)] == 0) { continue; }
                            if (best_hst < 0 ||
                                max_caps[std::size_t(hst)] >
                                    max_caps[std::size_t(best_hst)] ||
                                (max_caps[std::size_t(hst)] ==
                                     max_caps[std::size_t(best_hst)] &&
                                 hst > best_hst)) {
                                best_hst = hst;
                            }
                        }
                    }
                    if (best_hst >= 0) {
                        const std::size_t cap = max_caps[std::size_t(best_hst)];
                        chosen_slots          = cap;
                        chosen_prompt         = prompt_block_bytes(cap);
                        chosen_host_slots     = best_hst;
                        chosen_host           = host_stage_for(cap, best_hst);
                        chosen_bounded        = true;
                        chosen                = true;
                    }
                }
                if (chosen && !chosen_all_device) {
                    needed += chosen_prompt + chosen_host;
                    if (!options.kv_host_vmm) {
                        const std::size_t fixed = needed;
                        device_full_layers      = 0;
                        if (full_layer_bytes > 0 && fixed + reserve <= free_bytes) {
                            const std::size_t fit =
                                (free_bytes - reserve - fixed) / full_layer_bytes;
                            const int max_device = full_layer_count > 0 ? full_layer_count - 1 : 0;
                            device_full_layers = int(
                                std::min<std::size_t>(fit, std::size_t(max_device)));
                        }
                        needed = fixed + std::size_t(device_full_layers) * full_layer_bytes;
                    }
                }
            } else {
                chosen_prompt = prompt_block_bytes(chosen_slots);
                needed += chosen_prompt;
                chosen = true;
                if (kv_heads > 0 && !pooled && !mean_kv) {
                    device_full_layers = full_layer_count;
                    needed += std::size_t(full_layer_count) * full_layer_bytes;
                }
            }
            if (!chosen) {
                chosen_slots  = global_prompt_slots;
                chosen_prompt = prompt_block_bytes(chosen_slots);
                needed += chosen_prompt;
            }
            prompt_alloc_slots = chosen_slots;
            bounded_prompt = chosen_bounded;
            host_stage_count = chosen_host_slots;
            if (needed + reserve > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the KV cache, checkpoints, prompt buffers and drafter state of " +
                    std::to_string(sequences) + " sequence(s) of " +
                    std::to_string(options.max_context) + " tokens need " +
                    std::to_string(needed >> 20) + " MiB beside " + std::to_string(reserve >> 20) +
                    " MiB for the workspace and CUDA graphs, and " +
                    std::to_string(free_bytes >> 20) +
                    " MiB are free after the weights; lower --max-concurrency, --max-context or "
                    "--kv-page-budget");
            }
            if (pooled) {
                pages = std::make_unique<KvPagePool>(page_budget, device_id,
                                                     options.sequences, 256);
                if (options.kv_host_bytes != 0) {
                    pages->set_host_granules(
                        static_cast<std::size_t>(options.kv_host_bytes / pages->page_bytes()));
                }
            }
            if (planned_host_bytes != 0) {
                host_planes = std::make_unique<HostPlanes>(options.kv_host_bytes,
                                                           planned_host_bytes);
                std::fprintf(stderr, "Glimmer KVMem: host mapped %.0f MiB (%lld bytes)\n",
                             double(planned_host_bytes) / 1048576.0,
                             static_cast<long long>(planned_host_bytes));
            }
        }
        // With --muse-kv-resident auto, spread the Host-VMM layers over the full-attention layers
        // instead of putting them all at the end: the two staging slots can then stream prefixes
        // through the whole decode, hidden under the VRAM layers' compute, rather than stalling
        // behind a run of consecutive Host layers.
        std::vector<bool> host_full(std::size_t(std::max(0, full_layer_count)), false);
        if (host_kv_requested && kv_heads > 0 && full_layer_count > 0) {
            const int host_layers = full_layer_count - device_full_layers;
            if (host_layers >= full_layer_count) {
                std::fill(host_full.begin(), host_full.end(), true);
            } else if (host_layers > 0) {
                host_full.assign(std::size_t(full_layer_count), true);
                const int device_layers = full_layer_count - host_layers;
                const int lead          = std::min(2, device_layers);
                for (int i = 0; i < lead; ++i) { host_full[std::size_t(i)] = false; }
                const int remaining_device = device_layers - lead;
                const int span             = host_layers + remaining_device;
                for (int k = 1; k <= remaining_device; ++k) {
                    int at = lead + (k * span) / (remaining_device + 1);
                    while (at < full_layer_count && !host_full[std::size_t(at)]) { ++at; }
                    if (at < full_layer_count) { host_full[std::size_t(at)] = false; }
                }
            }
        }
        int full_seen = 0;
        for (LayerPlan& p : layers) {
            if (p.full && kv_heads > 0) {
                p.host_kv = host_kv_requested && full_seen < full_layer_count &&
                            host_full[std::size_t(full_seen)];
                ++full_seen;
            }
            if (kv_heads == 0) {
                // A rank past the KV heads: no cache, no checkpoint.
            } else if (p.full && kv.quantized()) {
                // A row per (sequence, KV head) in each of the four areas, as the F16 caches.
                const auto plane = [&](KvArea& codes, KvArea& scales, KvCoding coding,
                                       bool rotated) {
                    const std::size_t code = kv_code_bytes(coding), scale = kv_scale_bytes(coding);
                    const bool host_area = p.full && !mean_kv && p.host_kv && pages == nullptr;
                    codes  = KvArea(std::size_t(sequences), kv_heads, std::size_t(p.slots) * code,
                                    code, p.full && !mean_kv ? pages.get() : nullptr,
                                    host_area,
                                    device_id, p.full && mean_kv ? host_planes.get() : nullptr);
                    scales = KvArea(std::size_t(sequences), kv_heads,
                                    std::size_t(p.slots) * scale, scale,
                                    p.full && !mean_kv ? pages.get() : nullptr,
                                    host_area,
                                    device_id, p.full && mean_kv ? host_planes.get() : nullptr);
                    kv_bytes += codes.fixed_bytes() + scales.fixed_bytes();
                    host_kv_bytes += codes.host_bytes() + scales.host_bytes();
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
                                          sealed.position_bytes(values), pages.get(), false, device_id);
                    kv_bytes += area.fixed_bytes();
                }
                p.edges = DeviceBuffer(sealed.edge_bytes() * std::size_t(sequences));
                p.edges.fill(0);
                kv_bytes += p.edges.bytes;
            } else {
                for (KvArea* area : {&p.k, &p.v}) {
                    *area = KvArea(std::size_t(sequences), kv_heads,
                                    std::size_t(p.head_stride) * sizeof(__half), row_f16,
                                    p.full && !mean_kv ? pages.get() : nullptr,
                                    p.full && p.host_kv && pages == nullptr, device_id,
                                    p.full && mean_kv ? host_planes.get() : nullptr);
                    kv_bytes += area->fixed_bytes();
                    host_kv_bytes += area->host_bytes();
                }
            }
            if (options.checkpoints && kv_heads > 0) {
                // Sized up front with the cache, so a configuration that cannot hold them is
                // refused at startup instead of failing a request's first checkpoint.
                for (const auto& rings : ring_buffers(p, 0)) {
                    p.checkpoint.emplace_back(rings.second * std::size_t(sequences));
                    kv_bytes += p.checkpoint.back().bytes;
                }
            }
        }
        host_kv_layers.clear();
        for (std::size_t li = 0; li < layers.size(); ++li) {
            if (layers[li].host_kv) { host_kv_layers.push_back(li); }
        }
        if (pages) {
            // Each sequence's rows of every full block's areas, now that they hold their places.
            for (LayerPlan& p : layers) {
                for (const KvArea* a : full_areas(p)) {
                    auto& area = const_cast<KvArea&>(*a);
                    if (!area.region) { continue; }
                    for (std::uint32_t o = 0; o < options.sequences; ++o) {
                        pages->add(o, area.region, std::size_t(o) * area.rows * area.row_bytes,
                                   std::uint32_t(area.rows), area.row_bytes, area.position_bytes,
                                   std::uint32_t(area.row_bytes / area.position_bytes));
                    }
                }
            }
            pages->require_sequence("Muse Glimmer");
            kv_bytes += std::uint64_t(pages->pages()) * pages->page_bytes();
        }
        for (LayerPlan& p : layers) {
            if (!p.host_kv) { continue; }
            for (const KvArea* area : full_areas(p)) {
                auto& host_area = const_cast<KvArea&>(*area);
                if (!host_area.region.map(0, host_area.bytes, stream)) {
                    throw InsufficientMemory("Muse Glimmer: failed to map Host-VMM global KV");
                }
                // Host-backed KV has no initialized content at startup, so the first attention
                // call must stage the whole prefix (including any positions omitted by a short
                // prompt chunk's capped prefill workspace).
            }
        }
        if (kv_heads > 0 &&
            (kv.quantized() || !host_kv_layers.empty() || mean_kv)) {
            for (KvArea* area : {&full_stage_k, &full_stage_v}) {
                *area = KvArea(1, kv_heads, prompt_alloc_slots * row_f16, row_f16);
            }
        }
        if (!host_kv_layers.empty() && kv_heads > 0) {
            const std::size_t slots = std::size_t(global_slots);
            const int stage_slots   = host_stage_count;
            const auto add_owned = [&](std::size_t bytes) -> void* {
                host_stage_owned.push_back(std::make_unique<DeviceBuffer>(bytes));
                host_staging_bytes += bytes;
                kv_bytes += bytes;
                return host_stage_owned.back()->p;
            };
            if (stage_slots > 0 && kv.quantized()) {
                const std::size_t code_k = kv_code_bytes(kv.key);
                const std::size_t scale_k = kv_scale_bytes(kv.key);
                const std::size_t code_v = kv_code_bytes(kv.value);
                const std::size_t scale_v = kv_scale_bytes(kv.value);
                const std::size_t code_plane_k =
                    std::size_t(kv_heads) * slots * code_k;
                const std::size_t code_plane_v =
                    std::size_t(kv_heads) * slots * code_v;
                const bool alias_codes =
                    full_stage_k.p != nullptr && full_stage_v.p != nullptr &&
                    std::size_t(stage_slots) * code_plane_k <= full_stage_k.bytes &&
                    std::size_t(stage_slots) * code_plane_v <= full_stage_v.bytes;
                const std::size_t scales_per_slot =
                    std::size_t(kv_heads) * slots * (scale_k + scale_v);
                void* scale_base = nullptr;
                if (alias_codes) {
                    const std::size_t bytes = std::size_t(stage_slots) * scales_per_slot;
                    host_stage_extra = DeviceBuffer(bytes);
                    host_staging_bytes += bytes;
                    kv_bytes += bytes;
                    scale_base = host_stage_extra.p;
                }
                for (int slot = 0; slot < stage_slots; ++slot) {
                    auto stage = std::make_unique<HostKvStage>();
                    if (alias_codes) {
                        stage->k_codes = static_cast<std::uint8_t*>(full_stage_k.p) +
                                         std::size_t(slot) * code_plane_k;
                        stage->v_codes = static_cast<std::uint8_t*>(full_stage_v.p) +
                                         std::size_t(slot) * code_plane_v;
                        auto* scales = static_cast<std::uint8_t*>(scale_base) +
                                       std::size_t(slot) * scales_per_slot;
                        stage->k_scales = scales;
                        stage->v_scales = scales + std::size_t(kv_heads) * slots * scale_k;
                    } else {
                        stage->k_codes = add_owned(code_plane_k);
                        stage->v_codes = add_owned(code_plane_v);
                        stage->k_scales = add_owned(std::size_t(kv_heads) * slots * scale_k);
                        stage->v_scales = add_owned(std::size_t(kv_heads) * slots * scale_v);
                    }
                    const auto make_view = [&](void* codes_p, void* scales_p,
                                               std::size_t code_bytes, std::size_t scale_bytes,
                                               KvCoding coding, bool rotated) {
                        KvPlaneView view;
                        view.codes      = static_cast<std::uint8_t*>(codes_p);
                        view.scales     = static_cast<std::uint8_t*>(scales_p);
                        view.code_row   = std::int64_t(code_bytes);
                        view.scale_row  = std::int64_t(scale_bytes);
                        view.code_head  = std::int64_t(slots * code_bytes);
                        view.scale_head = std::int64_t(slots * scale_bytes);
                        view.code_seq   = view.code_head * kv_heads;
                        view.scale_seq  = view.scale_head * kv_heads;
                        view.coding     = coding;
                        view.rotated    = rotated;
                        return view;
                    };
                    stage->k_plane = make_view(stage->k_codes, stage->k_scales, code_k, scale_k,
                                               kv.key, kv.rotated_keys);
                    stage->v_plane = make_view(stage->v_codes, stage->v_scales, code_v, scale_v,
                                               kv.value, false);
                    host_kv_stages.push_back(std::move(stage));
                }
            } else if (stage_slots > 0) {
                const std::size_t plane_bytes =
                    std::size_t(kv_heads) * slots * row_f16;
                for (int slot = 0; slot < stage_slots; ++slot) {
                    auto stage = std::make_unique<HostKvStage>();
                    stage->k = add_owned(plane_bytes);
                    stage->v = add_owned(plane_bytes);
                    host_kv_stages.push_back(std::move(stage));
                }
            }
            if (stage_slots > 0) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&host_copy_stream, cudaStreamNonBlocking));
                host_layer_ready.assign(host_kv_layers.size(), nullptr);
                host_layer_done.assign(host_kv_layers.size(), nullptr);
                for (std::size_t h = 0; h < host_kv_layers.size(); ++h) {
                    CUDA_CHECK(
                        cudaEventCreateWithFlags(&host_layer_ready[h], cudaEventDisableTiming));
                    CUDA_CHECK(
                        cudaEventCreateWithFlags(&host_layer_done[h], cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventCreateWithFlags(&host_fork_event, cudaEventDisableTiming));
                if (kv.quantized()) {
                    CUDA_CHECK(
                        cudaEventCreateWithFlags(&prefill_stage_ready, cudaEventDisableTiming));
                    CUDA_CHECK(
                        cudaEventCreateWithFlags(&prefill_stage_free, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventRecord(prefill_stage_free, stream));
                }
            }
            const std::size_t per_layer =
                std::size_t(global_slots) * full_row_bytes() * std::size_t(kv_heads);
            std::fprintf(stderr,
                         "Muse Glimmer: KV residency: %zu/%d full layers in VRAM, %zu in Host VMM "
                         "(host %.0f MiB, staging %.0f MiB, decode slots %d, prompt cap %zu)\n",
                         std::size_t(full_layer_count) - host_kv_layers.size(), full_layer_count,
                         host_kv_layers.size(),
                         double(host_kv_layers.size() * per_layer) / 1048576.0,
                         double(host_staging_bytes) / 1048576.0, stage_slots,
                         prompt_alloc_slots);
        }
        if (kv_heads > 0) {
            const std::size_t staging = std::size_t(prefill_ring) * kv_heads * row_f16;
            staging_k = DeviceBuffer(staging);
            staging_v = DeviceBuffer(staging);
            staging_k.fill(0);
            staging_v.fill(0);
            kv_bytes += 2 * staging;
            if (!kv.sealed()) {
                mask_full = KvArea(1, 1,
                                   std::size_t(options.prefill_chunk) * prompt_alloc_slots * 2,
                                   std::size_t(options.prefill_chunk) * 2);
            }
            if (mean_kv) {
                const std::size_t res_bytes =
                    std::size_t(route_decode_slots) * std::size_t(kv_heads) * row_f16;
                for (LayerPlan& p : layers) {
                    if (!p.full) continue;
                    p.res_k = DeviceBuffer(res_bytes);
                    p.res_v = DeviceBuffer(res_bytes);
                    p.res_k.fill(0);
                    p.res_v.fill(0);
                    kv_bytes += 2 * res_bytes;
                }
            }
        }
        {
            std::vector<std::int32_t> identity(decode_rows());
            std::iota(identity.begin(), identity.end(), 0);
            d_identity = DeviceBuffer(identity.size() * 4);
            d_identity.copy_from_host(identity.data(), identity.size() * 4);
            if (kv.sealed()) {
                std::vector<std::int32_t> slots(
                    staging_rows());
                for (std::size_t i = 0; i < slots.size(); ++i) {
                    slots[i] = std::int32_t(i) * kv_heads;
                }
                d_row_slots = DeviceBuffer(slots.size() * 4);
                d_row_slots.copy_from_host(slots.data(), slots.size() * 4);
            }
        }
        // Both KV heads on one device: pairs, unless the card's profile keeps single rows.
        if (team == nullptr && kv.key == KvCoding::Int8G64 && kv.value == KvCoding::Int8G64) {
            for (const int rows : {8, 16}) {
                paired_rows[rows / 16] =
                    ops::device_route_schedule("muse_paired_rows/int8", rows) != "single";
            }
        }
        const std::size_t rows = staging_rows();
        d_tokens    = DeviceBuffer(rows * 4);
        d_positions = DeviceBuffer(rows * 4);
        d_sequences = DeviceBuffer(rows * 4);
        if (options.lora) { d_sequences.fill(); }
        d_slots     = DeviceBuffer(rows * 4);
        d_starts    = DeviceBuffer(rows * 4);
        h_staging   = std::make_unique<PinnedHostBuffer>(kStagingRegions * rows * 4);
        staged      = team != nullptr ? std::make_unique<CudaCompletionEvent>(device.rank(rank))
                                      : std::make_unique<CudaCompletionEvent>(device);
        if (root()) { logits_bf16 = DeviceBuffer(std::size_t(vocab) * kMaxLogitRows * 2); }
        {
            std::size_t free_bytes = 0, total_bytes = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            if (workspace_bytes + launch_reserve() > free_bytes) {
                throw InsufficientMemory(
                    "Muse Glimmer: the workspace of " + std::to_string(workspace_bytes >> 20) +
                    " MiB and " + std::to_string(launch_reserve() >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading need more than the " +
                    std::to_string(free_bytes >> 20) +
                    " MiB free after the caches; lower --max-concurrency, --max-context or "
                    "--prefill-chunk");
            }
        }
        workspace = std::make_unique<WorkspaceArena>(workspace_bytes);
        if (options.dflash2 && root()) { make_spine(); }
        if (receives_media) { media_io = DeviceBuffer(media_io_bytes); }
        if (tower) {
            for (Media& m : media) { m.timer.emplace(device, stream); }
        }
    }

    ~Impl() {
        ninfer::wait_for_stream(stream);
        if (host_copy_stream != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(host_copy_stream));
            CUDA_CHECK(cudaStreamDestroy(host_copy_stream));
            host_copy_stream = nullptr;
        }
        const auto destroy_event = [](cudaEvent_t& event) {
            if (event != nullptr) {
                CUDA_CHECK(cudaEventDestroy(event));
                event = nullptr;
            }
        };
        for (cudaEvent_t& event : host_layer_ready) { destroy_event(event); }
        for (cudaEvent_t& event : host_layer_done) { destroy_event(event); }
        destroy_event(host_fork_event);
        destroy_event(prefill_stage_ready);
        destroy_event(prefill_stage_free);
        if (pinned_query) { CUDA_CHECK(cudaFreeHost(pinned_query)); }
        if (sum_host) { CUDA_CHECK(cudaFreeHost(sum_host)); }
    }

    void set_query_tokens(std::uint32_t begin, std::uint32_t count) {
        query_begin = begin;
        query_count = count;
        for (auto& rows : query_rows) rows.clear();
        std::fill(query_counts.begin(), query_counts.end(), 0u);
    }

    static constexpr std::uint32_t kKeepPageTokens = 64;

    void clear_keep_pages() {
        keep_system_pages.clear();
        keep_tool_pages.clear();
        keep_task_pages.clear();
        keep_brief_pages.clear();
        keep_sink_pages.clear();
        sticky_pages.clear();
    }

    // --kvmem-keep: structural pages of the current prompt -- the system preamble, declared tool
    // definitions and recent tool messages, the task query, the first user brief and the dynamic
    // sink before the first user turn. Caps follow the Qwen KVMem keep policy.
    void retain_prompt_spans(const qwen3_5::PreparedPromptData& prompt) {
        clear_keep_pages();
        if (!options.kvmem_keep) { return; }
        const std::uint32_t total_pages =
            std::uint32_t((prompt.token_ids.size() + kKeepPageTokens - 1) / kKeepPageTokens);
        if (total_pages == 0) { return; }
        const std::uint32_t keep = std::uint32_t(mean_pages);
        if (!keep) { return; }
        // A template that exposes no separate tools region (Muse renders the tool definitions
        // inside the system preamble) gets the 10% + 40% system/tools share for that preamble.
        const std::uint32_t system_cap =
            prompt.tools_region ? std::max(1U, keep * 10U / 100U)
                                : std::max(1U, keep * 50U / 100U);
        const std::uint32_t tool_cap   = std::max(1U, keep * 40U / 100U);
        const std::uint32_t task_cap   = std::max(1U, keep * 5U / 100U);
        const std::uint32_t brief_cap  = std::max(1U, keep * 3U / 100U);
        const auto span_pages = [&](const qwen3_5::TokenSpan& span, std::uint32_t cap,
                                    bool pin_tail, std::vector<std::uint32_t>& pages) {
            if (span.count == 0 || cap == 0) { return; }
            const std::uint64_t token_end = std::min<std::uint64_t>(
                static_cast<std::uint64_t>(span.begin) + span.count, prompt.token_ids.size());
            if (token_end <= span.begin) { return; }
            const std::uint32_t first = static_cast<std::uint32_t>(span.begin) / kKeepPageTokens;
            const std::uint32_t last = static_cast<std::uint32_t>(
                (token_end + kKeepPageTokens - 1U) / kKeepPageTokens);
            if (last <= first) { return; }
            if (last - first <= cap) {
                for (auto page = first; page < last; ++page) pages.push_back(page);
                return;
            }
            if (!pin_tail) {
                for (auto page = first; page < first + cap; ++page) pages.push_back(page);
                return;
            }
            pages.push_back(first);
            const std::uint32_t tail_begin = last - (cap - 1U);
            for (auto page = tail_begin; page < last; ++page) pages.push_back(page);
        };
        const std::uint32_t first_user =
            prompt.first_user_region ? prompt.first_user_region->begin
                                     : static_cast<std::uint32_t>(prompt.token_ids.size());
        qwen3_5::TokenSpan system_span{0, 0};
        if (prompt.tools_region) {
            const std::uint32_t tools_begin = prompt.tools_region->begin;
            const std::uint32_t tools_end =
                static_cast<std::uint32_t>(prompt.tools_region->begin + prompt.tools_region->count);
            if (tools_begin <= kKeepPageTokens && tools_end < first_user) {
                system_span = qwen3_5::TokenSpan{tools_end, first_user - tools_end};
            } else if (tools_begin > 0) {
                system_span = qwen3_5::TokenSpan{0, std::min(tools_begin, first_user)};
            }
        } else if (first_user > 0) {
            system_span = qwen3_5::TokenSpan{0, first_user};
        }
        span_pages(system_span, system_cap, false, keep_system_pages);
        if (prompt.tools_region) { span_pages(*prompt.tools_region, tool_cap, true, keep_tool_pages); }
        const std::uint32_t tool_error_cap    = std::max(1U, keep * 3U / 100U);
        const std::uint32_t tool_mutation_cap = std::max(1U, keep * 3U / 100U);
        const std::uint32_t tool_example_cap  = std::max(1U, keep * 8U / 100U);
        const auto add_tool_kind = [&](qwen3_5::PreparedPromptData::ToolMessageKind kind,
                                       std::uint32_t cap, std::size_t limit) {
            if (limit == 0 || cap == 0) { return; }
            std::vector<const qwen3_5::PreparedPromptData::ToolMessageSpan*> selected;
            for (auto it = prompt.memory_tool_messages.rbegin();
                 it != prompt.memory_tool_messages.rend() && selected.size() < limit; ++it) {
                if (it->kind == kind) { selected.push_back(&*it); }
            }
            if (selected.empty()) { return; }
            const std::uint32_t per_message_cap =
                std::max(1U, cap / static_cast<std::uint32_t>(selected.size()));
            for (const auto* entry : selected) {
                span_pages(entry->span, per_message_cap, true, keep_tool_pages);
            }
        };
        add_tool_kind(qwen3_5::PreparedPromptData::ToolMessageKind::Error, tool_error_cap,
                      options.kvmem_tool_recent_errors);
        add_tool_kind(qwen3_5::PreparedPromptData::ToolMessageKind::Mutation, tool_mutation_cap,
                      options.kvmem_tool_recent_mutations);
        {
            std::vector<const qwen3_5::PreparedPromptData::ToolMessageSpan*> selected;
            std::unordered_set<std::string> seen_success;
            for (auto it = prompt.memory_tool_successes.rbegin();
                 it != prompt.memory_tool_successes.rend() &&
                 selected.size() < options.kvmem_tool_recent_successes; ++it) {
                const std::string key = it->tool_name + "\n" + it->file_key;
                if (!it->file_key.empty() && !seen_success.insert(key).second) { continue; }
                selected.push_back(&*it);
            }
            if (!selected.empty()) {
                const std::uint32_t tool_success_cap = std::max(1U, keep * 4U / 100U);
                const std::uint32_t per_success_cap =
                    std::max(1U, tool_success_cap / static_cast<std::uint32_t>(selected.size()));
                for (const auto* entry : selected) {
                    span_pages(entry->span, per_success_cap, true, keep_tool_pages);
                }
            }
        }
        {
            std::vector<const qwen3_5::PreparedPromptData::ToolMessageSpan*> selected;
            std::unordered_set<std::string> seen_read_files;
            for (auto it = prompt.memory_tool_messages.rbegin();
                 it != prompt.memory_tool_messages.rend() &&
                 selected.size() < options.kvmem_tool_recent_messages; ++it) {
                if (it->kind != qwen3_5::PreparedPromptData::ToolMessageKind::Call &&
                    it->kind != qwen3_5::PreparedPromptData::ToolMessageKind::Result &&
                    it->kind != qwen3_5::PreparedPromptData::ToolMessageKind::Read) {
                    continue;
                }
                if (it->kind == qwen3_5::PreparedPromptData::ToolMessageKind::Read &&
                    !it->file_key.empty() &&
                    !seen_read_files.insert(it->file_key).second) {
                    continue;
                }
                selected.push_back(&*it);
            }
            if (!selected.empty()) {
                const std::uint32_t per_message_cap =
                    std::max(1U, tool_example_cap / static_cast<std::uint32_t>(selected.size()));
                for (const auto* entry : selected) {
                    span_pages(entry->span, per_message_cap, true, keep_tool_pages);
                }
            }
        }
        if (prompt.memory_query) { span_pages(*prompt.memory_query, task_cap, true, keep_task_pages); }
        if (prompt.first_user_region) {
            span_pages(*prompt.first_user_region, brief_cap, true, keep_brief_pages);
        }
        const std::uint32_t sink_cap = std::max(1U, keep * 10U / 100U);
        const std::uint32_t first_user_page =
            first_user > 0 ? static_cast<std::uint32_t>(first_user / kKeepPageTokens)
                           : total_pages;
        const std::uint32_t sink_end = std::min({first_user_page, total_pages, sink_cap});
        for (std::uint32_t page = 0; page < sink_end; ++page) keep_sink_pages.push_back(page);
        const auto normalize = [total_pages](std::vector<std::uint32_t>& pages) {
            std::erase_if(pages, [total_pages](std::uint32_t page) { return page >= total_pages; });
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        };
        normalize(keep_system_pages);
        normalize(keep_tool_pages);
        normalize(keep_task_pages);
        normalize(keep_brief_pages);
        normalize(keep_sink_pages);
        if (std::getenv("GLIMMER_AUDIT_KEEP")) {
            std::fprintf(stderr,
                         "GLIMMER_KEEP system=%zu tools=%zu task=%zu brief=%zu sink=%zu pages=%u\n",
                         keep_system_pages.size(), keep_tool_pages.size(),
                         keep_task_pages.size(), keep_brief_pages.size(),
                         keep_sink_pages.size(), total_pages);
        }
    }

    // --kvmem-keep: pages selection must keep beyond the selector's fixed sink and recent bands,
    // capped at 70% of the budget so retrieval and recent pages still have room.
    std::vector<std::uint32_t> keep_mandatory_pages(std::uint32_t blocks,
                                                    std::uint32_t budget) const {
        std::vector<std::uint32_t> out;
        if (!options.kvmem_keep || blocks == 0 || budget == 0) { return out; }
        const std::uint32_t sink = std::min(selector_config.sink_blocks, budget);
        const std::uint32_t recent = std::min(selector_config.recent_blocks, budget - sink);
        const std::uint32_t structural_cap = budget * 70U / 100U;
        if (sink + recent >= structural_cap) { return out; }
        const std::uint32_t room = std::min(budget - sink - recent,
                                            structural_cap - sink - recent);
        if (room == 0) { return out; }
        std::vector<std::uint8_t> used(blocks, 0);
        for (std::uint32_t page = 0; page < sink && page < blocks; ++page) { used[page] = 1; }
        const auto add = [&](const std::vector<std::uint32_t>& pages, bool newest) {
            if (out.size() >= room) { return; }
            std::vector<std::uint32_t> pending;
            for (const std::uint32_t page : pages) {
                if (page < blocks && !used[page]) { pending.push_back(page); }
            }
            std::sort(pending.begin(), pending.end());
            pending.erase(std::unique(pending.begin(), pending.end()), pending.end());
            const std::size_t left = room - out.size();
            if (pending.size() > left) {
                if (newest) {
                    pending.erase(pending.begin(),
                                  pending.end() - static_cast<std::ptrdiff_t>(left));
                } else {
                    pending.resize(left);
                }
            }
            for (const std::uint32_t page : pending) {
                used[page] = 1;
                out.push_back(page);
            }
        };
        add(keep_sink_pages, false);
        add(keep_system_pages, false);
        add(keep_tool_pages, false);
        add(keep_task_pages, true);
        add(keep_brief_pages, false);
        std::sort(out.begin(), out.end());
        return out;
    }

    // Without a proven Query, keep the selector's sink/recent bands and structural keep pages,
    // then fill the rest of the budget with the newest pages instead of only the oldest pages.
    std::vector<std::uint32_t> keep_fallback_pages(std::uint32_t blocks,
                                                   std::uint32_t budget) const {
        std::vector<std::uint32_t> pages;
        if (blocks == 0 || budget == 0) { return pages; }
        pages.reserve(budget);
        std::vector<std::uint8_t> used(blocks, 0);
        const auto add = [&](std::uint32_t page) {
            if (page < blocks && !used[page] && pages.size() < budget) {
                used[page] = 1;
                pages.push_back(page);
            }
        };
        const std::uint32_t sink = std::min(selector_config.sink_blocks, budget);
        for (std::uint32_t page = 0; page < sink; ++page) { add(page); }
        for (const std::uint32_t page : keep_sink_pages) { add(page); }
        const std::uint32_t recent = std::min(selector_config.recent_blocks, blocks);
        for (std::uint32_t i = 0; i < recent; ++i) { add(blocks - 1 - i); }
        for (const std::uint32_t page : keep_system_pages) { add(page); }
        for (const std::uint32_t page : keep_tool_pages) { add(page); }
        for (const std::uint32_t page : keep_task_pages) { add(page); }
        for (const std::uint32_t page : keep_brief_pages) { add(page); }
        for (std::uint32_t page = blocks; page > 0 && pages.size() < budget; --page) {
            add(page - 1);
        }
        std::sort(pages.begin(), pages.end());
        return pages;
    }

    // Decode pressure: keep the sink, structural keep pages (at most 70% of the budget), and then
    // the newest active pages up to the budget.
    std::vector<std::uint32_t> keep_decode_pages(std::uint32_t blocks, std::uint32_t budget,
                                                 const std::vector<std::uint32_t>& active) const {
        std::vector<std::uint32_t> pages;
        if (blocks == 0 || budget == 0) { return pages; }
        pages.reserve(budget);
        std::vector<std::uint8_t> used(blocks, 0);
        const auto add = [&](std::uint32_t page) {
            if (page < blocks && !used[page] && pages.size() < budget) {
                used[page] = 1;
                pages.push_back(page);
            }
        };
        const std::uint32_t structural_cap = budget * 70U / 100U;
        const std::uint32_t sink = std::min(selector_config.sink_blocks, budget);
        for (std::uint32_t page = 0; page < sink; ++page) { add(page); }
        const auto add_structural = [&](const std::vector<std::uint32_t>& source) {
            for (const std::uint32_t page : source) {
                if (pages.size() >= structural_cap) { break; }
                add(page);
            }
        };
        add_structural(keep_sink_pages);
        add_structural(keep_system_pages);
        add_structural(keep_tool_pages);
        add_structural(keep_task_pages);
        add_structural(keep_brief_pages);
        // Sticky hot pages first, then the newest active pages (which include the generated
        // tail) fill the rest.
        for (const std::uint32_t page : sticky_pages) {
            if (pages.size() >= budget) { break; }
            add(page);
        }
        for (auto it = active.rbegin(); it != active.rend() && pages.size() < budget; ++it) {
            add(*it);
        }
        std::sort(pages.begin(), pages.end());
        return pages;
    }

    // A new request owns a fresh logical history. Keep the allocated statistics/scorer storage but
    // reset the Mean-K index and selector so warmup or the previous prompt cannot leak into it.
    void reset_mean_state() {
        if (!mean_kv) { return; }
        clear_keep_pages();
        statistics->clear();
        selector = std::make_unique<kvmem::KvMemStore>(selector_config);
        active_pages.clear();
        prefill_carry_pages.clear();
        prefill_extra_pages.clear();
        prefill_probe_pass = false;
        prefill_next_probe = 0;
        decode_route_full = false;
        tail_page = 0;
        registered_tokens = 0;
        mean_stats_written = 0;
        decode_q_origin = 0;
        decode_q_origin_valid = false;
        decode_refresh_count = 0;
        last_prompt_hash = 0;
        have_prompt_hash = false;
        preserve_selection = false;
        resident_dirty = true;
        resident_tail_start = 0;
        query_begin = 0;
        query_count = 0;
        for (auto& rows : query_rows) rows.clear();
        std::fill(query_counts.begin(), query_counts.end(), 0u);
        std::fill(selected_ids.begin(), selected_ids.end(), 0);
        mean_ids.fill();
    }

    void capture_query(std::size_t li, int first, int t, const float* q, int width) {
        if (!mean_kv || query_count == 0) return;
        const int lo = std::max(first, int(query_begin));
        const int hi = std::min(first + t, int(query_begin + query_count));
        if (hi <= lo) return;
        const std::size_t floats = std::size_t(hi - lo) * std::size_t(width);
        if (floats > pinned_query_bytes / sizeof(float) &&
            floats > std::size_t(options.prefill_chunk) * query_heads * head_dim) return;
        CUDA_CHECK(cudaMemcpyAsync(query_host, q + std::size_t(lo - first) * width,
                                   floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto& kept = query_rows[li / 4];
        kept.insert(kept.end(), query_host, query_host + floats);
        query_counts[li / 4] += std::uint32_t(hi - lo);
    }

    [[nodiscard]] std::size_t route_words() const {
        // Verify drafts extend the resident gather buffer, not the selected+reserve route index.
        return (std::size_t(mean_pages) * 64 + std::size_t(generation_window)) / 4 + 2;
    }

    void upload_routes() {
        const std::size_t words = route_words();
        decode_route_full = mean_pages > 0 && std::uint64_t(active_pages.size()) * 64 >= 16384;
        std::fill(selected_ids.begin(), selected_ids.end(), 0);
        selected_ids[words - 1] = int(tail_page) * 64;
        int offset = 1;
        for (std::uint32_t page : active_pages) {
            for (int j = 0; j < 16; ++j) {
                if (std::size_t(offset) < words - 1) {
                    selected_ids[offset++] = int(page) * 16 + j;
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(mean_ids.p, selected_ids.data(), words * sizeof(int),
                                   cudaMemcpyHostToDevice, stream));
        resident_dirty = true;
    }

    // The prompt (and decode pressures) accumulate Mean-K sums in one device buffer per layer.
    // Only block selection needs them on the host, so copy the blocks completed since the last
    // call once instead of synchronizing after every prompt chunk or decode step.
    void materialize_mean_stats(std::uint32_t frontier) {
        if (!mean_kv) { return; }
        const std::uint32_t blocks = frontier / 64;
        if (blocks <= mean_stats_written) { return; }
        const std::uint32_t from = mean_stats_written;
        const std::uint32_t count = blocks - from;
        const std::size_t width = std::size_t(kv_heads) * head_dim;
        for (std::uint32_t layer = 0; layer < 13; ++layer) {
            CUDA_CHECK(cudaMemcpyAsync(
                sum_host + std::size_t(layer) * count * width,
                static_cast<const float*>(sum_scratch.p) +
                    (std::size_t(layer) * mean_stats_max_blocks + from) * width,
                std::size_t(count) * width * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::uint32_t layer = 0; layer < 13; ++layer) {
            for (std::uint32_t j = 0; j < count; ++j) {
                statistics->write_layer_mean_sum(
                    (from + j) * 64, 64, layer,
                    sum_host + (std::size_t(layer) * count + j) * width);
            }
        }
        mean_stats_written = blocks;
    }

    // Score the full blocks [0, blocks) with the supplied per-layer query rows, select up to the
    // budget with Mean-K, and refresh active_pages/sticky_pages. Used by the prompt probe and by
    // the decode-time refresh; the caller publishes the route (upload_routes) afterwards.
    bool apply_history_selection(std::uint32_t blocks, std::uint32_t rows_count,
                                 const std::vector<std::vector<float>>& rows_by_layer,
                                 bool from_decode) {
        const std::uint32_t budget = std::uint32_t(mean_pages);
        const std::size_t q_width = std::size_t(query_heads) * head_dim;
        const bool complete_query = rows_count > 0 && rows_by_layer.size() == 13 &&
            std::all_of(rows_by_layer.begin(), rows_by_layer.end(), [&](const auto& rows) {
                return rows.size() == std::size_t(rows_count) * q_width;
            });
        std::vector<double> page_scores;
        bool scored = false;
        if (blocks > budget && complete_query) {
            const std::vector<std::uint32_t> mandatory =
                options.kvmem_keep ? keep_mandatory_pages(blocks, budget)
                                   : std::vector<std::uint32_t>{};
            const auto stats_start = std::chrono::steady_clock::now();
            materialize_mean_stats(blocks * 64);
            const auto stats_end = std::chrono::steady_clock::now();
            const auto frame = kvmem::query_score_frame(std::uint64_t(blocks) * 64, 64, budget,
                                                        selector_config.sink_blocks,
                                                        selector_config.recent_blocks, mandatory);
            const std::vector<std::uint32_t> counts(13, rows_count);
            std::vector<const float*> rows(13);
            for (std::size_t i = 0; i < 13; ++i) rows[i] = rows_by_layer[i].data();
            const kvmem::PageQueryView view{nullptr, counts.data(), 13, rows_count,
                                            std::uint32_t(query_heads), std::uint32_t(kv_heads),
                                            std::uint32_t(head_dim), rows.data()};
            // MeanQCosine scores from per-layer sums of the query rows; PageSoftmax reads the rows
            // directly. Building the sums here keeps both scorers working on the same captured Q.
            std::vector<float> cosine_sums;
            const float* score_sums = nullptr;
            if (options.kvmem_query_meanq_cosine) {
                cosine_sums.assign(std::size_t(13) * q_width, 0.0f);
                for (std::size_t layer = 0; layer < 13; ++layer) {
                    for (std::uint32_t r = 0; r < rows_count; ++r) {
                        const float* row = rows_by_layer[layer].data() + std::size_t(r) * q_width;
                        float* sum = cosine_sums.data() + layer * q_width;
                        for (std::size_t i = 0; i < q_width; ++i) { sum[i] += row[i]; }
                    }
                }
                score_sums = cosine_sums.data();
            }
            const auto scores = legacy_scores(*statistics, query_scorer.get(), frame, view,
                                              score_sums, options.kvmem_query_meanq_cosine,
                                              options.kvmem_score_agg_max, {}, 0.0);
            // Neighbour smoothing: a fact split across a 64-token page boundary must select both
            // adjacent pages, not just the side that happens to carry the higher mean score.
            std::vector<double> selection_scores = scores;
            for (std::size_t i = 0; i < scores.size(); ++i) {
                double s = scores[i];
                if (i > 0) { s = std::max(s, scores[i - 1]); }
                if (i + 1 < scores.size()) { s = std::max(s, scores[i + 1]); }
                selection_scores[i] = s;
            }
            selector->begin_retrieval_round();
            selector->set_retrieval_scores(selection_scores);
            auto pages = selector->pick_graph_blocks(mandatory);
            selector->commit_retrieval_round();
            if (std::getenv("GLIMMER_AUDIT_PAGES")) {
                const auto score_end = std::chrono::steady_clock::now();
                std::fprintf(stderr, "GLIMMER_SELECT_TIMING%s stats=%.1fms score=%.1fms\n",
                             from_decode ? "_DECODE" : "",
                             std::chrono::duration<double, std::milli>(stats_end - stats_start).count(),
                             std::chrono::duration<double, std::milli>(score_end - stats_end).count());
            }
            if (!pages.empty()) {
                active_pages.assign(pages.begin(), pages.end());
                page_scores = std::move(selection_scores);
                scored = true;
            }
        }
        if (!scored) {
            if (blocks > budget && options.kvmem_keep) {
                active_pages = keep_fallback_pages(blocks, budget);
            } else {
                active_pages.clear();
                for (std::uint32_t i = 0; i < std::min(blocks, budget); ++i) {
                    active_pages.push_back(i);
                }
            }
        }
        // The hot-page pool: pages selected for the current query that are not otherwise pinned
        // by keep/sink/recent. Decode pressure preserves up to 45% of the budget of them, so long
        // generations keep seeing the distant pages retrieved for the latest query.
        sticky_pages.clear();
        if (!page_scores.empty()) {
            const auto pinned = [&](std::uint32_t page) {
                return std::binary_search(keep_system_pages.begin(), keep_system_pages.end(), page) ||
                       std::binary_search(keep_tool_pages.begin(), keep_tool_pages.end(), page) ||
                       std::binary_search(keep_task_pages.begin(), keep_task_pages.end(), page) ||
                       std::binary_search(keep_brief_pages.begin(), keep_brief_pages.end(), page) ||
                       std::binary_search(keep_sink_pages.begin(), keep_sink_pages.end(), page);
            };
            std::vector<std::pair<double, std::uint32_t>> ranked;
            const std::uint32_t sink_n = std::min(selector_config.sink_blocks, blocks);
            const std::uint32_t recent_n =
                std::min(selector_config.recent_blocks, blocks > sink_n ? blocks - sink_n : 0U);
            const std::uint32_t recent_begin = blocks - recent_n;
            for (const std::uint32_t page : active_pages) {
                if (page < sink_n || page >= recent_begin || pinned(page)) { continue; }
                if (page < page_scores.size()) { ranked.emplace_back(page_scores[page], page); }
            }
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second > b.second;
            });
            const std::size_t cap = std::size_t(budget) * 45U / 100U;
            for (std::size_t i = 0; i < ranked.size() && sticky_pages.size() < cap; ++i) {
                sticky_pages.push_back(ranked[i].second);
            }
        } else {
            const std::size_t cap = std::size_t(budget) * 45U / 100U;
            for (const std::uint32_t page : active_pages) {
                if (sticky_pages.size() >= cap) { break; }
                sticky_pages.push_back(page);
            }
        }
        return complete_query && blocks > budget;
    }

    void select_history(std::uint32_t frontier) {
        if (!mean_kv) return;
        if (preserve_selection && !active_pages.empty()) {
            // Exact repeat of the previous prompt reused its KV and selection; only the route tail
            // may need republishing after the Engine's short suffix replay.
            upload_routes();
            return;
        }
        // Selected pages are complete 64-token pages. The partially written tail is gathered as
        // the growing decode window and is never duplicated in the selected page set.
        const std::uint32_t blocks = frontier / 64;
        tail_page = blocks;
        const std::uint32_t budget = std::uint32_t(mean_pages);
        if (std::getenv("GLIMMER_AUDIT_PAGES"))
            std::fprintf(stderr,
                         "GLIMMER_SELECT frontier=%u blocks=%u budget=%u query=[%u,%u) rows=%u\n",
                         frontier, blocks, budget, query_begin, query_count,
                         query_counts.empty() ? 0u : query_counts.front());
        const std::uint32_t query_rows_count =
            query_counts.empty() ? 0u : query_counts.front();
        apply_history_selection(blocks, query_rows_count, query_rows, false);
        if (std::getenv("GLIMMER_AUDIT_PAGES") && !active_pages.empty()) {
            std::fprintf(stderr, "GLIMMER_PAGES selected=%zu first=%u last=%u has0=%d\n",
                         active_pages.size(), active_pages.front(), active_pages.back(),
                         int(std::find(active_pages.begin(), active_pages.end(), 0u) != active_pages.end()));
            std::fprintf(stderr, "GLIMMER_PAGE_LIST");
            for (const auto page : active_pages) { std::fprintf(stderr, " %u", page); }
            std::fprintf(stderr, "\n");
        }
        upload_routes();
    }

    // Windowed prefill quality: choose the bounded set of older pages carried into every later
    // chunk. Structural keep pages go first (half the cap), then the probe's hot pages (sticky_pages
    // is score-ranked); pages still inside the recent window are left to it. Pages outside the
    // recent window at `frontier` may be needed by the next chunk's attention if they are global
    // framing or the probe's best matches, so later chunks no longer write KV with only the local
    // window and the first worksheet pages in view.
    void update_prefill_carry(std::uint32_t frontier) {
        prefill_carry_pages.clear();
        if (!windowed_prefill || prefill_carry_cap == 0) { return; }
        const std::uint32_t recent = options.kvmem_prefill_window;
        // Pages that will have left the recent window by the next probe (and so may need to be
        // carried into a later chunk): frontier + probe interval - window, in pages.
        const std::uint64_t future_frontier =
            std::uint64_t(frontier) + std::uint64_t(prefill_probe_interval);
        const std::uint32_t limit_page =
            future_frontier > recent ? std::uint32_t((future_frontier - recent) / 64U) : 0U;
        if (limit_page == 0) { return; }
        const std::uint32_t cap =
            std::min<std::uint32_t>(prefill_carry_cap, std::uint32_t(mean_pages));
        std::vector<std::uint32_t> out;
        out.reserve(cap);
        const auto add = [&](std::uint32_t page) {
            if (page >= limit_page || out.size() >= cap) { return; }
            if (std::find(out.begin(), out.end(), page) != out.end()) { return; }
            out.push_back(page);
        };
        const std::uint32_t structural_cap = std::max<std::uint32_t>(1U, cap / 2U);
        const auto add_list = [&](const std::vector<std::uint32_t>& source, bool newest) {
            if (newest) {
                for (auto it = source.rbegin();
                     it != source.rend() && out.size() < structural_cap; ++it) {
                    add(*it);
                }
            } else {
                for (const std::uint32_t page : source) {
                    if (out.size() >= structural_cap) { break; }
                    add(page);
                }
            }
        };
        if (options.kvmem_keep) {
            add_list(keep_sink_pages, false);
            add_list(keep_system_pages, false);
            add_list(keep_task_pages, true);
            add_list(keep_brief_pages, false);
            add_list(keep_tool_pages, false);
        }
        for (const std::uint32_t page : sticky_pages) {
            if (out.size() >= cap) { break; }
            add(page);
        }
        for (auto it = active_pages.rbegin(); it != active_pages.rend() && out.size() < cap; ++it) {
            add(*it);
        }
        std::sort(out.begin(), out.end());
        prefill_carry_pages = std::move(out);
        if (std::getenv("GLIMMER_AUDIT_PAGES")) {
            std::fprintf(stderr, "GLIMMER_PREFILL_CARRY frontier=%u pages=%zu limit=%u\n",
                         frontier, prefill_carry_pages.size(), limit_page);
        }
    }

    void flush_resident_tail(std::uint32_t end_pos) {
        if (!mean_kv || resident_dirty || end_pos <= resident_tail_start) { return; }
        const std::uint32_t count = end_pos - resident_tail_start;
        const std::uint32_t base  = tail_page * 64;
        const std::uint32_t keep  = std::min(base, std::uint32_t(mean_pages * 64));
        const std::uint32_t slot0 = keep + resident_tail_start - base;
        for (LayerPlan& p : layers) {
            if (!p.full) { continue; }
            if (kv.quantized()) {
                for (const auto& [plane, src] :
                     {std::pair{p.k_plane, static_cast<const __half*>(p.res_k.p)},
                      std::pair{p.v_plane, static_cast<const __half*>(p.res_v.p)}}) {
                    kernels::KvStoreArgs store;
                    store.src             = src + std::size_t(slot0) * head_dim;
                    store.src_head_stride = gather_head_stride;
                    store.src_first       = 0;
                    store.dst_slots       = nullptr;
                    store.dst_first       = resident_tail_start;
                    store.sequence        = 0;
                    store.rows            = count;
                    store.heads           = kv_heads;
                    store.dst             = plane;
                    // The resident F16 rows already have the plane's rotated representation; do
                    // not rotate them a second time when encoding the Host update.
                    store.dst.rotated     = false;
                    kernels::kv_store(store, stream);
                }
                continue;
            }
            const std::size_t width = std::size_t(count) * head_dim * sizeof(__half);
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<__half*>(p.k.host_owned.host) +
                    std::size_t(resident_tail_start) * head_dim,
                std::size_t(p.head_stride) * sizeof(__half),
                static_cast<const __half*>(p.res_k.p) + std::size_t(slot0) * head_dim,
                std::size_t(gather_head_stride) * sizeof(__half), width, kv_heads,
                cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<__half*>(p.v.host_owned.host) +
                    std::size_t(resident_tail_start) * head_dim,
                std::size_t(p.head_stride) * sizeof(__half),
                static_cast<const __half*>(p.res_v.p) + std::size_t(slot0) * head_dim,
                std::size_t(gather_head_stride) * sizeof(__half), width, kv_heads,
                cudaMemcpyDeviceToHost, stream));
        }
        resident_tail_start = end_pos;
    }

    // The complete blocks since the last materialization still have all their rows in the resident
    // tail (positions [tail_page * 64, position)); fold their F16 keys into the Mean-K index so the
    // decode-time refresh can score generated history as well as the prompt.
    void materialize_resident_means(std::uint32_t position) {
        if (!decode_refresh || kv_heads <= 0) { return; }
        const std::uint32_t blocks = position / 64;
        if (blocks <= mean_stats_written) { return; }
        const std::uint32_t from = mean_stats_written;
        const std::uint32_t count = blocks - from;
        const std::uint32_t base = tail_page * 64;
        const std::uint32_t keep = std::min(base, std::uint32_t(mean_pages * 64));
        const int slot0 =
            int(std::int64_t(keep) + std::int64_t(from) * 64 - std::int64_t(base));
        const std::size_t width = std::size_t(kv_heads) * head_dim;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            if (!p.full) { continue; }
            const std::size_t layer = li / 4;
            if (layer >= 13) { continue; }
            kernels::mean_k_sum_blocks_slots(
                static_cast<const __half*>(p.res_k.p),
                static_cast<float*>(sum_scratch.p) +
                    (layer * mean_stats_max_blocks + from) * width,
                slot0, int(from), int(count), int(position), kv_heads, gather_head_stride, stream);
            CUDA_CHECK(cudaGetLastError());
        }
        materialize_mean_stats(position);
    }

    // Re-select the active pages from the Q rows of the last generated tokens at a decode pressure
    // boundary, so long generations follow the current query instead of the prompt-end selection.
    bool refresh_decode_selection(std::uint32_t position) {
        if (!decode_refresh || !decode_q_origin_valid || decode_q_ring.p == nullptr ||
            position <= decode_q_origin) {
            return false;
        }
        const std::uint32_t blocks = position / 64;
        const std::uint32_t budget = std::uint32_t(mean_pages);
        if (blocks <= budget) { return false; }
        const std::uint32_t generated = position - decode_q_origin;
        const std::uint32_t rows = std::min<std::uint32_t>(decode_probe_rows, generated);
        if (rows == 0) { return false; }
        if (blocks * 64 > registered_tokens) {
            selector->register_append(blocks * 64 - registered_tokens);
            registered_tokens = blocks * 64;
        }
        if (selector->block_count() != blocks) { return false; }
        const std::size_t q_floats = std::size_t(query_heads) * head_dim;
        const std::size_t count = std::size_t(rows) * q_floats;
        std::vector<std::vector<float>> rows_by_layer(13);
        for (auto& layer_rows : rows_by_layer) { layer_rows.resize(count); }
        const std::uint32_t first = position - rows;
        std::vector<std::uint32_t> slots(rows);
        for (std::uint32_t i = 0; i < rows; ++i) {
            slots[i] = std::uint32_t(first + i) % decode_probe_rows;
        }
        for (std::size_t layer = 0; layer < 13; ++layer) {
            const float* ring_layer = static_cast<const float*>(decode_q_ring.p) +
                layer * std::size_t(decode_probe_rows) * q_floats;
            CUDA_CHECK(cudaMemcpyAsync(query_host, ring_layer,
                                       std::size_t(decode_probe_rows) * q_floats * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (std::uint32_t i = 0; i < rows; ++i) {
                std::memcpy(rows_by_layer[layer].data() + std::size_t(i) * q_floats,
                            query_host + std::size_t(slots[i]) * q_floats,
                            q_floats * sizeof(float));
            }
        }
        if (std::getenv("GLIMMER_AUDIT_PAGES")) {
            std::fprintf(stderr,
                         "GLIMMER_DECODE_SELECT position=%u blocks=%u budget=%u query=[%u,%u) rows=%u\n",
                         position, blocks, budget, first, first + rows, rows);
        }
        const bool applied = apply_history_selection(blocks, rows, rows_by_layer, true);
        if (applied) {
            ++decode_refresh_count;
            if (std::getenv("GLIMMER_AUDIT_PAGES") && !active_pages.empty()) {
                std::fprintf(stderr,
                             "GLIMMER_DECODE_PAGES selected=%zu first=%u last=%u has0=%d\n",
                             active_pages.size(), active_pages.front(), active_pages.back(),
                             int(std::find(active_pages.begin(), active_pages.end(), 0u) !=
                                 active_pages.end()));
            }
            return true;
        }
        return false;
    }

    void ensure_decode_room(std::uint32_t position) {
        if (!mean_kv) { return; }
        if (position / 64 < tail_page + std::uint32_t(generation_window / 64)) { return; }
        flush_resident_tail(position);
        const std::uint32_t new_tail = position / 64;
        bool refreshed = false;
        if (decode_refresh) {
            materialize_resident_means(position);
            if (new_tail > tail_page) { refreshed = refresh_decode_selection(position); }
        }
        if (!refreshed) {
            for (std::uint32_t page = tail_page; page < new_tail; ++page) {
                active_pages.push_back(page);
            }
            std::sort(active_pages.begin(), active_pages.end());
            active_pages.erase(std::unique(active_pages.begin(), active_pages.end()),
                               active_pages.end());
            if (active_pages.size() > std::size_t(mean_pages)) {
                if (options.kvmem_keep) {
                    active_pages = keep_decode_pages(new_tail, std::uint32_t(mean_pages),
                                                     active_pages);
                } else {
                    const std::size_t sink =
                        std::min<std::size_t>(selector_config.sink_blocks, mean_pages);
                    std::vector<std::uint32_t> kept(active_pages.begin(),
                                                     active_pages.begin() + std::ptrdiff_t(sink));
                    const std::size_t recent = std::size_t(mean_pages) - sink;
                    kept.insert(kept.end(),
                                active_pages.end() - std::ptrdiff_t(recent), active_pages.end());
                    active_pages = std::move(kept);
                }
            }
        }
        tail_page = new_tail;
        if (std::getenv("GLIMMER_AUDIT_KEEP")) {
            const auto contains = [](const std::vector<std::uint32_t>& pages, std::uint32_t page) {
                return std::binary_search(pages.begin(), pages.end(), page);
            };
            std::size_t kept = 0;
            for (const std::uint32_t page : active_pages) {
                if (contains(keep_system_pages, page) || contains(keep_tool_pages, page) ||
                    contains(keep_task_pages, page) || contains(keep_brief_pages, page) ||
                    contains(keep_sink_pages, page)) {
                    ++kept;
                }
            }
            std::fprintf(stderr, "GLIMMER_PRESSURE_KEEP position=%u pages=%zu kept=%zu\n",
                         position, active_pages.size(), kept);
        }
        upload_routes();
        if (std::getenv("GLIMMER_AUDIT_PAGES")) {
            std::fprintf(stderr, "GLIMMER_PRESSURE position=%u pages=%zu tail=%u refreshed=%d\n",
                         position, active_pages.size(), tail_page, int(refreshed));
        }
    }

    void materialize_resident(std::uint32_t frontier) {
        if (!mean_kv || frontier == 0) return;
        resident_tail_start = frontier;
        int last = int(frontier - 1);
        CUDA_CHECK(cudaMemcpyAsync(d_pos_scalar.p, &last, sizeof(last), cudaMemcpyHostToDevice, stream));
        // The Legacy strategy uses one shared selection for all 13 global layers, so one route
        // kernel fills the tail entries for every layer's gather.
        const int* route = kernels::mean_k_route(
            static_cast<int*>(mean_ids.p), static_cast<const int*>(d_pos_scalar.p),
            mean_pages * 64, generation_window, stream);
        for (LayerPlan& p : layers) {
            if (!p.full) continue;
            if (kv.quantized()) {
                kernels::GatherQuantKvArgs ga;
                ga.k_plane = p.k_plane;
                ga.v_plane = p.v_plane;
                ga.route = route;
                ga.positions = static_cast<const int*>(d_pos_scalar.p);
                ga.dst_k = static_cast<__half*>(p.res_k.p);
                ga.dst_v = static_cast<__half*>(p.res_v.p);
                ga.dst_head_stride = gather_head_stride;
                ga.kv_heads = kv_heads;
                ga.max_tokens = gather_slots;
                kernels::gather_quant_kv(ga, stream);
                continue;
            }
            kernels::GatherKvArgs ga;
            ga.route = route;
            ga.positions = static_cast<const int*>(d_pos_scalar.p);
            ga.src_k = static_cast<const __half*>(p.k.p);
            ga.src_v = static_cast<const __half*>(p.v.p);
            ga.dst_k = static_cast<__half*>(p.res_k.p);
            ga.dst_v = static_cast<__half*>(p.res_v.p);
            ga.src_head_stride = p.head_stride;
            ga.dst_head_stride = gather_head_stride;
            ga.kv_heads = kv_heads;
            ga.max_tokens = gather_slots;
            kernels::gather_kv(ga, stream);
        }
        resident_dirty = false;
    }

    // A prefix-reused sequence has KV rows but no Mean-K index. Rebuild the full-block K sums from
    // the Host planes once, before the new suffix is prefilled; block selection will materialize
    // them again together with the suffix's sums.
    void rebuild_mean_prefix(std::uint32_t frontier) {
        if (!mean_kv || frontier == 0) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        const std::uint32_t blocks = frontier / 64;
        if (blocks == 0) { return; }
        const std::size_t width = std::size_t(kv_heads) * head_dim;
        const bool windowed = windowed_prefill;
        const std::int64_t stage_rows = windowed ? std::int64_t(prefill_stage_slots)
                                                 : std::int64_t(global_slots);
        const std::int64_t stage_stride = stage_rows * head_dim;
        const std::uint32_t window_blocks =
            windowed ? std::max<std::uint32_t>(1U, std::uint32_t(stage_rows / 64)) : blocks;
        for (std::uint32_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            if (!p.full) { continue; }
            float* layer_sums = static_cast<float*>(sum_scratch.p) +
                                std::size_t(li / 4) * mean_stats_max_blocks * width;
            const __half* src = nullptr;
            if (kv.quantized()) {
                if (!windowed) {
                    kernels::KvLoadArgs load;
                    load.src             = p.k_plane;
                    load.sequence        = 0;
                    load.begin           = 0;
                    load.end             = int(frontier);
                    load.heads           = kv_heads;
                    load.dst             = static_cast<__half*>(full_stage_k.p);
                    load.dst_head_stride = p.head_stride;
                    kernels::kv_load(load, stream);
                    src = static_cast<const __half*>(full_stage_k.p);
                    kernels::mean_k_sum_blocks(src, layer_sums, 0, int(blocks), int(frontier),
                                               kv_heads, p.head_stride, stream);
                } else {
                    src = static_cast<const __half*>(full_stage_k.p);
                    for (std::uint32_t b = 0; b < blocks; b += window_blocks) {
                        const std::uint32_t nb = std::min(window_blocks, blocks - b);
                        kernels::KvLoadArgs load;
                        load.src             = p.k_plane;
                        load.sequence        = 0;
                        load.begin           = int(b * 64);
                        load.end             = int((b + nb) * 64);
                        load.dst_begin       = 0;
                        load.heads           = kv_heads;
                        load.dst             = static_cast<__half*>(full_stage_k.p);
                        load.dst_head_stride = stage_stride;
                        kernels::kv_load(load, stream);
                        kernels::mean_k_sum_blocks_stage(src, layer_sums + std::size_t(b) * width,
                                                         int(b), int(b), int(nb), int(frontier),
                                                         kv_heads, stage_stride, stream);
                    }
                }
            } else {
                src = static_cast<const __half*>(p.k.p);
                kernels::mean_k_sum_blocks(src, layer_sums, 0, int(blocks), int(frontier),
                                           kv_heads, p.head_stride, stream);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        const std::uint32_t full_tokens = blocks * 64;
        selector->register_append(full_tokens);
        registered_tokens = full_tokens;
        mean_stats_written = 0;
    }

    // ---- Media ------------------------------------------------------------------------------------

    // The vision tower and its buffers' sizes, when the model holds it and the options admit media:
    // the patches of the largest image (image_cells rows of 2 x 2 patches) or video group
    // (frame_cells rows of 2 x 2 pooled 2 x 2 patches), and its rows.
    void plan_vision() {
        media.resize(options.sequences);
        if (!model.vision() || (options.image_cells == 0 && options.frame_cells == 0)) { return; }
        const VisionConfig& vc = *model.vision_config();
        video_pool = int(std::lround(std::sqrt(double(vc.video_compression_ratio))));
        if (video_pool < 1 || std::uint32_t(video_pool * video_pool) != vc.video_compression_ratio ||
            vc.text_hidden_size != std::uint32_t(hidden)) {
            throw std::invalid_argument("muse_glimmer: the vision tower's video pooling or width "
                                        "does not match the implemented geometry");
        }
        const std::uint32_t cell = vc.merge_size * vc.merge_size;
        const std::uint32_t patches =
            std::max(options.image_cells * cell,
                     options.frame_cells * cell * std::uint32_t(video_pool * video_pool));
        media_rows_capacity = std::max(options.image_cells, options.frame_cells);
        patch_features = std::size_t(3) * vc.patch_temporal * vc.patch_size * vc.patch_size;
        media_io_bytes =
            round_up(std::size_t(media_rows_capacity) * std::size_t(hidden) * 2, kAlign);
        receives_media    = true;
        media_max_patches = patches;
        // Rank 0 encodes; the other ranks take its rows (unit_rows()).
        if (!root()) { return; }
        tower = std::make_unique<VisionTower>(model, patches, options.nvfp4_a4,
                                              options.nvfp4_int8);
        media_max_patches      = tower->max_patches();
        vision_workspace_bytes = round_up(tower->workspace_bytes(), kAlign);
        media_io_bytes =
            std::max(media_io_bytes, round_up(std::size_t(patches) * patch_features * 2, kAlign));
    }

    // pass() has allocated only its FP32 residual when it places media. encode()
    // releases its scratch before the prompt masks and transformer blocks use the arena.
    [[nodiscard]] std::size_t vision_peak() const {
        if (!tower) { return 0; }
        return round_up(std::size_t(options.prefill_chunk) * hidden * 4, kAlign) +
               vision_workspace_bytes;
    }

    void set_media(std::uint32_t s, const qwen3_5::PreparedPromptData& prompt) {
        if (mean_kv) {
            std::uint64_t hash = 1469598103934665603ULL;
            for (const auto token : prompt.token_ids) {
                hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(token));
                hash *= 1099511628211ULL;
            }
            const std::uint32_t prefix =
                std::min<std::uint32_t>(positions.at(s), std::uint32_t(prompt.token_ids.size()));
            const bool same = have_prompt_hash && last_prompt_hash == hash;
            const bool can_preserve =
                prefix > 0 && same && !active_pages.empty() &&
                tail_page == std::uint32_t(prompt.token_ids.size() / 64);
            if (!can_preserve) {
                reset_mean_state();
                preserve_selection = false;
                if (prefix > 0) { rebuild_mean_prefix(prefix); }
            } else {
                // Same prompt: its prior selection is still valid. The Engine may still replay a
                // small turn-closure suffix; keep the selection rather than rescoring a tiny tail.
                preserve_selection = true;
            }
            retain_prompt_spans(prompt);
            have_prompt_hash  = true;
            last_prompt_hash  = hash;
            auto span = qwen3_5::detail::bounded_memory_query(prompt, options.query_limit);
            if (span.count == 0 && !prompt.token_ids.empty()) {
                const std::uint32_t limit =
                    options.query_limit ? options.query_limit : std::uint32_t(prompt.token_ids.size());
                const std::uint32_t begin =
                    std::uint32_t(prompt.token_ids.size()) - std::min<std::size_t>(limit, prompt.token_ids.size());
                span = {begin, std::uint32_t(prompt.token_ids.size()) - begin};
            }
            set_query_tokens(span.begin, span.count);
        }
        Media& m = media.at(s);
        if (!prompt.vision_items.empty() && !receives_media) {
            throw std::invalid_argument("Muse Glimmer: this engine runs without its vision tower; "
                                        "start it with --vision to read images and video");
        }
        if (prompt.media_payloads.size() < prompt.vision_items.size()) {
            throw std::invalid_argument("Muse Glimmer: a media item without its patches");
        }
        m.items    = prompt.vision_items;
        m.payloads = prompt.media_payloads;
        m.next     = 0;
        m.timed    = false;
        m.prior_ms = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    void clear_media(std::uint32_t s) {
        Media& m = media.at(s);
        m.items.clear();
        m.payloads.clear();
        m.next = 0;
        if (rows_owner.sequence == s) { rows_owner = {}; }
    }

    [[nodiscard]] double vision_seconds(std::uint32_t s) const {
        const Media& m = media.at(s);
        if (!m.timed) { return 0.0; }
        return (m.prior_ms + m.timer->elapsed_ms()) / 1000.0;
    }

    // Unit `u` of the sequence's item `index` (an image, or a video's pair of frames u) encoded
    // into media_io: from the cache of encoded media when it holds them, else by the tower, and
    // then kept there. Rank 0 encodes; every other rank takes the rows from it.
    const __nv_bfloat16* unit_rows(std::uint32_t s, std::size_t index, std::size_t u) {
        auto* out = static_cast<__nv_bfloat16*>(media_io.p);
        if (rows_owner.sequence == s && rows_owner.item == index && rows_owner.unit == u) {
            return out;
        }
        const Media& m                               = media[s];
        const qwen3_5::VisionItem& item              = m.items[index];
        const qwen3_5::PreparedMediaPayload& payload = *m.payloads.at(index);
        const bool video  = item.modality == qwen3_5::PromptModality::Video;
        const int gh      = item.grid.height, gw = item.grid.width;
        const int pool    = video ? video_pool : 1;
        const std::size_t units = video ? std::size_t(std::max(item.grid.temporal, 0)) : 1;
        const std::size_t unit_values = std::size_t(std::max(gh, 0)) * std::size_t(std::max(gw, 0)) *
                                        patch_features;
        const auto data = payload.span();
        if (gh <= 0 || gw <= 0 || gh % (2 * pool) != 0 || gw % (2 * pool) != 0 ||
            item.token_spans.size() != units || u >= units ||
            std::size_t(gh) * std::size_t(gw) > media_max_patches ||
            item.token_spans[u].count != VisionTower::rows(gh, gw, pool) ||
            VisionTower::rows(gh, gw, pool) > media_rows_capacity ||
            data.size() != units * unit_values) {
            throw std::invalid_argument("Muse Glimmer: invalid media item");
        }
        const std::uint32_t rows   = VisionTower::rows(gh, gw, pool);
        const std::size_t elements = std::size_t(rows) * std::size_t(hidden);
        rows_owner                 = {};
        if (root()) {
            const auto& cache = options.embeddings;
            const auto key = cache.key(item, payload, u * unit_values, rows, std::uint64_t(hidden));
            const bool keyed = cache.cache != nullptr && key.elements() == elements;
            const auto hit   = keyed ? cache.cache->lookup(key) : decltype(cache.cache->lookup(key)){};
            if (hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(out, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(ninfer::wait_for_stream(stream));
            } else {
                // A pageable source: the call returns once its bytes are staged.
                CUDA_CHECK(cudaMemcpyAsync(media_io.p, data.data() + u * unit_values,
                                           unit_values * 2, cudaMemcpyHostToDevice, stream));
                tower->encode(out, gh, gw, pool, out, *workspace, stream);
                if (keyed) {
                    (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                        CUDA_CHECK(cudaMemcpyAsync(output.data(), out, output.size_bytes(),
                                                   cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                    });
                }
            }
        }
        if (team != nullptr) { team->broadcast(rank, out, elements * sizeof(__nv_bfloat16)); }
        rows_owner = {s, index, u};
        return out;
    }

    // The media rows of the sequence's positions [from, from + n) in place of their embeddings in
    // h (FP32 [n][hidden]); items wholly before them are in the sequence's state.
    void inject(std::uint32_t s, std::uint32_t from_position, int n, float* h) {
        Media& m = media[s];
        const std::size_t from = from_position, until = from + std::size_t(n);
        bool started = false;
        while (m.next < m.items.size()) {
            const qwen3_5::VisionItem& item = m.items[m.next];
            if (item.token_spans.empty() || item.token_spans.front().begin >= until) { break; }
            for (std::size_t u = 0; u < item.token_spans.size(); ++u) {
                const qwen3_5::TokenSpan span = item.token_spans[u];
                const std::size_t start = std::max(from, span.begin);
                const std::size_t end   = std::min(until, span.begin + span.count);
                if (start >= end) { continue; }
                if (!started && m.timer) {
                    // One event pair per sequence: read it before it times another stretch.
                    if (m.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        m.prior_ms += m.timer->elapsed_ms();
                    }
                    m.timer->start();
                }
                started = true;
                const __nv_bfloat16* rows = unit_rows(s, m.next, u);
                vision_kernels::overlay(h + (start - from) * std::size_t(hidden),
                                        rows + (start - span.begin) * std::size_t(hidden),
                                        int(end - start), hidden, stream);
            }
            const qwen3_5::TokenSpan last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            m.payloads[m.next].reset();
            if (rows_owner.sequence == s && rows_owner.item == m.next) { rows_owner = {}; }
            ++m.next;
        }
        if (started && m.timer) {
            m.timer->record_stop();
            m.timed = true;
        }
    }
    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- Drafter ----------------------------------------------------------------------------------

    // The drafter's state: a lane per sequence and one per checkpoint; a prompt chunk's kept rows
    // (the last window of them; with several sequences, every row of a pass of their pieces) or a
    // decode or verification call's rows of taps; and proposals for up to eight sequences at once,
    // which a decode step of more rows commits eight at a time.
    static constexpr std::uint32_t kSpineRows = 8;
    [[nodiscard]] dspine::RuntimeOptions spine_options() const {
        const std::uint32_t ring_window = model.dflash2_config()->sliding_window;
        dspine::RuntimeOptions o;
        o.sequences       = options.sequences;
        o.kept_states     = options.checkpoints ? 1 : 0;
        o.max_context     = options.max_context;
        o.draft_tokens    = options.draft_tokens;
        o.tree            = options.draft_tree;
        o.draft_rows      = std::min(options.sequences, kSpineRows);
        o.commit_rows     = std::min(options.sequences, kSpineRows);
        o.feature_columns = std::max<std::uint32_t>(
            options.sequences > 1 ? options.prefill_chunk
                                  : std::min(options.prefill_chunk, ring_window),
            std::uint32_t(decode_rows()));
        const auto columns = static_cast<std::int32_t>(o.draft_tokens * o.draft_rows);
        o.head_bytes       = linear_bytes(head, std::max(columns, 1));
        o.cuda_graphs = options.cuda_graphs;
        return o;
    }

    // A token a conversation uses that neither the listed tokens nor the context ring holds takes
    // the next context row, in place of the oldest.
    void note_dflash_token(std::int32_t token) {
        if (!dflash_shortlist || dflash_ring.empty() || token < 0 ||
            std::size_t(token) >= dflash_scored.size() || dflash_scored[std::size_t(token)] != 0) {
            return;
        }
        const std::size_t slot = std::size_t(dflash_ring_at % dflash_ring.size());
        const std::int32_t old  = dflash_ring[slot];
        if (old >= 0) { dflash_scored[std::size_t(old)] = 0; }
        dflash_ring[slot]                 = token;
        dflash_scored[std::size_t(token)] = 2;
        ++dflash_ring_at;
        const std::size_t row = std::size_t(dflash_shortlist_rows) + slot;
        dflash_head_ids_host[row]   = token;
        dflash_head_valid_host[row] = 1;
        dflash_head_dirty           = true;
    }

    // Notes the latest up to 768 tokens of a prompt that the listed tokens and context rows lack,
    // in prompt order (the draft vocabulary's context-row prompt cap, as in basalt).
    void note_dflash_prompt(std::span<const std::int32_t> tokens) {
        if (!dflash_shortlist || tokens.empty()) { return; }
        constexpr std::size_t kPromptRows = 768;
        std::vector<std::int32_t> take;
        take.reserve(std::min(tokens.size(), kPromptRows));
        for (std::size_t i = tokens.size(); i-- > 0 && take.size() < kPromptRows;) {
            const std::int32_t token = tokens[i];
            if (token < 0 || std::size_t(token) >= dflash_scored.size() ||
                dflash_scored[std::size_t(token)] != 0) {
                continue;
            }
            dflash_scored[std::size_t(token)] = 3;
            take.push_back(token);
        }
        for (const std::int32_t token : take) { dflash_scored[std::size_t(token)] = 0; }
        for (auto it = take.rbegin(); it != take.rend(); ++it) { note_dflash_token(*it); }
    }

    // Publishes the context rows noted since the last upload to the device head map (rare: only
    // when a token outside the list and context ring appears).
    void upload_dflash_head_map() {
        if (!dflash_head_dirty) { return; }
        const std::size_t bytes = std::size_t(dflash_head_rows) * sizeof(std::int32_t);
        dflash_head_ids.copy_from_host(dflash_head_ids_host.data(), bytes);
        dflash_head_valid.copy_from_host(dflash_head_valid_host.data(), bytes);
        dflash_head_dirty = false;
    }

    // DFlash2 draft vocabulary: builds the shortlist and context-row buffers once, before
    // allocation checks. The listed tokens' head rows stay in text/output_head and are read
    // through Weight::output_rows; only their selector codebook rows are copied to the device,
    // while the whole codebooks stay in mapped host memory for tokens outside the list (including
    // context rows, which the head map adds without changing the selector shortlist map).
    void make_dflash_shortlist() {
        if (!options.dflash2 || !model.dflash2() || !model.dflash2_config()) { return; }
        const QType qtype = head.weight.qtype;
        if (!is_gguf(qtype) || qtype == QType::GGUF_PTQ1_0) {
            std::fprintf(stderr, "Glimmer DFlash2 shortlist: off (the head is not a row-gatherable "
                                 "GGUF matrix)\n");
            return;
        }
        const auto& fc = *model.dflash2_config();
        const dflash2::Operands& operands = *model.dflash2();
        if (operands.predecessor_codebook.dtype != DType::BF16 ||
            operands.successor_codebook.dtype != DType::BF16 ||
            operands.predecessor_codebook.ne[0] != std::int32_t(fc.selector_rank) ||
            operands.successor_codebook.ne[0] != std::int32_t(fc.selector_rank) ||
            operands.predecessor_codebook.ne[1] != std::int32_t(fc.vocab_size) ||
            operands.successor_codebook.ne[1] != std::int32_t(fc.vocab_size)) {
            return;
        }
        const std::uint32_t domain =
            std::min<std::uint32_t>(model.resources().public_token_count, fc.vocab_size);
        std::vector<std::int32_t> tokens = dflash2_shortlist_tokens();
        std::erase_if(tokens, [domain](std::int32_t id) {
            return id < 0 || static_cast<std::uint32_t>(id) >= domain;
        });
        std::sort(tokens.begin(), tokens.end());
        tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
        if (tokens.size() < 16 || tokens.size() > std::size_t(domain)) { return; }
        const std::uint32_t listed = static_cast<std::uint32_t>(tokens.size());
        const std::uint32_t rank   = fc.selector_rank;
        constexpr std::uint32_t kContextRows = 1024;
        const std::uint32_t head_rows = static_cast<std::uint32_t>(
            (std::uint64_t(listed) + kContextRows + 127) / 128 * 128);
        dflash_shortlist_ids = DeviceBuffer(std::size_t(listed) * sizeof(std::int32_t));
        dflash_shortlist_ids.copy_from_host(tokens.data(),
                                           std::size_t(listed) * sizeof(std::int32_t));
        std::vector<std::int32_t> row_of(fc.vocab_size, -1);
        for (std::uint32_t i = 0; i < listed; ++i) {
            row_of[std::size_t(tokens[i])] = static_cast<std::int32_t>(i);
        }
        dflash_shortlist_row_of = DeviceBuffer(std::size_t(fc.vocab_size) * sizeof(std::int32_t));
        dflash_shortlist_row_of.copy_from_host(row_of.data(),
                                               row_of.size() * sizeof(std::int32_t));
        // The head's row map: the listed tokens, then the context ring (unused rows hold token 0
        // and valid = 0, masked to -inf after the projection).
        dflash_head_ids_host.assign(head_rows, 0);
        dflash_head_valid_host.assign(head_rows, 0);
        for (std::uint32_t i = 0; i < listed; ++i) {
            dflash_head_ids_host[i]   = tokens[i];
            dflash_head_valid_host[i] = 1;
        }
        dflash_head_ids = DeviceBuffer(std::size_t(head_rows) * sizeof(std::int32_t));
        dflash_head_valid = DeviceBuffer(std::size_t(head_rows) * sizeof(std::int32_t));
        dflash_head_ids.copy_from_host(dflash_head_ids_host.data(),
                                       dflash_head_ids_host.size() * sizeof(std::int32_t));
        dflash_head_valid.copy_from_host(dflash_head_valid_host.data(),
                                         dflash_head_valid_host.size() * sizeof(std::int32_t));
        dflash_scored.assign(fc.vocab_size, 0);
        for (const std::int32_t token : tokens) {
            dflash_scored[std::size_t(token)] = 1;
        }
        dflash_ring.assign(kContextRows, -1);
        dflash_ring_at    = 0;
        dflash_head_dirty = false;
        const std::size_t table_bytes = std::size_t(listed) * rank * sizeof(std::uint16_t);
        dflash_shortlist_pred = DeviceBuffer(table_bytes);
        dflash_shortlist_succ = DeviceBuffer(table_bytes);
        kernels::gather_bf16_rows(
            static_cast<const __nv_bfloat16*>(operands.predecessor_codebook.data),
            static_cast<const std::int32_t*>(dflash_shortlist_ids.p),
            static_cast<__nv_bfloat16*>(dflash_shortlist_pred.p), static_cast<int>(listed),
            static_cast<int>(rank), stream);
        kernels::gather_bf16_rows(
            static_cast<const __nv_bfloat16*>(operands.successor_codebook.data),
            static_cast<const std::int32_t*>(dflash_shortlist_ids.p),
            static_cast<__nv_bfloat16*>(dflash_shortlist_succ.p), static_cast<int>(listed),
            static_cast<int>(rank), stream);
        dflash_shortlist_rows  = listed;
        dflash_head_rows       = head_rows;
        dflash_shortlist_bytes = dflash_shortlist_ids.bytes + dflash_shortlist_row_of.bytes +
                                 dflash_head_ids.bytes + dflash_head_valid.bytes +
                                 dflash_shortlist_pred.bytes + dflash_shortlist_succ.bytes;
        dflash_shortlist = true;
        const std::size_t codebook_bytes =
            std::size_t(fc.vocab_size) * rank * sizeof(std::uint16_t) * 2;
        std::fprintf(stderr,
                     "Glimmer DFlash2 shortlist: %u base tokens + %u context rows; head reads %u "
                     "of %d rows; selector rows %.1f MiB on device; whole codebooks %.1f MiB in "
                     "mapped host memory\n",
                     listed, kContextRows, head_rows, head.weight.n,
                     double(table_bytes * 2) / 1048576.0,
                     double(codebook_bytes) / 1048576.0);
    }

    // The drafter reads the target's token rows as the table holds them (before the embedding's
    // norm, as the release's drafter embeds them) and its head's logits linear in the hidden rows,
    // the head's own products without output_multiplier or the soft cap: the selector adds its
    // path terms to them at that scale. Its vocabulary is the head's scored rows: the padding rows
    // past them are zero, and no token of a sequence reaches them.
    void make_spine() {
        dspine::Target target;
        target.hidden = std::uint32_t(hidden);
        target.vocab  = std::uint32_t(vocab);
        target.layers = config.num_hidden_layers;
        target.domain = static_cast<std::int32_t>(model.resources().public_token_count);
        target.logits = DType::FP32;
        target.embed  = [this](const Tensor& ids, Tensor& rows, cudaStream_t on) {
            const auto* tokens = static_cast<const std::int32_t*>(ids.data);
            auto* raw          = static_cast<__nv_bfloat16*>(rows.data);
            if (gguf_table) {
                ops::detail::table_rows(*gguf_table, tokens, ids.ne[0], raw, hidden, on);
            } else {
                kernels::embed(embedding, tokens, ids.ne[0], eps, nullptr, raw, on);
            }
        };
        target.head = [this](const Tensor& x, Tensor& logits, WorkspaceArena& work,
                             cudaStream_t on) {
            // Select directly from the padded head. The public domain excludes every pad row.
            ops::linear(x, head.weight, logits, head.policy, work, on);
        };
        dflash2::Operands operands = *model.dflash2();
        if (dflash_shortlist) {
            const auto rank = std::int32_t(model.dflash2_config()->selector_rank);
            const auto rows = std::int32_t(dflash_shortlist_rows);
            operands.predecessor_shortlist = Tensor(
                dflash_shortlist_pred.p, DType::BF16, {rank, rows});
            operands.successor_shortlist = Tensor(
                dflash_shortlist_succ.p, DType::BF16, {rank, rows});
            operands.shortlist_token_to_row = Tensor(
                dflash_shortlist_row_of.p, DType::I32,
                {std::int32_t(model.dflash2_config()->vocab_size)});
            target.head_topk = [this](const Tensor& x, Tensor& candidate_ids, Tensor& scores,
                                      WorkspaceArena& work, cudaStream_t on) {
                auto scope               = work.scope();
                const std::int32_t masks = x.ne[1];
                const std::int32_t rows  = static_cast<std::int32_t>(dflash_head_rows);
                ops::SingleProjectionWeight short_head = head;
                short_head.weight.n = rows;
                short_head.weight.output_rows =
                    static_cast<const std::int32_t*>(dflash_head_ids.p);
                Tensor logits = work.alloc(DType::FP32, {rows, masks});
                ops::linear(x, short_head.weight, logits, short_head.policy, work, on);
                kernels::mask_invalid_logit_rows(
                    static_cast<float*>(logits.data),
                    static_cast<const std::int32_t*>(dflash_head_valid.p), rows, masks, on);
                ops::candidate_topk(logits, rows, candidate_ids, scores, work, on);
                Tensor every = candidate_ids.view({16 * masks});
                ops::proposal_remap_token_ids(
                    every, static_cast<const std::int32_t*>(dflash_head_ids.p), rows, on);
            };
        }
        spine = std::make_unique<dspine::Runtime>(*model.dflash2_config(), std::move(operands),
                                                  std::move(target), spine_options());
        // Target layer v is block v's input, the output of the block before it; the last one,
        // num_hidden_layers, the final norm's rows.
        spine_tap_after.assign(layers.size(), -1);
        for (std::size_t v = 1; v < layers.size(); ++v) {
            spine_tap_after[v - 1] = spine->tap_of(std::uint32_t(v));
        }
        spine_final_tap = spine->tap_of(std::uint32_t(layers.size()));
        tap_window      = std::int64_t(spine->window());
        final_tap       = spine_final_tap >= 0;
        if (spine->tap_of(0) >= 0) {
            throw std::invalid_argument("muse_glimmer DFlash2: a tap of the token rows");
        }
    }

    // Tap `tap` of the drafter (none when negative): rows [first, first + n) of FP32 rows [T][H]
    // into feature columns [0, n).
    void store_tap(int tap, const float* rows, int first, int n) {
        if (!spine || tap < 0 || n <= 0) { return; }
        spine->store_tap(std::uint32_t(tap),
                         Tensor(const_cast<float*>(rows) + std::int64_t(first) * hidden,
                                DType::FP32, {hidden, n}),
                         0, stream);
    }

    // ---- Sizes ------------------------------------------------------------------------------------

    // The startup check's room for the workspace and the CUDA graphs: 1.5 GiB at the full
    // 2048-token chunk; a narrower chunk keeps 512 MiB and then checks the planned workspace with
    // launch_reserve() beside it.
    static constexpr std::uint32_t kFullChunk   = 2048;
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    [[nodiscard]] std::size_t start_reserve() const {
        return options.prefill_chunk >= kFullChunk ? std::size_t(1536) << 20
                                                   : std::size_t(512) << 20;
    }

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
    [[nodiscard]] std::vector<const KvArea*> full_areas(const LayerPlan& p) const {
        if (!p.full || kv_heads == 0) { return {}; }
        if (kv.sealed()) { return {&p.k_codes, &p.v_codes}; }
        if (!kv.quantized()) { return {&p.k, &p.v}; }
        return {&p.k_codes, &p.k_scales, &p.v_codes, &p.v_scales};
    }

    static constexpr std::size_t kStagingRegions = 5;
    static constexpr int kHeadRows = 64;  // head columns per FP32 plane pass
    static constexpr int kMlpRows  = 512; // tokens per FP32 [gate; up] plane

    // Rows of a decode or verification call: a decode step of every sequence (up to
    // ops::kMaximumDecodeRows), a verification of one sequence's anchor and drafts, or of up to
    // three sequences' anchors and one draft each.
    [[nodiscard]] int decode_rows() const {
        return std::max<int>({int(options.sequences), int(verify_drafts) + 1,
                              verify_drafts > 0 ? 2 * std::min<int>(int(options.sequences), 3) : 1});
    }

    // Rows the staging buffers hold: a prompt chunk's tokens or a decode call's rows.
    [[nodiscard]] std::size_t staging_rows() const {
        return std::max<std::size_t>(options.prefill_chunk, std::size_t(decode_rows()));
    }

    [[nodiscard]] static std::size_t linear_bytes(const ops::SingleProjectionWeight& w,
                                                  int columns) {
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    w.policy, 1, std::max(columns, 1));
    }

    [[nodiscard]] static std::size_t linear_bytes(const JointProjection& w, int columns) {
        if (w.parts.size() == 1) { return linear_bytes(w.parts.front(), columns); }
        std::vector<ops::detail::GgufShape> shapes;
        for (const auto& part : w.parts) {
            shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
        }
        return ops::detail::gguf_project_workspace_bytes(shapes, 1, std::max(columns, 1));
    }

    // A block projection's policy in a prompt pass under fast_prefill.
    [[nodiscard]] static ops::LinearPolicy prompt_policy(const ops::SingleProjectionWeight& w) {
        return takes_nvfp4_int8(w) ? ops::LinearPolicy::AllowNvfp4Int8 : w.policy;
    }

    // A prompt chunk's workspace for projection w on fast_prefill's route.
    [[nodiscard]] static std::size_t prompt_linear_bytes(const ops::SingleProjectionWeight& w,
                                                         int columns) {
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    prompt_policy(w), 1, std::max(columns, 1));
    }

    [[nodiscard]] static std::size_t prompt_linear_bytes(const JointProjection& w, int columns) {
        return w.parts.size() == 1 ? prompt_linear_bytes(w.parts.front(), columns)
                                   : linear_bytes(w, columns);
    }

    std::size_t plan_workspace() const {
        // Every row-proportional buffer at the widest call: a prompt chunk or a decode call.
        const std::size_t t        = std::max<std::size_t>(options.prefill_chunk, decode_rows());
        const std::size_t h        = hidden;
        const std::size_t q_floats = std::size_t(query_heads) * head_dim;
        const std::size_t mlp_rows = std::min<std::size_t>(t, kMlpRows);
        std::size_t bytes          = 0;
        const auto add             = [&](std::size_t n) { bytes += round_up(n, kAlign); };
        add(t * h * 4);                         // residual
        add(t * h * 2);                         // normalized input
        add(t * h * 2);                         // MLP input
        // The drafter is constructed after this plan. Only a tap at the
        // final norm needs an extra FP32 plane. Earlier taps read the residual.
        if (options.dflash2 && root()) {
            const auto& taps = model.dflash2_config()->target_layer_ids;
            if (std::find(taps.begin(), taps.end(), layers.size()) != taps.end()) {
                add(t * h * 4);
            }
        }
        add(t * std::size_t(qkvg_rows) * 4);    // [Q; K; V; gate] FP32
        add(t * q_floats * 4);                  // q
        add(t * q_floats * 4);                  // attention out FP32
        add(t * q_floats * 2);                  // gated attention BF16
        // block_rest releases the attention output before mlp. The BF16
        // product survives the gate/up plane, which ends before the down
        // projection. head_logits runs after the last block scope closes.
        const auto product = round_up(t * std::size_t(width) * 2, kAlign);
        const auto gate_up = mlp_rows * 2 * std::size_t(width) * 4;
        const auto block   = product + std::max(gate_up, t * h * 4);
        const auto logits  = root() ? std::size_t(kHeadRows) * padded_vocab * 4 : 0;
        add(std::max(block, logits));
        add(t * std::size_t(prefill_ring) * 2); // sliding-window mask
        add(t * 2 * 4);                         // its attention windows
        add(t * 2 * 4);                         // the full-attention mask's windows
        if (kv_heads > 0) {
            add(gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, int(t)));
        }
        std::size_t linear = 0;
        // Rank 0 alone runs the head.
        if (root()) { linear = linear_bytes(head, kHeadRows); }
        // The blocks of a GGUF differ in their formats. A rank past the KV heads runs no attention
        // projections.
        for (const LayerPlan& p : layers) {
            linear = std::max(
                {linear, linear_bytes(p.gate_up, int(mlp_rows)), linear_bytes(p.down, int(t))});
            if (kv_heads > 0) {
                linear = std::max({linear, linear_bytes(p.qkvg, int(t)),
                                   linear_bytes(p.output, int(t))});
            }
            if (options.fast_prefill) {
                const int chunk = int(options.prefill_chunk);
                const int mlp   = int(std::min<std::size_t>(chunk, kMlpRows));
                linear = std::max({linear, prompt_linear_bytes(p.gate_up, mlp),
                                   prompt_linear_bytes(p.down, chunk)});
                if (kv_heads > 0) {
                    linear = std::max({linear, prompt_linear_bytes(p.qkvg, chunk),
                                       prompt_linear_bytes(p.output, chunk)});
                }
            }
        }
        add(linear);
            if (kv.quantized()) { // a decode call's F16 rows of a quantized full block
                add(std::size_t(decode_rows()) * 2 * kv_heads * head_dim * sizeof(__half));
            }
        if (kv.sealed() && kv_heads > 0) { // a pass's staged rows and its attention
            add(t * 2 * kv_heads * head_dim * sizeof(__half));
            add(std::max(sealed.workspace_bytes(1, int(t)),
                         sealed.workspace_bytes(decode_rows(), 1)));
        }
        // Host-VMM KV uses full_stage_k/v (or code planes aliased into it) rather than another
        // context-sized workspace plane beside it.
        add(std::max(
                kernels::decode_attention_workspace_floats(
                    decode_rows(), query_heads,
                    std::max(decode_splits_full, decode_splits_sliding)),
                kernels::decode_attention_workspace_floats(int(t), query_heads, 1)) *
            4);
        if (mean_kv) { // a decode pass's route mask and flash-attention output rows
            add(std::size_t(decode_rows()) * std::size_t(route_decode_slots) * sizeof(__half));
            add(std::size_t(decode_rows()) * q_floats * sizeof(float));
        }
        return bytes + (std::size_t(16) << 20);
    }

    // ---- KV storage -------------------------------------------------------------------------------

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

    [[nodiscard]] static models::SealedSequences::Layer sealed_layer(const LayerPlan& p) {
        return {.keys   = static_cast<std::uint8_t*>(p.k_codes.p),
                .values = static_cast<std::uint8_t*>(p.v_codes.p),
                .edges  = static_cast<std::uint8_t*>(p.edges.p)};
    }

    // Seals the pages that `sequence`'s rows [first, end) completed, once a decode step or a
    // verification's kept rows are the sequence's.
    void seal_rows(std::uint32_t sequence, std::uint32_t first, std::uint32_t end) {
        if (!kv.sealed() || kv_heads == 0 || first / kPagedKVPageSize == end / kPagedKVPageSize) {
            return;
        }
        std::vector<models::SealedSequences::Layer> full;
        for (const LayerPlan& p : layers) {
            if (p.full) { full.push_back(sealed_layer(p)); }
        }
        sealed.seal(full, sequence, first, end, stream);
    }

    // A call of `rows` rows over a sealed full block: queries [rows][query heads][D] in FP32 and
    // the staged keys and values [rows][KV heads][D] in F16.
    [[nodiscard]] models::SealedSequences::Call sealed_call(float* q, __half* k, __half* v,
                                                            int call_width, int batch) const {
        models::SealedSequences::Call call;
        call.queries = Tensor(q, DType::FP32, {head_dim, query_heads, call_width, batch});
        call.keys    = Tensor(k, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.values  = Tensor(v, DType::FP16, {head_dim, kv_heads, call_width, batch});
        call.width   = call_width;
        call.batch   = batch;
        call.scale   = 1.0f / std::sqrt(float(head_dim));
        return call;
    }

    // ---- Staging and products ---------------------------------------------------------------------

    // Tokens, positions, and when given sequences, a branch pass's slots and branch starts, to the
    // device.
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {},
               std::span<const std::int32_t> k = {}) {
        staged->synchronize();
        auto* host             = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = staging_rows();
        if (a.size() > rows || b.size() > rows || c.size() > rows || g.size() > rows ||
            k.size() > rows) {
            throw std::invalid_argument("muse_glimmer executor: staging overflow");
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

    // The staged tokens' rows, normalized (the embedding's weightless norm), into FP32 h [T][H].
    void embed(int tokens, float* h) {
        const auto* ids = static_cast<const std::int32_t*>(d_tokens.p);
        if (gguf_table) {
            ops::detail::table_rows(*gguf_table, ids, tokens, h, hidden, stream);
            kernels::rms_norm(h, nullptr, hidden, tokens, eps, nullptr, h, stream);
        } else {
            kernels::embed(embedding, ids, tokens, eps, h, nullptr, stream);
        }
    }

    // out FP32 [T][N] = w x for BF16 rows x [T][K].
    // In a prompt pass under fast_prefill a block projection takes prompt_policy's route.
    void project(const __nv_bfloat16* x, const ops::SingleProjectionWeight& w, float* out, int t,
                 bool gemv_order = false) {
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.weight.k, t});
        Tensor o(out, DType::FP32, {w.weight.n, t});
        if (gemv_order && t > 1) {
            return ops::nvfp4_decode_rows(in, w.weight, o, stream);
        }
        const ops::LinearPolicy policy =
            prompt_routes && &w != &head ? prompt_policy(w) : w.policy;
        ops::linear(in, w.weight, o, policy, *workspace, stream);
    }

    // The same of a joint projection: its parts' rows one after the other, the activation quantized
    // once for all of a GGUF's.
    void project(const __nv_bfloat16* x, const JointProjection& w, float* out, int t,
                 bool gemv_order = false) {
        if (w.parts.size() == 1) { return project(x, w.parts.front(), out, t, gemv_order); }
        const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.parts.front().weight.k, t});
        std::vector<ops::detail::GgufProduct> products(w.parts.size());
        std::int32_t row = 0;
        for (std::size_t i = 0; i < products.size(); ++i) {
            products[i].weight   = &w.parts[i].weight;
            products[i].row      = row;
            products[i].f32      = out;
            products[i].f32_rows = w.rows;
            row += w.parts[i].weight.n;
        }
        ops::detail::gguf_project(in, products, *workspace, stream);
    }

    // The attention sublayer's output y (FP32 [T][H]) into the residual: the ablation, the post
    // norm, and the MLP's normalized input.
    void attention_tail(const LayerPlan& p, float* h, const float* y, int t,
                        __nv_bfloat16* mlp_x) {
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.attention_lora;
        a.lora.sequences = static_cast<const std::int32_t*>(d_sequences.p);
        a.direction = p.attention_direction;
        a.strength  = p.attention_strength;
        a.post_norm = p.post_attention_norm;
        a.post_eps  = post_eps;
        a.next_norm = p.ffn_norm;
        a.next_eps  = eps;
        a.next_out  = mlp_x;
        kernels::tail(a, stream);
    }

    // The MLP of rows mlp_x into the residual, and the next block's normalized input (`next_out`,
    // and with `next_f32` FP32 too): its [gate; up] product in planes of kMlpRows tokens, SwiGLU,
    // the down product over every row, the ablation and the post norm.
    void mlp(const LayerPlan& p, float* h, const __nv_bfloat16* mlp_x, int t,
             const float* next_norm, __nv_bfloat16* next_out, float* next_f32, bool gemv_order) {
        auto scope = workspace->scope();
        auto* mid  = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * width * 2).data);
        {
            auto plane_scope = workspace->scope();
            const int rows   = std::min(t, kMlpRows);
            auto* gate_up    = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(rows) * 2 * width * 4).data);
            for (int at = 0; at < t; at += kMlpRows) {
                const int n = std::min(kMlpRows, t - at);
                project(mlp_x + std::int64_t(at) * hidden, p.gate_up, gate_up, n, gemv_order);
                kernels::swiglu(gate_up, n, width, mid + std::int64_t(at) * width, stream);
            }
        }
        auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        if (team != nullptr) {
            // Every rank's partial of its run of the middle rows, summed in FP32 into y.
            project(mid, p.down, team->partial(rank), t);
            team->exchange(rank, y, std::int64_t(t) * hidden, team->ranks());
        } else {
            project(mid, p.down, y, t, gemv_order);
        }
        kernels::TailArgs a;
        a.h         = h;
        a.y         = y;
        a.hidden    = hidden;
        a.tokens    = t;
        a.lora           = p.mlp_lora;
        a.lora.sequences = static_cast<const std::int32_t*>(d_sequences.p);
        a.direction = p.mlp_direction;
        a.strength  = p.mlp_strength;
        a.post_norm = p.post_ffn_norm;
        a.post_eps  = post_eps;
        a.next_norm = next_norm;
        a.next_eps  = eps;
        a.next_out  = next_out;
        a.next_f32  = next_f32;
        kernels::tail(a, stream);
    }

    // The o-projection of the gated attention rows (BF16 [T][Hq D]) and the block's rest: the MLP
    // and the next block's input (x; after the last block the final-normed rows, and into
    // final_f32 when the drafter reads them). A rank past the KV heads has no rows (`gated` null)
    // and adds nothing to the sum of the attending ranks' partials.
    void block_rest(std::size_t li, float* h, const __nv_bfloat16* gated, int t, __nv_bfloat16* x,
                    __nv_bfloat16* mlp_x, float* final_f32, bool gemv_order = false) {
        const LayerPlan& p = layers[li];
        {
            auto scope = workspace->scope();
            auto* y = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
            if (team != nullptr) {
                if (kv_heads > 0) { project(gated, p.output, team->partial(rank), t); }
                team->exchange(rank, y, std::int64_t(t) * hidden, attending);
            } else {
                project(gated, p.output, y, t, gemv_order);
            }
            attention_tail(p, h, y, t, mlp_x);
        }
        const bool last = li + 1 == layers.size();
        mlp(p, h, mlp_x, t, last ? final_norm : layers[li + 1].input_norm, x,
            last ? final_f32 : nullptr, gemv_order);
    }

    // The head of `rows` final-normed rows x into logits_bf16 columns [first, first + rows), on
    // rank 0.
    void head_logits(const __nv_bfloat16* rows_x, int rows, int first, bool gemv_order = false) {
        if (!root()) { return; }
        for (int at = 0; at < rows; at += kHeadRows) {
            const int n = std::min(kHeadRows, rows - at);
            auto scope  = workspace->scope();
            auto* plane = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(n) * padded_vocab * 4).data);
            project(rows_x + std::int64_t(at) * hidden, head, plane, n, gemv_order);
            kernels::softcap(plane, padded_vocab, vocab, n, multiplier, cap,
                             static_cast<__nv_bfloat16*>(logits_bf16.p) +
                                 std::int64_t(first + at) * vocab,
                             stream);
        }
    }

    // ---- Prompt chunks ----------------------------------------------------------------------------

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

    // With `branches` (forward_branches): the chunk is those branches' tokens one after another,
    // each continuing the sequence at its position, and `logit_rows` is their count. With `shared`
    // (forward_prompt_branches) the chunk's first `shared` tokens continue the sequence ahead of
    // the branches, which continue it from there; the sequence keeps those rows and stops there.
    void forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                 std::uint32_t logit_rows, std::span<const std::uint32_t> branches = {},
                 std::uint32_t shared = 0, std::uint32_t state_at = 0) {
        const int t = int(tokens.size());
        if (sequence >= options.sequences || t <= 0 || std::uint32_t(t) > options.prefill_chunk ||
            logit_rows > std::min<std::uint32_t>(t, kMaxLogitRows) ||
            (logit_rows == 0 && !branches.empty())) {
            throw std::invalid_argument("muse_glimmer forward: invalid call");
        }
        if (!branches.empty() &&
            (logit_rows != branches.size() || shared >= std::uint32_t(t) ||
             std::accumulate(branches.begin(), branches.end(), std::uint64_t{0}) !=
                 std::uint64_t(t) - shared ||
             std::find(branches.begin(), branches.end(), 0U) != branches.end())) {
            throw std::invalid_argument("muse_glimmer forward_branches: invalid branches");
        }
        if (dflash_shortlist && branches.empty()) { note_dflash_prompt(tokens); }
        const std::uint32_t first = positions[sequence];
        std::vector<PassPiece> pieces{PassPiece{.sequence   = sequence,
                                                .first      = first,
                                                .t          = t,
                                                .logit_rows = int(logit_rows),
                                                .state_at   = state_at}};
        const bool window_tail =
            windowed_prefill && branches.empty() && shared == 0 && first > 0 &&
            std::uint64_t(first) + std::uint64_t(t) > options.kvmem_prefill_window;
        const bool final_probe = window_tail && logit_rows > 0;
        const bool periodic_probe =
            window_tail && !final_probe && logit_rows == 0 &&
            (prefill_next_probe == 0 ||
             std::uint64_t(first) + std::uint64_t(t) >= prefill_next_probe);
        if (!final_probe && !periodic_probe) {
            pass(pieces, tokens, branches, shared);
            decode_q_origin       = positions[sequence];
            decode_q_origin_valid = true;
            return;
        }
        // The final prompt chunk runs a probe pass with the bounded window to obtain the request's
        // query rows and select pages; its second pass attends those older pages so the first
        // logits and decode state see the retrieved context. A periodic probe (every half window)
        // does the same with the chunk's own rows and carries a bounded set of structural and hot
        // pages into later chunks, so intermediate chunks no longer write KV with only the local
        // window and the opening pages in view. Sliding layers keep their own ring: back it up
        // across the probe pass and restore it before the real pass.
        const std::uint32_t saved_ring_floor = ring_floor[sequence];
        std::vector<std::uint8_t*> ring_src;
        std::vector<std::size_t> ring_bytes;
        std::size_t backup_bytes = 0;
        if (kv_heads > 0) {
            for (const LayerPlan& p : layers) {
                if (p.full || p.k.bytes == 0 || p.v.bytes == 0) { continue; }
                ring_src.push_back(static_cast<std::uint8_t*>(p.k.p));
                ring_bytes.push_back(p.k.bytes);
                backup_bytes += p.k.bytes;
                ring_src.push_back(static_cast<std::uint8_t*>(p.v.p));
                ring_bytes.push_back(p.v.bytes);
                backup_bytes += p.v.bytes;
            }
        }
        std::vector<std::uint8_t> ring_backup(backup_bytes);
        if (backup_bytes != 0) {
            for (std::size_t i = 0, off = 0; i < ring_src.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(ring_backup.data() + off, ring_src[i], ring_bytes[i],
                                           cudaMemcpyDeviceToHost, stream));
                off += ring_bytes[i];
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::vector<std::size_t> saved_query_sizes(query_rows.size());
        for (std::size_t i = 0; i < query_rows.size(); ++i) {
            saved_query_sizes[i] = query_rows[i].size();
        }
        const std::vector<std::uint32_t> saved_query_counts = query_counts;
        const std::uint32_t saved_query_begin = query_begin;
        const std::uint32_t saved_query_count = query_count;
        std::vector<std::vector<float>> saved_periodic_rows;
        std::vector<std::uint32_t> saved_periodic_counts;
        if (periodic_probe) {
            saved_periodic_rows.swap(query_rows);
            saved_periodic_counts.swap(query_counts);
            query_rows.assign(13, {});
            query_counts.assign(13, 0u);
            query_begin = first;
            query_count = std::uint32_t(t);
        }
        prefill_probe_pass = true;
        pass(pieces, tokens, branches, shared);
        prefill_probe_pass = false;
        if (periodic_probe) {
            select_history(first + std::uint32_t(t));
            update_prefill_carry(first + std::uint32_t(t));
            query_rows.swap(saved_periodic_rows);
            query_counts.swap(saved_periodic_counts);
            query_begin = saved_query_begin;
            query_count = saved_query_count;
        } else {
            // The probe pass's query captures and mean sums belong to the probe only; the real pass
            // re-captures the same rows so the scorer sees one copy.
            for (std::size_t i = 0; i < query_rows.size(); ++i) {
                query_rows[i].resize(saved_query_sizes[i]);
            }
            query_counts = saved_query_counts;
        }
        prefill_next_probe = first + std::uint32_t(t) + prefill_probe_interval;
        if (backup_bytes != 0) {
            for (std::size_t i = 0, off = 0; i < ring_src.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(ring_src[i], ring_backup.data() + off, ring_bytes[i],
                                           cudaMemcpyHostToDevice, stream));
                off += ring_bytes[i];
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        positions[sequence]  = first;
        ring_floor[sequence] = saved_ring_floor;
        const std::uint32_t first_block = first / 64;
        mean_stats_written             = std::min(mean_stats_written, first_block);
        prefill_extra_pages = active_pages;
        pass(pieces, tokens, branches, shared);
        prefill_extra_pages.clear();
        decode_q_origin       = positions[sequence];
        decode_q_origin_valid = true;
    }

    void forward_pieces(std::span<const PromptPiece> in) {
        if (in.empty() || in.size() > options.sequences) {
            throw std::invalid_argument("muse_glimmer forward_pieces: invalid call");
        }
        std::vector<PassPiece> pieces;
        std::vector<std::int32_t> tokens;
        std::vector<char> seen(options.sequences, 0);
        for (const PromptPiece& piece : in) {
            if (piece.sequence >= options.sequences || seen[piece.sequence] != 0 ||
                piece.tokens.empty()) {
                throw std::invalid_argument("muse_glimmer forward_pieces: invalid piece");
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
            throw std::invalid_argument("muse_glimmer forward_pieces: more tokens than a prompt "
                                        "chunk");
        }
        if (dflash_shortlist) {
            for (const PromptPiece& piece : in) { note_dflash_prompt(piece.tokens); }
        }
        pass(pieces, tokens, {}, 0);
        for (const PromptPiece& piece : in) {
            decode_q_origin       = positions[piece.sequence];
            decode_q_origin_valid = true;
        }
    }

    // Executor::score: chunks of one head call's rows. A rank past 0 runs the same chunks and
    // reads no logits.
    void score(std::uint32_t sequence, std::span<const std::int32_t> tokens, std::size_t first_row,
               const LogitRows& take) {
        static const LogitRows none = [](std::size_t, const Tensor&) {};
        const ScoreRows rows{.take = root() ? &take : &none, .first = first_row};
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

    // A prompt piece's rows over its sequence's sealed cache: the rows it keeps in one call, then
    // each branch's in its own, which continues the sequence from them. `out` is null in a pass
    // that stores its rows alone.
    void sealed_piece(const LayerPlan& p, const PassPiece& pc, float* q, __half* k, __half* v,
                      const std::int32_t* d_pos, std::span<const std::uint32_t> branches,
                      std::uint32_t shared, __nv_bfloat16* out) {
        const auto run = [&](int row, int call_width, bool branch) {
            if (call_width == 0) { return; }
            auto call      = sealed_call(q + std::int64_t(row) * query_heads * head_dim,
                                         k + std::int64_t(row) * kv_heads * head_dim,
                                         v + std::int64_t(row) * kv_heads * head_dim, call_width, 1);
            call.positions = d_pos + row;
            call.sequences = static_cast<const std::int32_t*>(d_identity.p) + pc.sequence;
            call.branch    = branch;
            call.out = out == nullptr ? nullptr : out + std::int64_t(row) * query_heads * head_dim;
            const auto layer = sealed_layer(p);
            sealed.attend(layer, call, *workspace, stream);
            if (!branch && call_width <= kPagedKVPageSize) {
                const std::uint32_t first = pc.first + std::uint32_t(row);
                sealed.seal({&layer, 1}, pc.sequence, first, first + std::uint32_t(call_width),
                            stream);
            }
        };
        int row = branches.empty() ? pc.t : int(shared);
        run(0, row, false);
        for (const std::uint32_t branch_width : branches) {
            run(row, int(branch_width), true);
            row += int(branch_width);
        }
    }

    // Block `li` of a prompt pass over the rows of `pieces` (t in all, at h and x), with the masks
    // and positions pass() staged for them: its keys, values and attention piece by piece, then
    // the rest over every row, and the drafter's taps of rows [tap_first, tap_first + tap_rows).
    // False when it was a last full block that only wrote its keys and values (`kv_only`, no
    // logits, and no drafter tap of its output).
    bool run_block(std::size_t li, std::span<const PassPiece> pieces, int t, float* h,
                   __nv_bfloat16* x, __nv_bfloat16* mlp_x, float* final_f32, __half* mask_ring,
                   __half* mask_full, const Windows& windows, int widest,
                   const std::int32_t* d_pos, bool kv_only, bool last_tap,
                   std::span<const std::uint32_t> branches, std::uint32_t shared, int tap_first,
                   int tap_rows) {
        const bool branching            = !branches.empty();
        const int q_floats              = query_heads * head_dim;
        const std::int64_t stage_stride = std::int64_t(prefill_ring) * head_dim;
        const std::int64_t prompt_stride = std::int64_t(prompt_alloc_slots) * head_dim;
        const LayerPlan& p = layers[li];
        if (kv_heads == 0) {
            // A rank past the KV heads: the block's rest, where the attending ranks run it.
            if (kv_only && p.full && li + 1 == layers.size() && !last_tap) { return false; }
            block_rest(li, h, nullptr, t, x, mlp_x, final_f32);
            return true;
        }
        auto layer_scope   = workspace->scope();
        auto* qkvg =
            static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * qkvg_rows * 4).data);
        project(x, p.qkvg, qkvg, t);
        auto* q = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
        const bool quantized = p.full && kv.quantized();
        const bool seals     = p.full && kv.sealed();
        const bool attends   = !(kv_only && p.full && li + 1 == layers.size() && !last_tap);
        float* attn          = nullptr;
        void* fa_space       = nullptr;
        std::size_t fa_bytes = 0;
        // The gated attention rows, BF16; a sealed block attends into them, then gates in place.
        __nv_bfloat16* gated = nullptr;
        // A sealed block's staged rows.
        __half* sealed_rows = nullptr;
        bool fallback_gated = false;
        if (attends) {
            gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(t) * q_floats * 2).data);
        }
        if (seals) {
            sealed_rows = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(t) * 2 * kv_heads * head_dim * sizeof(__half))
                    .data);
        } else if (attends) {
            attn = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * q_floats * 4).data);
            fa_bytes =
                gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, widest);
            // Pascal's flash attention keeps no stream-k partials: its workspace is empty.
            if (fa_bytes != 0) { fa_space = workspace->alloc_bytes(fa_bytes).data; }
        }
        for (const PassPiece& pc : pieces) {
            const int first = int(pc.first);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg + std::int64_t(pc.row) * qkvg_rows;
            qa.tokens      = pc.t;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = d_pos + pc.row;
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q + std::int64_t(pc.row) * q_floats;
            qa.sequence    = int(pc.sequence);
            qa.slots       = branching ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
            if (windowed_prefill && p.full) {
                if (branching || pieces.size() != 1) {
                    throw std::logic_error(
                        "Muse Glimmer windowed prefill supports one non-branching piece");
                }
                const std::int64_t stage_stride =
                    std::int64_t(prefill_stage_slots) * std::int64_t(head_dim);
                __half* stage_k = static_cast<__half*>(full_stage_k.p);
                __half* stage_v = static_cast<__half*>(full_stage_v.p);
                const int history_start =
                    std::max(0, first - int(options.kvmem_prefill_window)) / 64 * 64;
                const int H = first - history_start;
                // The last chunk's second pass also attends pages selected from its probe pass,
                // placed before the recent window in the staging buffer.
                std::vector<std::uint32_t> extra;
                const std::uint32_t limit_page = std::uint32_t(history_start / 64);
                const auto add_staged = [&](const std::vector<std::uint32_t>& pages) {
                    for (const std::uint32_t page : pages) {
                        if (page < limit_page) { extra.push_back(page); }
                    }
                };
                if (!prefill_extra_pages.empty()) {
                    // A probe chunk's second pass attends every page its selection picked.
                    add_staged(prefill_extra_pages);
                } else if (!prefill_carry_pages.empty()) {
                    // Later chunks keep the structural and hot pages of the latest probe in view.
                    add_staged(prefill_carry_pages);
                }
                // Keep the opening pages (BOS and the system preamble) in every staged window:
                // filling the recent window alone drops the prompt's framing from each chunk's
                // local attention and degrades the stored KV of facts deep in a long prompt.
                // They are the earliest tokens, so the chronological stage order is preserved.
                if (history_start > 0) {
                    const std::uint32_t preamble_limit = std::uint32_t(history_start / 64);
                    constexpr std::uint32_t kPreamblePages = 4;
                    for (std::uint32_t page = 0; page < std::min(kPreamblePages, preamble_limit);
                         ++page) {
                        if (std::find(extra.begin(), extra.end(), page) == extra.end()) {
                            extra.push_back(page);
                        }
                    }
                }
                std::sort(extra.begin(), extra.end());
                extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
                if (extra.size() > std::size_t(mean_pages + 8)) {
                    extra.resize(std::size_t(mean_pages + 8));
                }
                const int S = int(extra.size()) * 64;
                if (S + H + pc.t > int(prefill_stage_slots)) {
                    throw std::logic_error("Muse Glimmer windowed prefill stage overflow");
                }
                qa.k_cache     = stage_k;
                qa.v_cache     = stage_v;
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = stage_stride;
                qa.ring        = 0;
                qa.slots       = nullptr;
                qa.slot_offset = S - history_start;
                kernels::qkv_post(qa, stream);
                store_rows(p, stage_k, stage_v, stage_stride, S + H, pc.t, first, 0, nullptr, nullptr);
                for (const auto& [plane, dst] :
                     {std::pair{p.k_plane, stage_k}, std::pair{p.v_plane, stage_v}}) {
                    kernels::KvLoadArgs load;
                    load.src             = plane;
                    load.sequence        = 0;
                    load.heads           = kv_heads;
                    load.dst             = dst;
                    load.dst_head_stride = stage_stride;
                    // Selected older pages at the front, followed by the recent window.
                    for (std::size_t run = 0; run < extra.size();) {
                        std::size_t end = run + 1;
                        while (end < extra.size() && extra[end] == extra[end - 1] + 1) { ++end; }
                        load.begin     = int(extra[run]) * 64;
                        load.end       = int(extra[end - 1] + 1) * 64;
                        load.dst_begin = int(run) * 64;
                        kernels::kv_load(load, stream);
                        run = end;
                    }
                    if (H > 0) {
                        load.begin     = history_start;
                        load.end       = first;
                        load.dst_begin = S;
                        kernels::kv_load(load, stream);
                    }
                    load.begin     = first;
                    load.end       = first + pc.t;
                    load.dst_begin = S + H;
                    kernels::kv_load(load, stream);
                }
                float* piece_q = q + std::int64_t(pc.row) * q_floats;
                if (p.k_plane.rotated) {
                    ops::kv128::rotate_queries(piece_q, std::int64_t(pc.t) * query_heads, stream);
                }
                capture_query(li, first, pc.t, piece_q, q_floats);
                const int count        = first + pc.t;
                const int first_block  = first / 64;
                const int blocks       = (count + 63) / 64 - first_block;
                const std::size_t width = std::size_t(kv_heads) * head_dim;
                if (blocks > 0) {
                    kernels::mean_k_sum_blocks_stage(
                        stage_k + std::size_t(S) * head_dim,
                        static_cast<float*>(sum_scratch.p) +
                            (std::size_t(li / 4) * mean_stats_max_blocks +
                             std::size_t(first_block)) * width,
                        history_start / 64, first_block, blocks, count, kv_heads, stage_stride,
                        stream);
                    CUDA_CHECK(cudaGetLastError());
                }
                if (li == 51) {
                    const std::uint32_t full_tokens = (std::uint32_t(count) / 64 * 64);
                    if (full_tokens > registered_tokens) {
                        selector->register_append(full_tokens - registered_tokens);
                        registered_tokens = full_tokens;
                    }
                    if (pc.logit_rows) { select_history(first + pc.t); }
                }
                if (attends) {
                    const int fa_slots = int(round_up(std::size_t(S + H + pc.t), 256));
                    kernels::build_mask(mask_full, pc.t, fa_slots, S + H, 0, 0, stream, nullptr, 0);
                    gguf::FlashAttentionArgs fa;
                    fa.head_dim        = head_dim;
                    fa.query_heads     = query_heads;
                    fa.kv_heads        = kv_heads;
                    fa.tokens          = pc.t;
                    fa.q               = piece_q;
                    fa.q_token_stride  = q_floats;
                    fa.k               = stage_k;
                    fa.v               = stage_v;
                    fa.row_bytes       = std::int64_t(head_dim) * 2;
                    fa.head_bytes      = stage_stride * 2;
                    fa.slots           = fa_slots;
                    fa.first_position  = S + H;
                    fa.window          = 0;
                    fa.mask            = mask_full;
                    fa.mask_row_halves = std::int64_t(fa_slots);
                    fa.windows         = nullptr;
                    fa.out             = attn;
                    fa.scale           = 1.0f / std::sqrt(float(head_dim));
                    gguf::flash_attention(fa, fa_space, fa_bytes, stream);
                }
                continue;
            }
            // A sliding block attends over the staging ring: the window before the piece first
            // comes over from the sequence's ring, the piece's keys land there, and the window
            // that ends the piece goes back. A full block's keys and values land in the
            // sequence's cache, or a quantized one's in the F16 staging, from which they go into
            // its planes.
            const bool full_fallback = p.full && !seals && !mean_kv &&
                std::size_t(first) + std::size_t(pc.t) > prompt_alloc_slots;
            const std::int64_t seq_offset =
                quantized ? 0 : std::int64_t(pc.sequence) * p.seq_stride;
            __half* full_k = quantized ? static_cast<__half*>(full_stage_k.p)
                                       : static_cast<__half*>(p.k.p) + seq_offset;
            __half* full_v = quantized ? static_cast<__half*>(full_stage_v.p)
                                       : static_cast<__half*>(p.v.p) + seq_offset;
            if (seals) {
                const std::int64_t kv_floats = std::int64_t(kv_heads) * head_dim;
                __half* k                    = sealed_rows + std::int64_t(pc.row) * kv_floats;
                __half* v                    = k + std::int64_t(t) * kv_floats;
                qa.k_cache                   = k;
                qa.v_cache                   = v;
                qa.sequence                  = 0;
                qa.head_stride               = head_dim;
                qa.slots                     = static_cast<const std::int32_t*>(d_row_slots.p);
                kernels::qkv_post(qa, stream);
                sealed_piece(p, pc, qa.q_out, k, v, d_pos + pc.row, branches, shared,
                             attends ? gated + std::int64_t(pc.row) * q_floats : nullptr);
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
                qa.sequence    = 0;
                qa.head_stride = stage_stride;
                qa.ring        = prefill_ring;
            } else {
                // full_k and full_v start at the sequence's rows (or the staging's), so the
                // kernel adds no sequence offset.
                qa.k_cache     = const_cast<__half*>(full_k);
                qa.v_cache     = const_cast<__half*>(full_v);
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                if (quantized) {
                    qa.head_stride = prompt_stride;
                    if (full_fallback) { qa.slot_offset = -first; }
                } else {
                    qa.head_stride = p.head_stride;
                }
            }
            if (p.host_kv && !quantized && !full_fallback) {
                // Stage the committed prefix before writing this prompt chunk; the just-written
                // tail is staged separately below.
                kernels::HostKvStageArgs prefix{.k_src = static_cast<const __half*>(p.k.p) + seq_offset,
                                                .v_src = static_cast<const __half*>(p.v.p) + seq_offset,
                                                .k_dst = static_cast<__half*>(full_stage_k.p),
                                                .v_dst = static_cast<__half*>(full_stage_v.p),
                                                .src_slots = p.slots,
                                                .dst_slots = std::int64_t(prompt_alloc_slots),
                                                .heads = kv_heads,
                                                .head_dim = head_dim,
                                                .from_cell = 0,
                                                .cells = first};
                kernels::stage_host_kv(prefix, stream);
            }
            kernels::qkv_post(qa, stream);
            if (p.host_kv && !quantized && !full_fallback) {
                kernels::HostKvStageArgs tail{.k_src = static_cast<const __half*>(p.k.p) + seq_offset,
                                               .v_src = static_cast<const __half*>(p.v.p) + seq_offset,
                                               .k_dst = static_cast<__half*>(full_stage_k.p),
                                               .v_dst = static_cast<__half*>(full_stage_v.p),
                                               .src_slots = p.slots,
                                               .dst_slots = std::int64_t(prompt_alloc_slots),
                                               .heads = kv_heads,
                                               .head_dim = head_dim,
                                               .from_cell = first,
                                               .cells = first + pc.t};
                kernels::stage_host_kv(tail, stream);
                full_k = static_cast<__half*>(full_stage_k.p);
                full_v = static_cast<__half*>(full_stage_v.p);
            }
            if (quantized) {
                // The piece's rows into the planes (slot = position, a branch pass's too), then
                // every row up to the piece's end back into the staging as the planes hold them.
                if (full_fallback) {
                    store_rows(p, full_k, full_v, prompt_stride, 0, pc.t, first,
                               int(pc.sequence), nullptr, nullptr);
                } else {
                    store_rows(p, full_k, full_v, prompt_stride, first, pc.t, first,
                               int(pc.sequence), nullptr, nullptr);
                    if (p.host_kv && prefill_stage != nullptr && !mean_kv &&
                        pc.sequence == 0) {
                        if (!attends) {
                            CUDA_CHECK(cudaEventRecord(prefill_stage_free, stream));
                        } else {
                            // The prefix was prefetched on the copy stream; copy the new rows on
                            // the main stream, then convert the whole piece from the device stage.
                            copy_host_layer_range(p, *prefill_stage, first, pc.t, stream);
                            CUDA_CHECK(cudaStreamWaitEvent(stream, prefill_stage_ready, 0));
                            for (const auto& [plane, dst] :
                                 {std::pair{prefill_stage->k_plane, full_k},
                                  std::pair{prefill_stage->v_plane, full_v}}) {
                                kernels::KvLoadArgs load;
                                load.src             = plane;
                                load.sequence        = 0;
                                load.begin           = 0;
                                load.end             = first + pc.t;
                                load.heads           = kv_heads;
                                load.dst             = const_cast<__half*>(dst);
                                load.dst_head_stride = prompt_stride;
                                kernels::kv_load(load, stream);
                            }
                            CUDA_CHECK(cudaEventRecord(prefill_stage_free, stream));
                            auto next = std::lower_bound(host_kv_layers.begin(),
                                                         host_kv_layers.end(), li);
                            if (next != host_kv_layers.end() && *next == li) { ++next; }
                            if (next != host_kv_layers.end()) {
                                prefetch_prefill_host_layer(*next, first);
                            }
                        }
                    } else {
                        for (const auto& [plane, dst] :
                             {std::pair{p.k_plane, full_k}, std::pair{p.v_plane, full_v}}) {
                            if (!attends && !mean_kv) { break; }
                            kernels::KvLoadArgs load;
                            load.src             = plane;
                            load.sequence        = int(pc.sequence);
                            load.begin           = 0;
                            load.end             = first + pc.t;
                            load.heads           = kv_heads;
                            load.dst             = const_cast<__half*>(dst);
                            load.dst_head_stride = prompt_stride;
                            kernels::kv_load(load, stream);
                        }
                    }
                }
            }
            float* piece_q = q + std::int64_t(pc.row) * q_floats;
            if ((attends || mean_kv) && quantized && p.k_plane.rotated) {
                ops::kv128::rotate_queries(piece_q, std::int64_t(pc.t) * query_heads, stream);
            }
            if (mean_kv && p.full) {
                if (!quantized) {
                    // F16 host planes need their full prefix staged for the dense prefill
                    // attention and for Mean-K statistics. Quantized layers have just decoded
                    // the same prefix into full_stage_k/v above.
                    const auto pitch = std::size_t(p.head_stride) * sizeof(__half);
                    const auto width = std::size_t(pc.full_slots) * head_dim * sizeof(__half);
                    CUDA_CHECK(cudaMemcpy2DAsync(full_stage_k.p, pitch, p.k.host_owned.host, pitch,
                                                 width, kv_heads, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpy2DAsync(full_stage_v.p, pitch, p.v.host_owned.host, pitch,
                                                 width, kv_heads, cudaMemcpyHostToDevice, stream));
                    full_k = static_cast<__half*>(full_stage_k.p);
                    full_v = static_cast<__half*>(full_stage_v.p);
                }
                capture_query(li, first, pc.t, piece_q, q_floats);
                const int count = first + pc.t;
                const int first_block = first / 64;
                const int blocks = (count + 63) / 64 - first_block;
                const std::size_t width = std::size_t(kv_heads) * head_dim;
                kernels::mean_k_sum_blocks(
                    full_k,
                    static_cast<float*>(sum_scratch.p) +
                        (std::size_t(li / 4) * mean_stats_max_blocks +
                         std::size_t(first_block)) * width,
                    first_block, blocks, count, kv_heads, p.head_stride, stream);
                CUDA_CHECK(cudaGetLastError());
                if (li == 51) {
                    const std::uint32_t full_tokens = (std::uint32_t(count) / 64 * 64);
                    if (full_tokens > registered_tokens) {
                        selector->register_append(full_tokens - registered_tokens);
                        registered_tokens = full_tokens;
                    }
                    if (pc.logit_rows) { select_history(first + pc.t); }
                }
            }
            if (!attends) { continue; }
            if (full_fallback) {
                kernels::DecodeAttentionArgs da;
                da.q           = piece_q;
                da.batch       = pc.t;
                da.query_heads = query_heads;
                da.kv_heads    = kv_heads;
                da.seq_stride  = p.seq_stride;
                da.head_stride = p.head_stride;
                if (quantized) {
                    da.k_plane = p.k_plane;
                    da.v_plane = p.v_plane;
                } else {
                    da.k_cache = static_cast<const __half*>(p.k.p);
                    da.v_cache = static_cast<const __half*>(p.v.p);
                }
                da.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                da.positions = d_pos + pc.row;
                da.ring      = 0;
                da.window    = 0;
                da.splits    = 1;
                da.scale     = 1.0f / std::sqrt(float(head_dim));
                da.gate      = qkvg + std::int64_t(pc.row) * qkvg_rows +
                          std::int64_t(query_heads + 2 * kv_heads) * head_dim;
                da.gate_stride = qkvg_rows;
                da.out         = gated + std::int64_t(pc.row) * q_floats;
                da.partial     = static_cast<float*>(
                    workspace
                        ->alloc_bytes(
                            kernels::decode_attention_workspace_floats(pc.t, query_heads, 1) * 4)
                        .data);
                kernels::decode_attention(da, stream);
                fallback_gated = true;
                continue;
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
            fa.head_bytes =
                (p.full ? ((quantized || p.host_kv) ? prompt_stride : p.head_stride)
                        : stage_stride) *
                2;
            fa.slots      = p.full ? pc.full_slots : prefill_ring;
            fa.mask       = p.full ? mask_full + pc.mask_at
                                   : mask_ring + std::size_t(pc.row) * prefill_ring;
            fa.first_position = first;
            fa.window         = p.full ? 0 : window;
            fa.mask_row_halves = fa.slots;
            fa.windows = (p.full ? windows.full : windows.ring) + 2 * std::size_t(pc.row);
            fa.out     = attn + std::int64_t(pc.row) * q_floats;
            fa.scale   = 1.0f / std::sqrt(float(head_dim));
            gguf::flash_attention(fa, fa_space, fa_bytes, stream);
            // The window that ends the sequence's rows of the piece goes back: all of them, or a
            // branch pass's shared rows (the branches' rows lie past them, later in the ring).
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
        if (!fallback_gated) {
            kernels::GateArgs g;
            g.attn        = attn;
            g.attn_bf16   = seals ? gated : nullptr;
            g.qkvg        = qkvg;
            g.qkvg_stride = qkvg_rows;
            g.gate        = (query_heads + 2 * kv_heads) * head_dim;
            g.width       = q_floats;
            g.tokens      = t;
            g.out         = gated;
            kernels::gate(g, stream);
        }
        block_rest(li, h, gated, t, x, mlp_x, final_f32);
        store_tap(spine ? spine_tap_after[li] : -1, h, tap_first, tap_rows);
        return true;
    }

    // A prompt pass over the rows of `pieces` (one sequence each, consecutive rows in `tokens`):
    // the products, norms and MLPs run over all its rows at once, the keys, values and attention
    // of each piece over its own sequence. Branches come with one piece.
    void pass(std::vector<PassPiece>& pieces, std::span<const std::int32_t> tokens,
              std::span<const std::uint32_t> branches, std::uint32_t shared) {
        const int t = int(tokens.size());
        const PromptRoutes routes(*this, t);
        // No logits: a full last block only writes its keys and values (Executor::forward),
        // unless the drafter reads its output.
        const bool kv_only   = std::all_of(pieces.begin(), pieces.end(),
                                           [](const PassPiece& pc) { return pc.logit_rows == 0; });
        const bool branching = !branches.empty();
        if (windowed_prefill && (branching || pieces.size() != 1)) {
            throw std::logic_error(
                "Muse Glimmer windowed prefill supports one non-branching piece");
        }
        const bool several   = pieces.size() > 1;
        if (!host_kv_layers.empty() || bounded_prompt) {
            if (pieces.size() != 1 || branching) {
                throw std::invalid_argument(
                    "Muse Glimmer --kv-host-vmm/--muse-kv-resident requires a single "
                    "non-branching prompt piece");
            }
            ensure_prefill_stage();
            if (prefill_stage != nullptr) {
                prefetch_prefill_host_layer(host_kv_layers.front(),
                                            int(pieces.front().first));
            }
        }
        for (const PassPiece& pc : pieces) {
            if (pc.first + std::uint32_t(pc.t) > options.max_context) {
                throw std::invalid_argument("muse_glimmer forward: context capacity exceeded");
            }
        }
        for (const PassPiece& pc : pieces) { back(pc.sequence, pc.first + std::uint32_t(pc.t)); }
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
            slots                     = pos;
            starts.resize(t);
            for (std::size_t b = 0, row = shared; b < branches.size(); row += branches[b++]) {
                for (std::uint32_t j = 0; j < branches[b]; ++j) {
                    pos[row + j]    = std::int32_t(first + shared + j);
                    starts[row + j] = std::int32_t(row);
                }
            }
        }
        std::vector<std::int32_t> row_sequences;
        if (bounded_prompt || options.lora) {
            row_sequences.resize(t);
            for (const PassPiece& pc : pieces) {
                std::fill_n(row_sequences.begin() + pc.row, pc.t, std::int32_t(pc.sequence));
            }
        }
        stage(tokens, pos, row_sequences, slots, starts);
        const auto* d_branch_starts =
            branching ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(t) * hidden * 4).data);
        embed(t, h);
        if (receives_media) {
            // Branch rows continue the sequence with proposed tokens: only a chunk's shared rows
            // can be a prompt's media.
            for (const PassPiece& pc : pieces) {
                const int rows = branching ? int(shared) : pc.t;
                if (rows > 0) {
                    inject(pc.sequence, pc.first, rows, h + std::size_t(pc.row) * hidden);
                }
            }
        }
        // Masks: each piece's sliding ring (its rows of mask_ring) and full-attention prefix (its
        // rows of mask_full, one after another).
        auto* mask_ring = static_cast<__half*>(
            workspace->alloc_bytes(std::size_t(t) * prefill_ring * 2).data);
        auto* mask_full     = static_cast<__half*>(this->mask_full.p);
        std::size_t mask_at = 0;
        int widest          = 0;
        const bool full_masks =
            !windowed_prefill && mask_full != nullptr &&
            std::all_of(pieces.begin(), pieces.end(), [&](const PassPiece& pc) {
                return pc.first + std::uint32_t(pc.t) <= prompt_alloc_slots;
            });
        for (PassPiece& pc : pieces) {
            pc.full_slots = int(round_up(pc.first + std::uint32_t(pc.t), 256));
            pc.mask_at    = mask_at;
            if (full_masks) {
                mask_at += std::size_t(pc.t) * std::size_t(pc.full_slots);
            }
            widest = std::max(widest, pc.t);
            kernels::build_mask(mask_ring + std::size_t(pc.row) * prefill_ring, pc.t, prefill_ring,
                                int(pc.first), prefill_ring, window, stream, d_branch_starts,
                                int(shared));
            if (!full_masks) { continue; }
            kernels::build_mask(mask_full + pc.mask_at, pc.t, pc.full_slots, int(pc.first), 0, 0,
                                stream, d_branch_starts, int(shared));
        }
        const Windows windows =
            attention_windows(pieces, t, mask_ring, full_masks ? mask_full : nullptr);
        // Each block's normalized input rows; after the last block, the final-normed rows.
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(t) * hidden * 2).data);
        kernels::rms_norm(h, layers.front().input_norm, hidden, t, eps, x, nullptr, stream);
        // The drafter's taps of the rows each piece keeps (a branch pass's shared rows), those
        // within its window before `state_at` (or the end of the kept rows): earlier positions
        // leave the ring before any checkpoint or draft reads them. The pass stores one run of
        // rows, from the first piece's first tap on, and commits each piece's part to its lane.
        const auto kept_of = [&](const PassPiece& pc) { return branching ? int(shared) : pc.t; };
        const auto tap_from = [&](const PassPiece& pc) {
            const int kept = kept_of(pc);
            if (!options.dflash2) { return kept; }
            const std::int64_t end = pc.state_at == 0 ? std::int64_t(pc.first) + kept
                                                      : std::int64_t(pc.state_at);
            return int(std::clamp<std::int64_t>(
                end - tap_window - std::int64_t(pc.first), 0, kept));
        };
        const int kept_rows = branching ? int(shared) : t;
        const int tap_first =
            options.dflash2 ? pieces.front().row + tap_from(pieces.front()) : kept_rows;
        const int tap_rows  = kept_rows - tap_first;
        const bool last_tap = options.dflash2 && tap_rows > 0 && final_tap;
        float* final_f32    = last_tap && spine
                                  ? static_cast<float*>(
                                     workspace->alloc_bytes(std::size_t(t) * hidden * 4).data)
                                  : nullptr;
        bool finished = true;
        for (std::size_t li = 0; li < layers.size(); ++li) {
            if (!run_block(li, pieces, t, h, x, mlp_x, final_f32, mask_ring, mask_full, windows,
                           widest, d_pos, kv_only, last_tap, branches, shared, tap_first,
                           tap_rows)) {
                finished = false;
                break;
            }
        }
        if (finished && last_tap) { store_tap(spine_final_tap, final_f32, tap_first, tap_rows); }
        if (spine && tap_rows > 0 && !prefill_probe_pass) {
            for (const PassPiece& pc : pieces) {
                const int from = tap_from(pc);
                spine->commit(spine->lane(pc.sequence), pc.first + std::uint32_t(from),
                              std::uint32_t(pc.row + from - tap_first),
                              std::uint32_t(kept_of(pc) - from), stream);
            }
        }
        if (branching) {
            // Each branch's last row to the front, in branch order; a branch's last row lies at or
            // past its index, so no copy overwrites a later one's source. The sequence ends after
            // its shared rows, its window there.
            const PassPiece& pc = pieces.front();
            std::size_t row     = shared;
            for (std::size_t b = 0; b < branches.size() && root(); ++b) {
                row += branches[b];
                if (row - 1 == b) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(b) * hidden,
                                           x + std::int64_t(row - 1) * hidden,
                                           std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                           stream));
            }
            head_logits(x, pc.logit_rows, 0);
            positions[pc.sequence]  = pc.first + shared;
            ring_floor[pc.sequence] = pc.first + shared;
            return;
        }
        if (!kv_only && !several) {
            const PassPiece& pc = pieces.front();
            head_logits(x + std::int64_t(t - pc.logit_rows) * hidden, pc.logit_rows, 0);
        } else if (!kv_only) {
            // Each logit piece's last row to the front, in piece order; a piece's last row lies at
            // or past its index, so no copy overwrites a later one's source.
            int column = 0;
            for (const PassPiece& pc : pieces) {
                if (pc.logit_rows == 0) { continue; }
                const int row = pc.row + pc.t - 1;
                if (row != column && root()) {
                    CUDA_CHECK(cudaMemcpyAsync(x + std::int64_t(column) * hidden,
                                               x + std::int64_t(row) * hidden,
                                               std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice,
                                               stream));
                }
                ++column;
            }
            head_logits(x, column, 0);
        }
        for (const PassPiece& pc : pieces) {
            positions[pc.sequence]  = pc.first + std::uint32_t(pc.t);
            ring_floor[pc.sequence] = pc.first + std::uint32_t(pc.t);
        }
    }

    // ---- Decode -----------------------------------------------------------------------------------

    // Copies positions [first, first + count) of one Host-VMM layer's planes from pinned host
    // memory into a device staging slot. Both layouts match a layer's own KvArea strides.
    void copy_host_layer_range(const LayerPlan& p, HostKvStage& stage, int first, int count,
                               cudaStream_t cs) {
        if (count <= 0) { return; }
        const auto copy = [&](void* dst, const void* src, std::size_t position_bytes,
                              std::size_t row_bytes) {
            if (position_bytes == 0 || row_bytes == 0 || src == nullptr || dst == nullptr) {
                return;
            }
            auto* d = static_cast<std::uint8_t*>(dst) + std::size_t(first) * position_bytes;
            const auto* s =
                static_cast<const std::uint8_t*>(src) + std::size_t(first) * position_bytes;
            CUDA_CHECK(cudaMemcpy2DAsync(d, row_bytes, s, row_bytes,
                                         std::size_t(count) * position_bytes,
                                         std::size_t(kv_heads), cudaMemcpyDeviceToDevice, cs));
        };
        if (kv.quantized()) {
            copy(stage.k_codes, p.k_codes.p, p.k_codes.position_bytes, p.k_codes.row_bytes);
            copy(stage.k_scales, p.k_scales.p, p.k_scales.position_bytes, p.k_scales.row_bytes);
            copy(stage.v_codes, p.v_codes.p, p.v_codes.position_bytes, p.v_codes.row_bytes);
            copy(stage.v_scales, p.v_scales.p, p.v_scales.position_bytes, p.v_scales.row_bytes);
        } else {
            copy(stage.k, p.k.p, p.k.position_bytes, p.k.row_bytes);
            copy(stage.v, p.v.p, p.v.position_bytes, p.v.row_bytes);
        }
    }

    kernels::HostPlaneStageArgs host_plane_args(const LayerPlan& p, HostKvStage& stage,
                                                bool tail, int rows) const {
        kernels::HostPlaneStageArgs a;
        a.heads     = kv_heads;
        a.rows      = rows;
        a.bucket    = tail ? int(kHostDmaBucketTokens) : 0;
        a.tail      = tail;
        a.positions = static_cast<const std::int32_t*>(d_positions.p);
        const auto add = [&](const void* src, void* dst, std::size_t row_bytes,
                             std::size_t position_bytes) {
            const int i        = a.planes++;
            a.src[i]           = static_cast<const std::uint8_t*>(src);
            a.dst[i]           = static_cast<std::uint8_t*>(dst);
            a.row_bytes[i]     = std::int64_t(row_bytes);
            a.position_bytes[i] = int(position_bytes);
        };
        if (kv.quantized()) {
            add(p.k_codes.p, stage.k_codes, p.k_codes.row_bytes, p.k_codes.position_bytes);
            add(p.k_scales.p, stage.k_scales, p.k_scales.row_bytes, p.k_scales.position_bytes);
            add(p.v_codes.p, stage.v_codes, p.v_codes.row_bytes, p.v_codes.position_bytes);
            add(p.v_scales.p, stage.v_scales, p.v_scales.row_bytes, p.v_scales.position_bytes);
        } else {
            add(p.k.p, stage.k, p.k.row_bytes, p.k.position_bytes);
            add(p.v.p, stage.v, p.v.row_bytes, p.v.position_bytes);
        }
        return a;
    }

    // Starts an asynchronous copy of a Host-VMM layer's prefix [0, count) into one staging slot
    // on the host-copy stream. `ordinal` is the layer's index in host_kv_layers; its slot is
    // reused once the layer that last used it has finished its attention.
    void prefetch_host_layer(std::size_t ordinal, int count) {
        const std::size_t slots = std::size_t(host_stage_count);
        const LayerPlan& p      = layers[host_kv_layers[ordinal]];
        HostKvStage& stage      = *host_kv_stages[ordinal % slots];
        if (ordinal >= slots) {
            CUDA_CHECK(cudaStreamWaitEvent(host_copy_stream, host_layer_done[ordinal - slots],
                                           0));
        }
        copy_host_layer_range(p, stage, 0, count, host_copy_stream);
        CUDA_CHECK(cudaEventRecord(host_layer_ready[ordinal], host_copy_stream));
    }

    std::uint32_t host_graph_key(std::uint32_t key, int start_pos) const {
        if (host_kv_layers.empty()) { return key; }
        const std::uint32_t bucket =
            std::uint32_t(std::max(start_pos, 0)) / kHostDmaBucketTokens;
        return (key & 0xFFFFu) | ((bucket + 1u) << 16);
    }

    void prefetch_prefill_host_layer(std::size_t layer_index, int prefix_count) {
        const LayerPlan& p = layers[layer_index];
        CUDA_CHECK(cudaStreamWaitEvent(host_copy_stream, prefill_stage_free, 0));
        copy_host_layer_range(p, *prefill_stage, 0, prefix_count, host_copy_stream);
        CUDA_CHECK(cudaEventRecord(prefill_stage_ready, host_copy_stream));
    }

    // Allocates the optional single-layer prefill staging only while a prompt is being prefilled:
    // it is freed before decode so the device keeps that memory free for CUDA graph instances.
    void ensure_prefill_stage() {
        if (prefill_stage != nullptr || bounded_prompt || host_copy_stream == nullptr ||
            kv_heads <= 0 || !kv.quantized()) {
            return;
        }
        const std::size_t slots = std::size_t(global_slots);
        const std::size_t code_k = kv_code_bytes(kv.key);
        const std::size_t scale_k = kv_scale_bytes(kv.key);
        const std::size_t code_v = kv_code_bytes(kv.value);
        const std::size_t scale_v = kv_scale_bytes(kv.value);
        const std::size_t k_codes_bytes = std::size_t(kv_heads) * slots * code_k;
        const std::size_t k_scales_bytes = std::size_t(kv_heads) * slots * scale_k;
        const std::size_t v_codes_bytes = std::size_t(kv_heads) * slots * code_v;
        const std::size_t v_scales_bytes = std::size_t(kv_heads) * slots * scale_v;
        const std::size_t bytes =
            k_codes_bytes + k_scales_bytes + v_codes_bytes + v_scales_bytes;
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        constexpr std::size_t kPrefetchHeadroom = std::size_t(192) << 20;
        if (free_bytes <= bytes + kPrefetchHeadroom) { return; }
        prefill_stage_buf = std::make_unique<DeviceBuffer>(bytes);
        auto stage        = std::make_unique<HostKvStage>();
        auto* base        = static_cast<std::uint8_t*>(prefill_stage_buf->p);
        std::size_t off   = 0;
        stage->k_codes    = base;
        off += k_codes_bytes;
        stage->k_scales = base + off;
        off += k_scales_bytes;
        stage->v_codes = base + off;
        off += v_codes_bytes;
        stage->v_scales = base + off;
        const auto make_view = [&](void* codes_p, void* scales_p, std::size_t code_bytes,
                                   std::size_t scale_bytes, KvCoding coding, bool rotated) {
            KvPlaneView view;
            view.codes      = static_cast<std::uint8_t*>(codes_p);
            view.scales     = static_cast<std::uint8_t*>(scales_p);
            view.code_row   = std::int64_t(code_bytes);
            view.scale_row  = std::int64_t(scale_bytes);
            view.code_head  = std::int64_t(slots * code_bytes);
            view.scale_head = std::int64_t(slots * scale_bytes);
            view.code_seq   = view.code_head * kv_heads;
            view.scale_seq  = view.scale_head * kv_heads;
            view.coding     = coding;
            view.rotated    = rotated;
            return view;
        };
        stage->k_plane =
            make_view(stage->k_codes, stage->k_scales, code_k, scale_k, kv.key, kv.rotated_keys);
        stage->v_plane =
            make_view(stage->v_codes, stage->v_scales, code_v, scale_v, kv.value, false);
        prefill_stage = std::move(stage);
        CUDA_CHECK(cudaEventRecord(prefill_stage_free, stream));
        std::fprintf(stderr, "Muse Glimmer: prefill Host-VMM prefetch staging %.0f MiB\n",
                     double(bytes) / 1048576.0);
    }

    void release_prefill_stage() {
        if (prefill_stage == nullptr) { return; }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host_copy_stream != nullptr) { CUDA_CHECK(cudaStreamSynchronize(host_copy_stream)); }
        prefill_stage.reset();
        prefill_stage_buf.reset();
    }

    // A decode call's gated attention over the F16 caches or the quantized planes.
    void decode_planes(const LayerPlan& p, const float* q, const float* qkvg, int b,
                       __nv_bfloat16* out, bool pair_rows, bool tree, const int* route = nullptr,
                       const __half* route_mask = nullptr, int route_slots = 0,
                       const HostKvStage* stage = nullptr) {
        auto scope       = workspace->scope();
        const int splits = p.full ? decode_splits_full : decode_splits_sliding;
        if (mean_kv && p.full && route != nullptr && route_mask != nullptr && !tree) {
            // The gathered rows are a plain F16 cache: one masked flash-attention launch replaces
            // the scalar decode kernel for single rows and each verification round alike.
            const int q_floats = query_heads * head_dim;
            float* fa_out = static_cast<float*>(
                workspace->alloc_bytes(std::size_t(b) * std::size_t(q_floats) * sizeof(float)).data);
            const std::size_t fa_bytes =
                gguf::flash_attention_workspace_bytes(head_dim, query_heads, kv_heads, b);
            void* fa_space = workspace->alloc_bytes(fa_bytes).data;
            gguf::FlashAttentionArgs fa;
            fa.head_dim        = head_dim;
            fa.query_heads     = query_heads;
            fa.kv_heads        = kv_heads;
            fa.tokens          = b;
            fa.q               = q;
            fa.q_token_stride  = q_floats;
            fa.k               = p.res_k.p;
            fa.v               = p.res_v.p;
            fa.row_bytes       = std::int64_t(head_dim) * 2;
            fa.head_bytes      = gather_head_stride * 2;
            fa.slots           = route_slots;
            fa.first_position  = route_slots - b;
            fa.window          = 0;
            fa.mask            = route_mask;
            fa.mask_row_halves = std::int64_t(route_slots);
            fa.windows         = nullptr;
            fa.out             = fa_out;
            fa.scale           = 1.0f / std::sqrt(float(head_dim));
            gguf::flash_attention(fa, fa_space, fa_bytes, stream);
            kernels::GateArgs g;
            g.attn        = fa_out;
            g.qkvg        = qkvg;
            g.qkvg_stride = qkvg_rows;
            g.gate        = (query_heads + 2 * kv_heads) * head_dim;
            g.width       = q_floats;
            g.tokens      = b;
            g.out         = out;
            kernels::gate(g, stream);
            return;
        }
        kernels::DecodeAttentionArgs da;
        da.q           = q;
        da.route       = route;
        da.route_gathered = mean_kv && p.full && route != nullptr;
        // A Host-VMM layer's decode attention reads the layer's device staging slot, copied from
        // the pinned host planes ahead of attention; a non-staged layer reads its own cache.
        const bool host_stage = stage != nullptr && p.full && !mean_kv;
        da.k_cache     = host_stage && !kv.quantized()
                             ? static_cast<const __half*>(stage->k)
                             : (da.route_gathered ? static_cast<const __half*>(p.res_k.p)
                                                  : static_cast<const __half*>(p.k.p));
        da.v_cache     = host_stage && !kv.quantized()
                             ? static_cast<const __half*>(stage->v)
                             : (da.route_gathered ? static_cast<const __half*>(p.res_v.p)
                                                  : static_cast<const __half*>(p.v.p));
        da.k_plane     = host_stage && kv.quantized() ? stage->k_plane : p.k_plane;
        da.v_plane     = host_stage && kv.quantized() ? stage->v_plane : p.v_plane;
        if (da.route_gathered) {
            // The resident working set always holds decoded F16 rows, even when the Host plane is
            // quantized; select the F16 attention kernel explicitly.
            da.k_plane = KvPlaneView{};
            da.v_plane = KvPlaneView{};
        }
        da.seq_stride  = da.route_gathered ? gather_head_stride * kv_heads : p.seq_stride;
        da.head_stride = da.route_gathered ? gather_head_stride : p.head_stride;
        da.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
        da.positions   = static_cast<const std::int32_t*>(d_positions.p);
        da.batch       = b;
        da.query_heads = query_heads;
        da.kv_heads    = kv_heads;
        da.ring        = p.ring;
        da.window      = window;
        da.splits      = splits;
        da.paths       = tree ? static_cast<const std::int32_t*>(d_starts.p) : nullptr;
        da.pair_rows   = p.full && pair_rows;
        da.scale       = 1.0f / std::sqrt(float(head_dim));
        da.gate        = qkvg + (query_heads + 2 * kv_heads) * head_dim;
        da.gate_stride = qkvg_rows;
        da.partial     = static_cast<float*>(
            workspace
                ->alloc_bytes(kernels::decode_attention_workspace_floats(b, query_heads, splits) *
                              4)
                .data);
        da.out = out;
        kernels::decode_attention(da, stream);
    }

    // One token per row; tokens, positions and sequences already staged on the device. With
    // `keep` (a decode step) each row's drafter taps go into its sequence's lane; a verification
    // keeps them for commit(). With `one` the rows are one sequence's consecutive positions,
    // which a sealed block reads in one call over its pages.
    void decode_body(int b, bool keep, bool one = false, bool pair_rows = false, bool tree = false) {
        const bool gemv_order = !keep && options.draft_gemv_order;
        const bool use_host_staging = !host_kv_layers.empty() && !host_kv_stages.empty() &&
                                      !tree && !mean_kv;
        const int host_start_pos = options.sequences == 1 ? int(positions[0]) : 0;
        const std::uint32_t host_bucket =
            std::uint32_t(std::max(host_start_pos, 0)) / kHostDmaBucketTokens;
        const int host_prefix_count = int(host_bucket * kHostDmaBucketTokens);
        if (use_host_staging) {
            // Order the copy stream after this call's main-stream work (also safe inside graph
            // capture), then fill every staging slot with the leading Host layers' prefixes so
            // the copies overlap the leading VRAM layers and later MLP work.
            CUDA_CHECK(cudaEventRecord(host_fork_event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(host_copy_stream, host_fork_event, 0));
            const std::size_t lookahead =
                std::min<std::size_t>(std::size_t(host_stage_count), host_kv_layers.size());
            for (std::size_t h = 0; h < lookahead; ++h) {
                prefetch_host_layer(h, host_prefix_count);
            }
        }
        std::size_t host_ordinal = 0;
        workspace->reset();
        auto scope = workspace->scope();
        auto* h    = static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data);
        embed(b, h);
        auto* x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        auto* mlp_x = static_cast<__nv_bfloat16*>(
            workspace->alloc_bytes(std::size_t(b) * hidden * 2).data);
        float* final_f32 =
            spine && spine_final_tap >= 0
                ? static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * hidden * 4).data)
                : nullptr;
        kernels::rms_norm(h, layers.front().input_norm, hidden, b, eps, x, nullptr, stream);
        const int q_floats = query_heads * head_dim;
        const int* route =
            mean_kv ? kernels::mean_k_route(static_cast<int*>(mean_ids.p),
                                            static_cast<const int*>(d_positions.p),
                                            mean_pages * 64, generation_window, stream)
                    : nullptr;
        __half* route_mask = nullptr;
        if (mean_kv && !tree && decode_route_full) {
            route_mask = static_cast<__half*>(
                workspace->alloc_bytes(std::size_t(b) * std::size_t(route_decode_slots) *
                                       sizeof(__half))
                    .data);
            kernels::build_route_mask(route_mask, b, route_decode_slots, route, stream);
        }
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const LayerPlan& p = layers[li];
            auto layer_scope   = workspace->scope();
            bool host_layer_stage = false;
            std::size_t host_layer_index = 0;
            if (use_host_staging && p.host_kv) {
                host_layer_stage = true;
                host_layer_index = host_ordinal++;
            }
            if (kv_heads == 0) { // a rank past the KV heads: the block's rest
                block_rest(li, h, nullptr, b, x, mlp_x, final_f32);
                continue;
            }
            auto* qkvg =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * qkvg_rows * 4).data);
            const int* layer_route = mean_kv && p.full ? route : nullptr;
            project(x, p.qkvg, qkvg, b, gemv_order);
            auto* q =
                static_cast<float*>(workspace->alloc_bytes(std::size_t(b) * q_floats * 4).data);
            kernels::QkvArgs qa;
            qa.qkvg        = qkvg;
            qa.tokens      = b;
            qa.query_heads = query_heads;
            qa.kv_heads    = kv_heads;
            qa.eps         = eps;
            qa.q_scale     = q_scale;
            qa.positions   = static_cast<const std::int32_t*>(d_positions.p);
            qa.inv_freq    = p.full ? nullptr : static_cast<const float*>(inv_freq.p);
            qa.q_out       = q;
            qa.sequences   = static_cast<const std::int32_t*>(d_sequences.p);
            const bool quantized = p.full && kv.quantized() && !mean_kv;
            const bool seals     = p.full && kv.sealed();
            if (seals || quantized) {
                // Row r's K and V at a workspace staging: a sealed call's rows [r][KV heads][D],
                // a quantized block's [KV heads][r][D], then into the planes at its sequence and
                // position.
                auto* rows = static_cast<__half*>(
                    workspace
                        ->alloc_bytes(std::size_t(b) * 2 * kv_heads * head_dim * sizeof(__half))
                        .data);
                qa.k_cache     = rows;
                qa.v_cache     = rows + std::int64_t(b) * kv_heads * head_dim;
                qa.sequences   = nullptr;
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = seals ? head_dim : std::int64_t(b) * head_dim;
                qa.ring        = 0;
                qa.slots       = static_cast<const std::int32_t*>(seals ? d_row_slots.p
                                                                         : d_identity.p);
            } else if (mean_kv && p.full) {
                qa.k_cache     = static_cast<__half*>(p.res_k.p);
                qa.v_cache     = static_cast<__half*>(p.res_v.p);
                qa.sequences   = nullptr;
                qa.sequence    = 0;
                qa.seq_stride  = 0;
                qa.head_stride = gather_head_stride;
                qa.ring        = 0;
                qa.slots       = static_cast<const std::int32_t*>(d_compact_slot.p);
            } else {
                qa.k_cache     = static_cast<__half*>(p.k.p);
                qa.v_cache     = static_cast<__half*>(p.v.p);
                qa.seq_stride  = p.seq_stride;
                qa.head_stride = p.head_stride;
                qa.ring        = p.ring;
                qa.slots       = tree ? static_cast<const std::int32_t*>(d_slots.p) : nullptr;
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
            const HostKvStage* host_stage_ptr = nullptr;
            if (host_layer_stage) {
                HostKvStage& hs = *host_kv_stages[host_layer_index % std::size_t(host_stage_count)];
                kernels::stage_host_planes(host_plane_args(p, hs, true, b), stream);
                CUDA_CHECK(
                    cudaStreamWaitEvent(stream, host_layer_ready[host_layer_index], 0));
                host_stage_ptr = &hs;
            }
            if (mean_kv && p.full && kv.quantized() && p.k_plane.rotated) {
                // The resident cache holds decoded F16 rows of the rotated quantized key plane.
                kernels::rotate_k_rows(static_cast<__half*>(p.res_k.p),
                                       static_cast<const int*>(d_compact_slot.p), b, kv_heads,
                                       gather_head_stride, stream);
                ops::kv128::rotate_queries(q, std::int64_t(b) * query_heads, stream);
            }
            if (decode_refresh && p.full && !tree) {
                const std::size_t qf = std::size_t(q_floats);
                const std::size_t qlayer = li / 4;
                if (qlayer < 13) {
                    if (keep) {
                        kernels::capture_decode_q(
                            q,
                            static_cast<float*>(decode_q_ring.p) +
                                qlayer * std::size_t(decode_probe_rows) * qf,
                            static_cast<const int*>(d_positions.p), b, q_floats,
                            int(decode_probe_rows), stream);
                    } else if (b <= int(decode_probe_temp_rows)) {
                        kernels::capture_decode_q(
                            q,
                            static_cast<float*>(decode_q_temp.p) +
                                qlayer * std::size_t(decode_probe_temp_rows) * qf,
                            static_cast<const int*>(d_positions.p), b, q_floats, 0, stream);
                    }
                }
            }
            auto* gated = static_cast<__nv_bfloat16*>(
                workspace->alloc_bytes(std::size_t(b) * q_floats * 2).data);
            if (seals) {
                auto call      = sealed_call(q, qa.k_cache, qa.v_cache, one ? b : 1, one ? 1 : b);
                call.positions = static_cast<const std::int32_t*>(d_positions.p);
                call.sequences = static_cast<const std::int32_t*>(d_sequences.p);
                call.out       = gated;
                sealed.attend(sealed_layer(p), call, *workspace, stream);
                kernels::GateArgs g;
                g.attn_bf16   = gated;
                g.qkvg        = qkvg;
                g.qkvg_stride = qkvg_rows;
                g.gate        = (query_heads + 2 * kv_heads) * head_dim;
                g.width       = q_floats;
                g.tokens      = b;
                g.out         = gated;
                kernels::gate(g, stream);
            } else {
                decode_planes(p, q, qkvg, b, gated, pair_rows, tree, layer_route, route_mask,
                              route_decode_slots, host_stage_ptr);
            }
            if (host_layer_stage) {
                CUDA_CHECK(cudaEventRecord(host_layer_done[host_layer_index], stream));
                const std::size_t next_host =
                    host_layer_index + std::size_t(host_stage_count);
                if (next_host < host_kv_layers.size()) {
                    prefetch_host_layer(next_host, host_prefix_count);
                }
            }
            block_rest(li, h, gated, b, x, mlp_x, final_f32, gemv_order);
            store_tap(spine ? spine_tap_after[li] : -1, h, 0, b);
        }
        if (final_f32 != nullptr) { store_tap(spine_final_tap, final_f32, 0, b); }
        head_logits(x, b, 0, gemv_order);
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
        if (!host_kv_layers.empty()) {
            const std::uint32_t bucket = key >> 16;
            if (graph_host_bucket_valid && bucket != graph_host_bucket) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                graphs.clear();
            }
            graph_host_bucket       = bucket;
            graph_host_bucket_valid = true;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
            body();
            entry.warmed = true;
            return;
        }
        if (team != nullptr) {
            run_team_graph(entry, body);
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

    // A team's graph: one over every rank's stream, which rank 0 captures, instantiates and
    // launches. Each rank's work joins rank 0's capture through an event (fork) and leaves it
    // through another (join). A launch follows every rank's earlier work, and each rank's later
    // work follows the launch.
    template <typename Body>
    void run_team_graph(GraphEntry& entry, Body&& body) {
        if (!entry.captured) {
            const auto ranked = [&] {
                // Its kernels release their dependents early (pdl::arch_enter_glue), so the
                // captured launches become programmatic dependents on an sm_90+ device.
                const pdl::ArchScope dependents;
                team->fork(rank);
                body();
                team->join(rank);
            };
            if (root()) {
                entry.definition.capture(stream, ranked);
                entry.executable.instantiate(entry.definition);
            } else {
                ranked();
            }
            // Other streams remain in capture until rank 0 ends it. Keep the replay's
            // join events outside the graph.
            team->meet(rank);
            entry.captured = true;
        }
        team->join(rank);
        if (root()) { entry.executable.launch(stream); }
        team->fork(rank);
    }

    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens) {
        const int b = int(sequences.size());
        if (b <= 0 || std::uint32_t(b) > options.sequences || tokens.size() != sequences.size() ||
            b > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("muse_glimmer decode: invalid batch");
        }
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences) {
                throw std::invalid_argument("muse_glimmer decode: invalid sequence");
            }
            if (positions[sequences[i]] + 1 > options.max_context) {
                throw std::invalid_argument("muse_glimmer decode: context capacity exceeded");
            }
            pos[i] = std::int32_t(positions[sequences[i]]);
            seq[i] = std::int32_t(sequences[i]);
        }
        release_prefill_stage();
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1); }
        stage(tokens, pos, seq);
        if (mean_kv) {
            if (b != 1) {
                throw std::logic_error("Glimmer decode without a committed prompt");
            }
            ensure_decode_room(std::uint32_t(pos[0]));
            if (resident_dirty) { materialize_resident(std::uint32_t(pos[0])); }
            const int base = int(tail_page) * 64;
            const int keep = std::min(base, mean_pages * 64);
            const int compact_slot = keep + pos[0] - base;
            CUDA_CHECK(cudaMemcpyAsync(d_compact_slot.p, &compact_slot, sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
        run_graph(host_graph_key(
                      (mean_kv && decode_route_full ? kFlashDecodeKey : 0U) + std::uint32_t(b),
                      pos[0]),
                  [&] { decode_body(b, true); });
        for (int i = 0; i < b; ++i) {
            const std::uint32_t at = positions[sequences[i]]++;
            seal_rows(sequences[i], at, at + 1);
        }
    }

    // ---- Speculative rounds -----------------------------------------------------------------------

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths = {}, const dspine::ProposalTree* tree = nullptr) {
        const int n = int(sequences.size());
        if (tree && (!options.draft_tree || n != 1 || sequences.front() != 0 ||
                     options.sequences != 1 || tokens.size() > 32 || kv.quantized() ||
                     kv.sealed() || model.ranks() != 1)) {
            throw std::invalid_argument("invalid Muse tree verification");
        }
        if (verify_drafts == 0 || n <= 0 ||
            (widths.empty() && tokens.size() % sequences.size() != 0) ||
            (!widths.empty() && widths.size() != sequences.size())) {
            throw std::invalid_argument("muse_glimmer verify: invalid call");
        }
        std::vector<std::uint32_t> row_widths(widths.begin(), widths.end());
        if (row_widths.empty()) { row_widths.assign(n, std::uint32_t(tokens.size()) / n); }
        int rows = 0;
        for (const std::uint32_t w : row_widths) {
            if (w < 1 || w > verify_drafts + 1) {
                throw std::invalid_argument("muse_glimmer verify: invalid width");
            }
            rows += int(w);
        }
        if (std::size_t(rows) != tokens.size() || rows > decode_rows()) {
            throw std::invalid_argument("muse_glimmer verify: invalid width");
        }
        std::vector<std::int32_t> pos(rows), seq(rows);
        for (int j = 0, at = 0; j < n; ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + j, s) != 0) {
                throw std::invalid_argument("muse_glimmer verify: invalid sequence");
            }
            if (positions[s] + row_widths[j] > options.max_context) {
                throw std::invalid_argument("muse_glimmer verify: context capacity exceeded");
            }
            for (std::uint32_t i = 0; i < row_widths[j]; ++i, ++at) {
                pos[at] = std::int32_t(positions[s] + i);
                seq[at] = std::int32_t(s);
            }
        }
        release_prefill_stage();
        for (int j = 0; j < n; ++j) { back(sequences[j], positions[sequences[j]] + row_widths[j]); }
        if (tree) {
            std::array<std::int32_t, 32> logical{};
            for (int i = 0; i < rows; ++i) { logical[i] = pos.front() + tree->depth[i]; }
            stage(tokens, {logical.data(), tokens.size()}, seq, pos, {tree->mask.data(), tokens.size()});
            run_graph(host_graph_key(kTreeVerifyKey + std::uint32_t(rows), pos.front()),
                      [&] { decode_body(rows, false, true, false, true); });
            verify_widths = std::move(row_widths);
            return;
        }
        stage(tokens, pos, seq);
        const bool one = n == 1;
        if (mean_kv) {
            if (!one) {
                throw std::logic_error("Glimmer Mean-K verify needs one sequence");
            }
            ensure_decode_room(std::uint32_t(pos[0]));
            if (resident_dirty) { materialize_resident(std::uint32_t(pos[0])); }
            const int base = int(tail_page) * 64;
            const int keep = std::min(base, mean_pages * 64);
            std::vector<int> compact_slots(static_cast<std::size_t>(rows));
            for (int i = 0; i < rows; ++i) {
                compact_slots[std::size_t(i)] = keep + (pos[i] - base);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_compact_slot.p, compact_slots.data(),
                                       compact_slots.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
        }
        // KVMem's verify reads gathered F16 rows through the route; the paired kernel handles
        // any two adjacent verification rows there, not only the 8- and 16-row widths.
        const bool pair =
            one && rows >= 2 &&
            (mean_kv || ((rows == 8 || rows == 16) && paired_rows[rows / 16] && pos[0] >= 16384));
        const bool flash_route = mean_kv && decode_route_full;
        const auto key =
            flash_route ? (pair ? kFlashPairVerifyKey : kFlashVerifyKey)
                        : (pair ? kPairVerifyKey : (!one && kv.sealed() ? kSealedVerifyKey : kVerifyKey));
        run_graph(host_graph_key(key + std::uint32_t(rows), pos.front()),
                  [&] { decode_body(rows, false, one, pair); });
        verify_widths = std::move(row_widths);
    }

    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept) {
        if (kept.size() != sequences.size() || verify_widths.size() != sequences.size()) {
            throw std::invalid_argument("muse_glimmer commit: invalid call");
        }
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences || kept[j] < 1 || kept[j] > verify_widths[j]) {
                throw std::invalid_argument("muse_glimmer commit: invalid row");
            }
        }
        // The verification left each sequence's taps at its rows' columns, in call order.
        for (std::size_t j = 0, column = 0; j < sequences.size(); column += verify_widths[j++]) {
            const std::uint32_t s = sequences[j];
            if (spine) {
                spine->commit(spine->lane(s), positions[s], std::uint32_t(column), kept[j],
                              stream);
            }
            if (decode_refresh && sequences.size() == 1 && decode_q_temp.p != nullptr &&
                decode_q_ring.p != nullptr) {
                kernels::commit_decode_q(
                    static_cast<const float*>(decode_q_temp.p),
                    static_cast<float*>(decode_q_ring.p), 13, int(kept[j]), int(positions[s]),
                    int(decode_probe_rows), int(decode_probe_temp_rows),
                    query_heads * head_dim, stream);
            }
            seal_rows(s, positions[s], positions[s] + kept[j]);
            positions[s] += kept[j];
        }
        verify_widths.clear();
    }

    void draft(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> anchors,
               std::uint32_t k, std::span<std::int32_t> drafts, std::span<float> confidence,
               std::span<const ops::SamplingConfig> samplers = {}, dspine::ProposalTree* tree = nullptr) {
        if (!spine) { throw std::logic_error("muse_glimmer: an executor without a drafter"); }
        std::vector<std::uint32_t> lanes, at;
        for (std::size_t j = 0; j < sequences.size(); ++j) {
            const std::uint32_t s = sequences[j];
            if (s >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + std::ptrdiff_t(j), s) != 0) {
                throw std::invalid_argument("muse_glimmer draft: invalid sequence");
            }
            lanes.push_back(spine->lane(s));
            at.push_back(positions[s]);
        }
        if (dflash_shortlist) {
            for (const std::int32_t anchor : anchors) { note_dflash_token(anchor); }
            upload_dflash_head_map();
        }
        spine->draft(lanes, anchors, at, k, drafts, confidence, stream, samplers, tree);
    }

    // ---- The shared KV page pool -----------------------------------------------------------------

    // Before a call that writes or reads `sequence`'s positions below `end`, outside capture: its
    // full blocks' rows are mapped through the 256-slot tile that holds `end`. Admission granted a
    // request's positions already; a call past them takes pages the pool has left.
    // Reserves `sequence`'s rows through `tokens`; a grant that grew publishes the view.
    bool reserve(std::uint32_t sequence, std::uint32_t tokens) {
        return pages->reserve(sequence, tokens, stream);
    }

    void back(std::uint32_t sequence, std::uint32_t end) {
        if (pages && !reserve(sequence, end)) {
            throw InsufficientMemory("Muse Glimmer: the KV page pool has no pages left for " +
                                     std::to_string(end) + " positions of sequence " +
                                     std::to_string(sequence) + "; raise --kv-page-budget");
        }
    }

    // The pages of `sequence` past `positions` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
    }

    void warm_up() {
        // The prompt route once (kernels load at first launch), under fast_prefill also a pass wide
        // enough for its int8 route, then each decode batch's graph and each verification width's.
        // The drafter drafts at every width once. With the KV page pool only the batches whose
        // sequences it holds at once; the others capture while serving.
        if (spine) { spine->prepare(stream); }
        const std::vector<std::int32_t> prompt(std::min<std::uint32_t>(options.prefill_chunk, 16),
                                               2);
        forward(0, prompt, 1);
        if (options.fast_prefill) {
            positions[0] = 0;
            const std::vector<std::int32_t> wide(
                std::min<std::uint32_t>(options.prefill_chunk, kNarrowPassRows + 1), 2);
            forward(0, wide, 1);
        }
        if (spine) {
            const std::uint32_t s      = 0;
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
            const bool held = pages == nullptr || reserve(b - 1, 1);
            if (!(team != nullptr ? team->all(rank, held) : held)) { break; }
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
        reset_mean_state();
    }

    // ---- Checkpoints, images and rewinds ----------------------------------------------------------

    // What a block holds of one sequence beside rows by position, (start, bytes) of K and V: a
    // sliding block's rings or a sealed full block's edge store; nothing for another full block.
    std::vector<std::pair<std::uint8_t*, std::size_t>> ring_buffers(const LayerPlan& p,
                                                                    std::uint32_t sequence) const {
        if (kv_heads == 0 || (p.full && !kv.sealed())) { return {}; }
        if (p.full) {
            const std::size_t bytes = sealed.edge_bytes() / 2;
            auto* edges = static_cast<std::uint8_t*>(p.edges.p) + 2 * bytes * sequence;
            return {{edges, bytes}, {edges + bytes, bytes}};
        }
        const std::size_t bytes = std::size_t(p.seq_stride) * sizeof(__half);
        return {{static_cast<std::uint8_t*>(p.k.p) + sequence * bytes, bytes},
                {static_cast<std::uint8_t*>(p.v.p) + sequence * bytes, bytes}};
    }

    void copy_rings(std::uint32_t sequence, bool save) {
        if (!options.checkpoints) {
            throw std::logic_error("muse_glimmer: an executor without checkpoints");
        }
        if (spine) {
            const std::uint32_t live = spine->lane(sequence), kept = spine->lane(sequence, 1);
            spine->copy_lane(save ? live : kept, save ? kept : live, stream);
        }
        for (const LayerPlan& p : layers) {
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                auto* kept =
                    static_cast<std::uint8_t*>(p.checkpoint[i].p) + sequence * rings[i].second;
                CUDA_CHECK(cudaMemcpyAsync(save ? kept : rings[i].first,
                                           save ? rings[i].first : kept, rings[i].second,
                                           cudaMemcpyDeviceToDevice, stream));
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
            for (const auto& rings : ring_buffers(p, 0)) { bytes += rings.second; }
        }
        return bytes + (spine ? spine->image_bytes(position) : 0);
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, then the rings (from or to its checkpoint with `checkpoint`) and the
    // full-attention rows past them below `position`.
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        if (page_bytes == 0 ||
            pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
            throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
        }
        std::size_t at = 0;
        for (std::uint32_t block = 0; block < image_blocks(position); ++block) {
            at = copy_image_part(sequence, position, block, pages, page_bytes, save, checkpoint,
                                 first_page, at);
        }
        (void)copy_image_part(sequence, position, std::nullopt, pages, page_bytes, save,
                              checkpoint, first_page, at);
    }

    // One part of copy_image() from byte `at` of the image on, returning the byte after it: whole
    // image block `block`'s positions of every full block, or (none) the rest. A team's image lays
    // each whole block out rank by rank, then each rank's rest (Executor::save_image).
    std::size_t copy_image_part(std::uint32_t sequence, std::uint32_t position,
                                std::optional<std::uint32_t> block,
                                std::span<std::byte* const> pages, std::size_t page_bytes,
                                bool save, bool checkpoint, std::size_t first_page,
                                std::size_t at) {
        const auto copy = [&](std::uint8_t* device_bytes, std::size_t bytes) {
            while (bytes > 0) {
                const std::size_t in_page = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host           = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else if (save) {
                    CUDA_CHECK(cudaMemcpyAsync(host, device_bytes, in_page,
                                               cudaMemcpyDeviceToHost, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(device_bytes, host, in_page,
                                               cudaMemcpyHostToDevice, stream));
                }
                device_bytes += in_page;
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
        if (block) {
            const std::size_t begin = std::size_t(*block) * kImageBlockTokens;
            for (const LayerPlan& p : layers) {
                if (p.full) { full(p, begin, begin + kImageBlockTokens); }
            }
            return at;
        }
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (const LayerPlan& p : layers) {
            if (p.full) { full(p, whole, position); }
            const auto rings = ring_buffers(p, sequence);
            for (std::size_t i = 0; i < rings.size(); ++i) {
                std::uint8_t* device_bytes =
                    checkpoint ? static_cast<std::uint8_t*>(p.checkpoint[i].p) +
                                     sequence * rings[i].second
                               : rings[i].first;
                copy(device_bytes, rings[i].second);
            }
        }
        if (spine) {
            spine->copy_image(spine->lane(sequence, checkpoint ? 1 : 0), position, copy);
        }
        return at;
    }

    SequenceImage save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                             std::span<std::byte* const> pages, std::size_t page_bytes,
                             std::size_t first_page) {
        const std::uint32_t position = at != nullptr ? at->position : positions.at(sequence);
        copy_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
        return {position, at ? at->lora : lora_keys.at(sequence)};
    }

    void load_image(std::uint32_t sequence, const SequenceImage& image,
                    std::span<std::byte* const> pages, std::size_t page_bytes) {
        if (image.position > options.max_context) {
            throw std::invalid_argument("muse_glimmer load_image: invalid image");
        }
        back(sequence, image.position);
        copy_image(sequence, image.position, pages, page_bytes, false, false);
        positions.at(sequence) = image.position;
        lora_keys.at(sequence) = image.lora;
        image_floors.loaded(sequence);
        ring_floor.at(sequence) = image.position;
        decode_q_origin         = image.position;
        decode_q_origin_valid   = true;
    }

    void snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
        copy_rings(sequence, true);
        out.position = positions[sequence];
        out.lora     = lora_keys[sequence];
    }

    void restore(std::uint32_t sequence, const SequenceSnapshot& from) {
        copy_rings(sequence, false);
        positions[sequence] = from.position;
        lora_keys[sequence] = from.lora;
        image_floors.lower(sequence, from.position);
        ring_floor[sequence] = from.position;
        decode_q_origin      = from.position;
        decode_q_origin_valid = true;
    }

    // A position's window lies in the rings while the sequence has written fewer positions past
    // it than the rings hold beyond the window and a round's drafts, and the rings held the window
    // before it when they last came whole. The full-attention rows are kept by position; a sealed
    // cache's edge store holds fewer than the rings.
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
        decode_q_origin        = at - tokens;
        decode_q_origin_valid  = true;
        return true;
    }
};

namespace {

// A team's exchange: a slot holds the widest call's FP32 partial of the hidden rows.
TensorParallelExchangeOptions team_exchange(const Model& model, const ExecutorOptions& options) {
    TensorParallelExchangeOptions exchange;
    const std::size_t rows =
        std::max<std::size_t>(std::min<std::uint32_t>(options.prefill_chunk, 4096),
                              std::max<std::size_t>(ops::kMaximumDecodeRows, options.lookup_tokens + 1));
    exchange.slot_bytes = rows * model.config().hidden_size * sizeof(float);
    exchange.transport  = options.tensor_transport;
    return exchange;
}

} // namespace

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options) {
    if (model.ranks() <= 1) {
        impl_ = std::make_unique<Impl>(model, device, options);
        return;
    }
    if (model.ranks() != device.size()) {
        throw std::invalid_argument("muse_glimmer executor: the model was loaded over " +
                                    std::to_string(model.ranks()) + " devices, the context has " +
                                    std::to_string(device.size()));
    }
    team_ = std::make_unique<RankTeam>(device, team_exchange(model, options));
    for (std::size_t r = 0; r < device.size(); ++r) {
        const RankBinding bind(device, r);
        auto impl = std::make_unique<Impl>(model, device, options, r, team_.get());
        if (r == 0) {
            impl_ = std::move(impl);
        } else {
            impl->tap_window = impl_->tap_window;
            impl->final_tap  = impl_->final_tap;
            peers_.push_back(std::move(impl));
        }
    }
}

Executor::~Executor() {
    // Each rank's buffers go with its device current, after its stream's work.
    for (std::size_t r = peers_.size(); r > 0; --r) {
        const RankBinding bind(peers_[r - 1]->device, r);
        peers_[r - 1].reset();
    }
    if (team_ && impl_) {
        const RankBinding bind(impl_->device, 0);
        impl_.reset();
    }
}

template <typename Work>
void Executor::each_rank(Work&& work, bool parallel) {
    if (!team_) {
        work(*impl_);
        return;
    }
    if (parallel) {
        team_->run([&](std::size_t r) {
            work(r == 0 ? *impl_ : *peers_[r - 1]);
            team_->join(r);
        });
        return;
    }
    for (std::size_t r = 0; r <= peers_.size(); ++r) {
        const RankBinding bind(impl_->device, r);
        work(r == 0 ? *impl_ : *peers_[r - 1]);
    }
    team_->serial_join();
}

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::rank_memory(std::size_t rank) const {
    const Impl& impl = rank == 0 ? *impl_ : *peers_.at(rank - 1);
    const KvPagePool* pages = impl.pages.get();
    ExecutorMemory memory{.kv_bytes            = impl.kv_bytes,
                          .kv_backed_bytes     = impl.kv_bytes,
                          .kv_grows            = false,
                          .kv_pages            = pages ? pages->pages() : 0,
                           // Report the configured Host tier capacity, not its current usage. The
                           // Engine uses this field to distinguish a device-only page pool from
                           // KVMem's logical device+Host context when publishing max capacity.
                           .kv_page_bytes       = pages ? pages->page_bytes() : 0,
                          .kv_page_positions   = pages ? pages->positions(0) : 0,
                          .workspace_bytes     = 0,
                          .drafter_bytes       = (impl.spine ? impl.spine->device_bytes() : 0) +
                                                 impl.dflash_shortlist_bytes,
                          .vision_encode_bytes = impl.vision_workspace_bytes + impl.media_io_bytes,
                          .vision_window_bytes = impl.tower ? impl.tower->window_bytes() : 0,
                          .vision_pinned_bytes = impl.tower ? impl.tower->pinned_bytes() : 0};
    memory.workspace_bytes = impl.workspace_bytes + impl.media_io_bytes + impl.mask_full.bytes +
                             impl.lora_vectors.bytes + impl.lora_owners.bytes +
                             impl.lora_scales.bytes + impl.full_stage_k.bytes +
                             impl.full_stage_v.bytes +
                             (team_ ? team_->exchange().device_bytes() : 0);
    return memory;
}

ExecutorMemory Executor::memory() const noexcept {
    auto memory = rank_memory(0);
    for (std::size_t rank = 1; rank <= peers_.size(); ++rank) {
        const auto peer = rank_memory(rank);
        memory.kv_bytes += peer.kv_bytes;
        memory.kv_backed_bytes += peer.kv_backed_bytes;
        memory.workspace_bytes += peer.workspace_bytes;
        memory.vision_encode_bytes += peer.vision_encode_bytes;
    }
    return memory;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    std::uint64_t bytes = impl_->image_bytes(position);
    for (const auto& peer : peers_) { bytes += peer->image_bytes(position); }
    return bytes;
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    if (!team_) { return impl_->save_image(sequence, at, pages, page_bytes, first_page); }
    const std::uint32_t position = at != nullptr ? at->position : impl_->positions.at(sequence);
    copy_team_image(sequence, position, pages, page_bytes, true, at != nullptr, first_page);
    return {position, at ? at->lora : impl_->lora_keys.at(sequence)};
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    const std::uint32_t tokens = impl_->image_blocks(position) * kImageBlockTokens;
    std::uint64_t bytes        = impl_->full_bytes(tokens);
    for (const auto& peer : peers_) { bytes += peer->full_bytes(tokens); }
    return bytes;
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    for (const auto& peer : peers_) { (void)peer->image_floors.take(sequence); }
    return impl_->image_floors.take(sequence);
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    if (!team_) {
        impl_->load_image(sequence, image, pages, page_bytes);
        return;
    }
    if (image.position > impl_->options.max_context) {
        throw std::invalid_argument("muse_glimmer load_image: invalid image");
    }
    each_rank([&](Impl& impl) { impl.back(sequence, image.position); }, false);
    copy_team_image(sequence, image.position, pages, page_bytes, false, false, 0);
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = image.position;
            impl.lora_keys.at(sequence) = image.lora;
            impl.image_floors.loaded(sequence);
            impl.ring_floor.at(sequence) = image.position;
        },
        false);
}

// A team's image: each whole block rank by rank, then each rank's rest, so that the blocks stay
// the image's first bytes (image_stable_bytes()).
void Executor::copy_team_image(std::uint32_t sequence, std::uint32_t position,
                               std::span<std::byte* const> pages, std::size_t page_bytes,
                               bool save, bool checkpoint, std::size_t first_page) {
    if (page_bytes == 0 ||
        pages.size() < (image_bytes(position) + page_bytes - 1) / page_bytes) {
        throw std::invalid_argument("muse_glimmer image: pages do not hold the image");
    }
    std::size_t at  = 0;
    const auto part = [&](std::optional<std::uint32_t> block) {
        for (std::size_t r = 0; r <= peers_.size(); ++r) {
            const RankBinding bind(impl_->device, r);
            Impl& impl = r == 0 ? *impl_ : *peers_[r - 1];
            at = impl.copy_image_part(sequence, position, block, pages, page_bytes, save,
                                      checkpoint, first_page, at);
        }
    };
    for (std::uint32_t block = 0; block < impl_->image_blocks(position); ++block) { part(block); }
    part(std::nullopt);
    team_->serial_join();
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    each_rank(
        [&](Impl& impl) {
            impl.positions.at(sequence) = 0;
            impl.image_floors.lower(sequence, 0);
            impl.ring_floor.at(sequence) = 0;
            impl.clear_media(sequence);
            impl.reset_mean_state();
            if (!keep_pages) { impl.trim_pages(sequence, 0); }
        },
        false);
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    // Admission sees the logical capacity: the device granules plus the Host tier's.
    return impl_->pages ? impl_->pages->capacity() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

// The attending ranks' pools hold the same pages (as many KV heads each, one budget), so they
// grant a reservation together.
bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    bool held = true;
    each_rank(
        [&](Impl& impl) {
            if (impl.pages) { held = impl.reserve(sequence, tokens) && held; }
        },
        false);
    return held;
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    each_rank([&](Impl& impl) { impl.trim_pages(sequence, tokens); }, false);
}

void Executor::set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt) {
    each_rank([&](Impl& impl) { impl.set_media(sequence, prompt); }, false);
}

bool Executor::kvmem_prefix_reuse_safe() const noexcept {
    // Prefix reuse is supported: the KV image carries the Host planes and sliding rings, and
    // set_media() rebuilds the Mean-K index for the reused prefix before the suffix is prefilled.
    return true;
}

double Executor::vision_seconds(std::uint32_t sequence) const {
    return impl_->vision_seconds(sequence);
}

std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::set_lora(std::uint32_t slot, std::span<const float> scales,
                        std::array<std::uint64_t, 2> key) {
    if (!impl_->options.lora) { return; }
    const auto& factors = impl_->options.lora->factors;
    std::array<float, kMaximumLoraAdapters> row{};
    if (scales.size() < factors.size()) {
        throw std::invalid_argument("Muse Glimmer: missing LoRA scales");
    }
    for (std::size_t i = 0; i < factors.size(); ++i) { row[i] = scales[i] * factors[i]; }
    each_rank(
        [&](Impl& impl) {
            impl.lora_keys.at(slot) = key;
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(impl.lora_scales.p) + slot * factors.size(), row.data(),
                factors.size() * sizeof(float), cudaMemcpyHostToDevice, impl.stream));
        },
        false);
}

std::array<std::uint64_t, 2> Executor::lora_key(std::uint32_t slot) const {
    return impl_->lora_keys.at(slot);
}

void Executor::warm_up() {
    each_rank([](Impl& impl) { impl.warm_up(); }, true);
}

std::uint32_t Executor::prompt_step() const noexcept { return impl_->options.prefill_chunk; }

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows, std::uint32_t state_at) {
    each_rank([&](Impl& impl) { impl.forward(sequence, tokens, logit_rows, {}, 0, state_at); },
              true);
}

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    each_rank([&](Impl& impl) { impl.score(sequence, tokens, first_row, take); }, true);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, tokens, static_cast<std::uint32_t>(lengths.size()), lengths);
        },
        true);
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    std::vector<std::int32_t> chunk(prompt.begin(), prompt.end());
    chunk.insert(chunk.end(), tokens.begin(), tokens.end());
    each_rank(
        [&](Impl& impl) {
            impl.forward(sequence, chunk, static_cast<std::uint32_t>(lengths.size()), lengths,
                         static_cast<std::uint32_t>(prompt.size()));
        },
        true);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    each_rank([&](Impl& impl) { impl.forward_pieces(pieces); }, true);
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    each_rank([&](Impl& impl) { impl.decode(sequences, tokens); }, true);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (rows == 0 || rows > kMaxLogitRows) {
        throw std::invalid_argument("muse_glimmer logits: invalid row count");
    }
    return Tensor(impl_->logits_bf16.p, DType::BF16,
                  {impl_->vocab, static_cast<std::int32_t>(rows)});
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

std::uint32_t Executor::verify_tokens() const noexcept { return impl_->verify_drafts; }

void Executor::draft_tree(std::int32_t anchor, std::uint32_t depth, dspine::ProposalTree& tree,
                          std::span<std::int32_t> greedy) {
    const std::uint32_t slot = 0;
    impl_->draft({&slot, 1}, {&anchor, 1}, depth, greedy, {}, {}, &tree);
}

void Executor::verify_tree(std::span<const std::int32_t> tokens, const dspine::ProposalTree& tree) {
    const std::uint32_t slot = 0;
    impl_->verify({&slot, 1}, tokens, {}, &tree);
}

void Executor::compact_tree(std::span<const std::int32_t> path) {
    kernels::TreeCommit a{};
    if (!impl_->options.draft_tree || impl_->verify_widths.size() != 1 || path.empty() ||
        path.front() != 0 || path.size() > std::size(a.path) ||
        path.back() >= int(impl_->verify_widths.front()) || impl_->layers.size() > std::size(a.layers)) {
        throw std::invalid_argument("invalid tree path");
    }
    impl_->spine->compact_features(path, impl_->stream);
    if (path.back() + 1 == int(path.size())) { return; }
    a.base = int(impl_->positions[0]);
    a.count = int(path.size());
    a.heads = impl_->kv_heads;
    std::copy(path.begin(), path.end(), a.path);
    for (const auto& layer : impl_->layers) {
        a.layers[a.blocks++] = {static_cast<__half*>(layer.k.p), static_cast<__half*>(layer.v.p),
                                layer.head_stride, layer.ring};
    }
    kernels::compact_tree(a, impl_->stream);
}

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens, std::span<const std::uint32_t> widths) {
    each_rank([&](Impl& impl) { impl.verify(sequences, tokens, widths); }, true);
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> kept) {
    each_rank([&](Impl& impl) { impl.commit(sequences, kept); }, false);
}

void Executor::draft(std::span<const std::uint32_t> sequences,
                     std::span<const std::int32_t> anchors, std::uint32_t k,
                     std::span<std::int32_t> drafts, std::span<float> confidence,
                     std::span<const ops::SamplingConfig> samplers) {
    if (team_) {
        const RankBinding bind(impl_->device, 0);
        impl_->draft(sequences, anchors, k, drafts, confidence, samplers);
        return;
    }
    impl_->draft(sequences, anchors, k, drafts, confidence, samplers);
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    each_rank([&](Impl& impl) { impl.snapshot(sequence, out); }, false);
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& from) {
    each_rank([&](Impl& impl) { impl.restore(sequence, from); }, false);
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    return impl_->rewind_reach(sequence, position);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    bool rewound = true;
    each_rank([&](Impl& impl) { rewound = impl.rewind(sequence, tokens) && rewound; }, false);
    return rewound;
}

} // namespace ninfer::models::muse_glimmer
