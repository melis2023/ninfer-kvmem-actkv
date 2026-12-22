#include "proposal_tree.h"
#include "models/dspine/runtime.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/layout.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::dspine {
namespace {

constexpr std::size_t kAlign            = 256;
constexpr std::size_t kMaxRows          = 8;
constexpr std::uint32_t kCommitGraphMax = 16;

std::size_t aligned(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("DSpine runtime: " + message); }
}

template <class Slot, class Body>
void replay_graph(Slot& slot, bool enabled, cudaStream_t stream, const Body& body) {
    if (!enabled) {
        body();
        return;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        body();
        return;
    }
    if (!slot.exec.ready() && !slot.warmed) {
        slot.warmed = true;
        body();
        return;
    }
    if (!slot.exec.ready()) {
        DecodeGraphDefinition definition;
        definition.capture(stream, body);
        slot.exec.instantiate(definition);
    }
    slot.exec.launch(stream);
}

// Operand regions, each 256-aligned: a proposal's inputs (anchors, frontiers, live columns,
// lanes; kMaxRows each), a commit's count, lane and small-commit positions (up to
// kCommitGraphMax), kMaxRows ones (commit_rows' counts); drafts [K, B], candidates and their
// probabilities [16, K, B], confidences [K, B]; B greedy sampling configs.
struct OperandLayout {
    std::size_t inputs = 0, count = 0, lane = 0, ones = 0, commit_positions = 0, drafts = 0,
                candidates = 0, q = 0, confidence = 0, configs = 0, bytes = 0;
};

OperandLayout operand_layout(std::uint32_t k, std::uint32_t rows) {
    const std::size_t cells = std::size_t(k) * rows;
    OperandLayout o;
    o.inputs           = 0;
    o.count            = kAlign;
    o.lane             = 2 * kAlign;
    o.ones             = 3 * kAlign;
    o.commit_positions = 4 * kAlign;
    o.drafts           = 5 * kAlign;
    o.candidates       = o.drafts + aligned(cells * 4);
    o.q                = o.candidates + aligned(16 * cells * 4);
    o.confidence       = o.q + aligned(16 * cells * 4);
    o.configs          = o.confidence + aligned(cells * 4);
    o.bytes            = o.configs + aligned(rows * sizeof(ops::SamplingConfig));
    return o;
}

// Pinned staging: a proposal's inputs (4 x kMaxRows I32), its drafts and confidences back, then
// its rows' sampling configs (256 aligned).
std::size_t staging_bytes(std::uint32_t k, std::uint32_t rows) {
    return aligned(4 * kMaxRows * 4 + 2 * std::size_t(k) * rows * 4) +
           std::size_t(rows) * sizeof(ops::SamplingConfig);
}

// The commit widths and proposal shape these options reach.
struct Shapes {
    std::uint32_t piece = 0;
    std::int32_t width = 0, rows = 0;
};

void require_options(const RuntimeOptions& o, std::uint32_t block_size) {
    require(o.sequences >= 1 && o.draft_tokens >= 1 && o.draft_tokens + 1 <= block_size &&
                o.max_context >= 1 && o.feature_columns >= 1 && o.draft_rows >= 1 &&
                o.draft_rows <= kMaxRows && o.commit_rows >= 1 && o.commit_rows <= kMaxRows &&
                o.commit_rows <= o.feature_columns && o.piece_columns >= 1,
            "one sequence, 1..block_size - 1 drafts, a context, 1..8 rows a proposal and a "
            "commit, and a feature column a committed row and a column a piece at least");
}

// A store or a commit goes in pieces of at most piece_columns columns, a commit within the window.
Shapes shapes(const RuntimeOptions& o, std::uint32_t window) {
    return {std::min({o.piece_columns, o.feature_columns, window}),
            static_cast<std::int32_t>(o.draft_tokens + 1),
            static_cast<std::int32_t>(o.draft_rows)};
}

Runtime::Plan dspine_plan(const Model& model, DType logits, const RuntimeOptions& o) {
    const Config& c = model.config();
    require_options(o, c.block_size);
    Runtime::Plan plan;
    plan.geometry = {.hidden            = c.hidden_size,
                     .vocab             = c.vocab_size,
                     .layers            = c.num_hidden_layers,
                     .block_size        = c.block_size,
                     .num_target_layers = c.num_target_layers,
                     .kv_heads          = static_cast<std::int32_t>(c.num_key_value_heads),
                     .head_dim          = static_cast<std::int32_t>(c.head_dim),
                     .target_layer_ids  = c.target_layer_ids};
    plan.window         = ring_capacity(c, o.max_context);
    const Shapes shape  = shapes(o, plan.window);
    plan.table          = aligned(head_write_bytes(c));
    plan.context_piece  = Drafter::context_workspace_bytes(model, plan.window,
                                                          static_cast<std::int32_t>(shape.piece), 1);
    plan.context_rows   = Drafter::context_workspace_bytes(
        model, plan.window, 1, static_cast<std::int32_t>(o.commit_rows));
    plan.proposal = Drafter::proposal_workspace_bytes(model, logits, plan.window, o.max_context,
                                                      shape.width, shape.rows, o.head_bytes);
    plan.prepare =
        Drafter::prepare_workspace_bytes(model, logits, shape.rows, shape.width, o.head_bytes);
    return plan;
}

Runtime::Plan dflash2_plan(const dflash2::Config& c, const dflash2::Operands& p, DType logits,
                           const RuntimeOptions& o) {
    require_options(o, c.block_size);
    Runtime::Plan plan;
    plan.geometry = {.hidden            = c.hidden_size,
                     .vocab             = c.vocab_size,
                     .layers            = c.num_hidden_layers,
                     .block_size        = c.block_size,
                     .num_target_layers = c.num_target_layers,
                     .kv_heads          = static_cast<std::int32_t>(c.num_key_value_heads),
                     .head_dim          = static_cast<std::int32_t>(c.head_dim),
                     .target_layer_ids  = c.target_layer_ids};
    plan.window        = c.sliding_window;
    const Shapes shape = shapes(o, plan.window);
    plan.context_piece =
        dflash2::Drafter::context_workspace_bytes(c, p, static_cast<std::int32_t>(shape.piece), 1);
    plan.context_rows = dflash2::Drafter::context_workspace_bytes(
        c, p, 1, static_cast<std::int32_t>(o.commit_rows));
    plan.proposal = dflash2::Drafter::proposal_workspace_bytes(c, p, logits, o.max_context,
                                                               shape.width, shape.rows,
                                                               o.head_bytes);
    return plan;
}

Runtime::Plan dflash_plan(const dflash::Config& c, const dflash::Operands& p, DType logits,
                          const RuntimeOptions& o) {
    require_options(o, c.block_size);
    Runtime::Plan plan;
    plan.geometry = {.hidden            = c.hidden_size,
                     .vocab             = c.vocab_size,
                     .layers            = c.num_hidden_layers,
                     .block_size        = c.block_size,
                     .num_target_layers = c.num_target_layers,
                     .kv_heads          = static_cast<std::int32_t>(c.num_key_value_heads),
                     .head_dim          = static_cast<std::int32_t>(c.head_dim),
                     .target_layer_ids  = c.target_layer_ids};
    const std::uint32_t full = dflash::full_window(c, o.max_context, o.draft_tokens + 1);
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        plan.layer_window.push_back(dflash::layer_capacity(c, l, full));
    }
    plan.window = *std::max_element(plan.layer_window.begin(), plan.layer_window.end());
    const Shapes shape = shapes(o, plan.window);
    plan.context_piece = dflash::Drafter::context_workspace_bytes(
        c, p, full, static_cast<std::int32_t>(shape.piece), 1);
    plan.context_rows = dflash::Drafter::context_workspace_bytes(
        c, p, full, 1, static_cast<std::int32_t>(o.commit_rows));
    plan.proposal = dflash::Drafter::proposal_workspace_bytes(c, p, logits, full, o.max_context,
                                                              shape.width, shape.rows,
                                                              o.head_bytes);
    return plan;
}

// The rings: one per capacity, in the order the layers first read them, with each layer's ring
// and its index there.
struct Rings {
    std::vector<std::uint32_t> capacity, layers;
    std::vector<std::pair<std::size_t, std::uint32_t>> of_layer;
};

Rings rings(const Runtime::Plan& plan) {
    Rings r;
    for (std::uint32_t l = 0; l < plan.geometry.layers; ++l) {
        const std::uint32_t capacity =
            plan.layer_window.empty() ? plan.window : plan.layer_window.at(l);
        const auto at = std::find(r.capacity.begin(), r.capacity.end(), capacity);
        const auto ring = static_cast<std::size_t>(at - r.capacity.begin());
        if (at == r.capacity.end()) {
            r.capacity.push_back(capacity);
            r.layers.push_back(0);
        }
        r.of_layer.emplace_back(ring, r.layers[ring]++);
    }
    return r;
}

// The device allocations of a runtime with these options.
struct Sizes {
    std::uint32_t lanes = 0;
    std::size_t ring = 0, features = 0, operands = 0, workspace = 0;
};

Sizes sizes(const Runtime::Plan& plan, const RuntimeOptions& o) {
    const Runtime::Geometry& g = plan.geometry;
    Sizes s;
    s.lanes = o.sequences * (1 + o.kept_states);
    const Rings r = rings(plan);
    for (std::size_t i = 0; i < r.capacity.size(); ++i) {
        LayoutBuilder builder;
        (void)plan_cyclic_kv_cache(builder, r.layers[i], r.capacity[i], g.kv_heads, g.head_dim,
                                   static_cast<std::int32_t>(s.lanes));
        s.ring += builder.finish(kAlign, "drafter context ring");
    }
    s.features = aligned(g.target_layer_ids.size() * std::size_t(g.hidden) * o.feature_columns * 2);
    s.operands = operand_layout(o.draft_tokens, o.draft_rows).bytes;
    if (o.tree) { s.operands += 256 * o.draft_tokens * sizeof(float); }
    const std::uint32_t piece = shapes(o, plan.window).piece;
    const std::size_t store =
        aligned(std::size_t(g.hidden) * std::min(o.piece_columns, o.feature_columns) * 2);
    const std::size_t commit =
        std::max(aligned(std::size_t(piece) * 4) + plan.context_piece, plan.context_rows);
    s.workspace = std::max({store, commit, plan.proposal, plan.prepare}) + (1U << 20);
    return s;
}

} // namespace

Runtime::Runtime(const Model& model, Target target, RuntimeOptions options) : options_(options) {
    const Plan plan = dspine_plan(model, target.logits, options_);
    allocate(plan);
    drafter_ = std::make_unique<Drafter>(
        model, std::move(target),
        Tensor(table_.p, DType::BF16,
               {static_cast<std::int32_t>(model.config().rank),
                static_cast<std::int32_t>(model.config().vocab_size)}),
        window_, options_.max_context, static_cast<std::int32_t>(options_.draft_rows),
        static_cast<std::int32_t>(options_.draft_tokens + 1));
}

Runtime::Runtime(const dflash2::Config& config, dflash2::Operands operands, Target target,
                 RuntimeOptions options)
    : options_(options) {
    const Plan plan = dflash2_plan(config, operands, target.logits, options_);
    allocate(plan);
    dflash2_ = std::make_unique<dflash2::Drafter>(
        config, std::move(operands), std::move(target), options_.max_context,
        static_cast<std::int32_t>(options_.draft_rows),
        static_cast<std::int32_t>(options_.draft_tokens + 1));
}

void Runtime::allocate(const Plan& plan) {
    const Sizes s = sizes(plan, options_);
    geometry_     = plan.geometry;
    window_       = plan.window;
    const Geometry& g = geometry_;
    tap_of_.assign(g.num_target_layers, -1);
    for (std::size_t t = 0; t < g.target_layer_ids.size(); ++t) {
        tap_of_.at(g.target_layer_ids[t]) = static_cast<int>(t);
    }
    const Rings r = rings(plan);
    for (std::size_t i = 0; i < r.capacity.size(); ++i) {
        LayoutBuilder builder;
        const CyclicKVCacheLayout layout =
            plan_cyclic_kv_cache(builder, r.layers[i], r.capacity[i], g.kv_heads, g.head_dim,
                                 static_cast<std::int32_t>(s.lanes));
        DeviceBuffer& backing =
            ring_backings_.emplace_back(builder.finish(kAlign, "drafter context ring"));
        // Finite values in every slot before a lane's positions reach it.
        backing.fill(0);
        rings_.push_back(
            std::make_unique<CyclicKVCache>(DeviceSpan{backing.p, backing.bytes}, layout));
    }
    for (const auto& [ring, index] : r.of_layer) {
        views_.push_back(rings_[ring]->layer_view(index));
    }
    if (plan.table != 0) { table_ = DeviceBuffer(plan.table); }
    features_ = DeviceBuffer(s.features);
    operands_ = DeviceBuffer(s.operands);
    operands_.fill(0);
    const OperandLayout o = operand_layout(options_.draft_tokens, options_.draft_rows);
    std::array<std::int32_t, kMaxRows> ones{};
    ones.fill(1);
    operands_.copy_from_host(ones.data(), sizeof(ones), o.ones);
    const std::vector<ops::SamplingConfig> greedy(options_.draft_rows);
    operands_.copy_from_host(greedy.data(), greedy.size() * sizeof(ops::SamplingConfig),
                             o.configs);
    workspace_backing_ = DeviceBuffer(s.workspace);
    work_    = std::make_unique<WorkspaceArena>(
        DeviceSpan{workspace_backing_.p, workspace_backing_.bytes});
    if (options_.tree) {
        tree_staging_ = std::make_unique<PinnedHostBuffer>(272 * options_.draft_tokens * 4);
    }
    staging_ = std::make_unique<PinnedHostBuffer>(
        staging_bytes(options_.draft_tokens, options_.draft_rows));
}

Runtime::Runtime(const dflash::Config& config, dflash::Operands operands, Target target,
                 RuntimeOptions options)
    : options_(options) {
    const Plan plan = dflash_plan(config, operands, target.logits, options_);
    allocate(plan);
    dflash_ = std::make_unique<dflash::Drafter>(
        config, std::move(operands), std::move(target),
        dflash::full_window(config, options_.max_context, options_.draft_tokens + 1),
        options_.max_context, static_cast<std::int32_t>(options_.draft_rows),
        static_cast<std::int32_t>(options_.draft_tokens + 1));
}

Runtime::~Runtime() = default;

int Runtime::tap_of(std::uint32_t layer) const noexcept {
    return layer < tap_of_.size() ? tap_of_[layer] : -1;
}

std::uint32_t Runtime::lane(std::uint32_t sequence, std::uint32_t state) const {
    if (sequence >= options_.sequences || state > options_.kept_states) {
        throw std::out_of_range("DSpine runtime: no such lane");
    }
    return state * options_.sequences + sequence;
}

std::uint64_t Runtime::device_bytes() const noexcept {
    std::uint64_t rings = 0;
    for (const auto& backing : ring_backings_) { rings += backing.bytes; }
    return rings + table_.bytes + features_.bytes + operands_.bytes + workspace_backing_.bytes;
}

std::uint64_t Runtime::planned_bytes(const Model& model, DType logits,
                                     const RuntimeOptions& options) {
    const Plan plan = dspine_plan(model, logits, options);
    const Sizes s   = sizes(plan, options);
    return s.ring + plan.table + s.features + s.operands + s.workspace;
}

std::uint64_t Runtime::planned_bytes(const dflash2::Config& config,
                                     const dflash2::Operands& operands, DType logits,
                                     const RuntimeOptions& options) {
    const Plan plan = dflash2_plan(config, operands, logits, options);
    const Sizes s   = sizes(plan, options);
    return s.ring + s.features + s.operands + s.workspace;
}

std::uint64_t Runtime::planned_bytes(const dflash::Config& config,
                                     const dflash::Operands& operands, DType logits,
                                     const RuntimeOptions& options) {
    const Plan plan = dflash_plan(config, operands, logits, options);
    const Sizes s   = sizes(plan, options);
    return s.ring + s.features + s.operands + s.workspace;
}

void Runtime::prepare(cudaStream_t stream) {
    if (!drafter_) { return; }
    work_->reset();
    drafter_->prepare(*work_, stream);
    work_->reset();
}

void Runtime::store_tap(std::uint32_t tap, const Tensor& rows, std::uint32_t column,
                        cudaStream_t stream) {
    const std::int32_t h  = static_cast<std::int32_t>(geometry_.hidden);
    const std::int32_t n  = rows.ne[1];
    require(tap < taps() && rows.ne[0] == h && n >= 1 && rows.ne[2] == 1 && rows.ne[3] == 1 &&
                (rows.dtype == DType::FP32 || rows.dtype == DType::BF16) &&
                std::uint64_t(column) + std::uint64_t(n) <= options_.feature_columns,
            "a tap is FP32 or BF16 [hidden, n] within the feature columns");
    const std::size_t row          = std::size_t(h) * 2;
    const std::size_t column_bytes = row * taps();
    const auto piece = static_cast<std::int32_t>(options_.piece_columns);
    for (std::int32_t done = 0; done < n; done += piece) {
        const std::int32_t m = std::min(piece, n - done);
        work_->reset();
        Tensor source = rows.slice(1, done, m);
        if (rows.dtype == DType::FP32) {
            source = work_->alloc(DType::BF16, {h, m});
            ops::cast_fp32_to_bf16(rows.slice(1, done, m), source, stream);
        }
        auto* destination = static_cast<std::uint8_t*>(features_.p) +
                            (std::size_t(column) + std::size_t(done)) * column_bytes +
                            std::size_t(tap) * row;
        CUDA_CHECK(cudaMemcpy2DAsync(destination, column_bytes, source.data, row, row,
                                     std::size_t(m), cudaMemcpyDeviceToDevice, stream));
    }
    work_->reset();
}

void Runtime::commit(std::uint32_t lane, std::uint32_t position, std::uint32_t column,
                     std::uint32_t count, cudaStream_t stream) {
    if (count == 0) { return; }
    require(lane < std::uint32_t(rings_.front()->lane_capacity()) &&
                std::uint64_t(column) + count <= options_.feature_columns &&
                std::uint64_t(position) + count <= options_.max_context,
            "a commit names a lane, feature columns and positions in range");
    const OperandLayout o = operand_layout(options_.draft_tokens, options_.draft_rows);
    const auto rows       = static_cast<std::int32_t>(std::size_t(taps()) * geometry_.hidden);
    if (count > window_) {
        // No later block sees a position before the last window.
        column += count - window_;
        position += count - window_;
        count = window_;
    }
    auto* operands = static_cast<std::uint8_t*>(operands_.p);
    Tensor counts(operands + o.count, DType::I32, {1});
    Tensor lanes(operands + o.lane, DType::I32, {1});
    ops::set_i32_scalar(lanes, static_cast<std::int32_t>(lane), stream);
    const std::uint32_t piece = std::min(options_.piece_columns, window_);
    if (options_.cuda_graphs && column == 0 && count <= kCommitGraphMax && count <= piece) {
        const auto n = static_cast<std::int32_t>(count);
        Tensor positions(operands + o.commit_positions, DType::I32, {n});
        ops::fill_i32_positions(positions, static_cast<std::int32_t>(position), stream);
        ops::set_i32_scalar(counts, n, stream);
        const Tensor features(features_.p, DType::BF16, {rows, n, 1});
        const ContextCall call{.features  = features,
                               .positions = positions.view({n, 1}),
                               .counts    = counts,
                               .lanes     = lanes,
                               .min_count = count,
                               .max_count = count};
        replay_graph(commit_graphs_[count], true, stream, [&] {
            work_->reset();
            materialize(call, stream);
            work_->reset();
        });
        return;
    }
    for (std::uint32_t done = 0; done < count; done += piece) {
        const std::uint32_t m = std::min(piece, count - done);
        const auto n          = static_cast<std::int32_t>(m);
        work_->reset();
        Tensor positions = work_->alloc(DType::I32, {n});
        ops::fill_i32_positions(positions, static_cast<std::int32_t>(position + done), stream);
        ops::set_i32_scalar(counts, n, stream);
        const Tensor features(static_cast<std::uint8_t*>(features_.p) +
                                  (std::size_t(column) + done) * std::size_t(rows) * 2,
                              DType::BF16, {rows, n, 1});
        materialize({.features  = features,
                     .positions = positions.view({n, 1}),
                     .counts    = counts,
                     .lanes     = lanes,
                     .min_count = m,
                     .max_count = m},
                    stream);
    }
    work_->reset();
}

void Runtime::commit_rows(const Tensor& lanes, const Tensor& positions, std::uint32_t column,
                          cudaStream_t stream) {
    const std::int32_t n = lanes.ne[0];
    require(lanes.dtype == DType::I32 && positions.dtype == DType::I32 && n >= 1 &&
                std::uint32_t(n) <= options_.commit_rows && positions.ne[0] == n &&
                std::uint64_t(column) + std::uint64_t(n) <= options_.feature_columns,
            "a row commit names up to commit_rows lanes and positions within the features");
    const OperandLayout o = operand_layout(options_.draft_tokens, options_.draft_rows);
    const auto rows       = static_cast<std::int32_t>(std::size_t(taps()) * geometry_.hidden);
    const Tensor features(static_cast<std::uint8_t*>(features_.p) +
                              std::size_t(column) * std::size_t(rows) * 2,
                          DType::BF16, {rows, 1, n});
    const Tensor counts(static_cast<std::uint8_t*>(operands_.p) + o.ones, DType::I32, {n});
    work_->reset();
    materialize({.features  = features,
                 .positions = Tensor(positions.data, DType::I32, {1, n}),
                 .counts    = counts,
                 .lanes     = Tensor(lanes.data, DType::I32, {n}),
                 .min_count = 1,
                 .max_count = 1},
                stream);
    work_->reset();
}

void Runtime::materialize(const ContextCall& call, cudaStream_t stream) {
    if (dflash2_) {
        dflash2_->materialize(call, views_, *work_, stream);
    } else if (dflash_) {
        dflash_->materialize(call, views_, *work_, stream);
    } else {
        drafter_->materialize(call, views_, *work_, stream);
    }
}

void Runtime::draft(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> anchors,
                    std::span<const std::uint32_t> positions, std::uint32_t k,
                    std::span<std::int32_t> drafts, std::span<float> confidence,
                    cudaStream_t stream, std::span<const ops::SamplingConfig> samplers,
                    ProposalTree* tree) {
    const std::size_t b = lanes.size();
    require(!tree || (b == 1 && tree_staging_ && dflash2_ && samplers.empty()),
            "a proposal tree needs one greedy DFlash2 row");
    require(b >= 1 && b <= options_.draft_rows && anchors.size() == b && positions.size() == b &&
                k >= 1 && k <= options_.draft_tokens &&
                (tree ? (drafts.empty() || drafts.size() == k) && confidence.empty()
                      : drafts.size() == b * k && confidence.size() == b * k) &&
                (samplers.empty() || samplers.size() == b),
            "a draft names 1..draft_rows rows of 1..draft_tokens drafts");
    for (std::size_t j = 0; j < b; ++j) {
        require(lanes[j] < std::uint32_t(rings_.front()->lane_capacity()) && anchors[j] >= 0 &&
                    anchors[j] < std::int32_t(geometry_.vocab) &&
                    std::uint64_t(positions[j]) + k <= options_.max_context,
                "a row names a lane, an anchor and a position in range");
    }
    const OperandLayout o = operand_layout(options_.draft_tokens, options_.draft_rows);
    auto* host            = static_cast<std::int32_t*>(staging_->data());
    for (std::size_t j = 0; j < b; ++j) {
        host[j]                = anchors[j];
        host[kMaxRows + j]     = static_cast<std::int32_t>(positions[j]);
        host[2 * kMaxRows + j] = static_cast<std::int32_t>(k + 1);
        host[3 * kMaxRows + j] = static_cast<std::int32_t>(lanes[j]);
    }
    auto* operands = static_cast<std::uint8_t*>(operands_.p);
    CUDA_CHECK(cudaMemcpyAsync(operands + o.inputs, host, 4 * kMaxRows * 4,
                               cudaMemcpyHostToDevice, stream));
    // Coupled when a row draws by Gumbel at a positive temperature; the operands keep greedy
    // configs otherwise. Every other row of a coupled call selects greedily.
    const bool coupled =
        std::any_of(samplers.begin(), samplers.end(), [](const ops::SamplingConfig& c) {
            return c.draw == ops::kSampleDrawGumbel && c.temperature > 0.0F;
        });
    if (coupled || sampled_configs_) {
        auto* configs = reinterpret_cast<ops::SamplingConfig*>(
            static_cast<std::uint8_t*>(staging_->data()) +
            aligned(4 * kMaxRows * 4 + 2 * std::size_t(options_.draft_tokens) *
                                           options_.draft_rows * 4));
        for (std::size_t j = 0; j < options_.draft_rows; ++j) {
            ops::SamplingConfig config;
            if (coupled && j < b) {
                config.temperature = samplers[j].temperature;
                config.top_k       = samplers[j].top_k;
                config.top_p       = samplers[j].top_p;
                config.min_p       = samplers[j].min_p;
                config.seed        = samplers[j].seed;
                config.draw        = samplers[j].draw;
            }
            configs[j] = config;
        }
        CUDA_CHECK(cudaMemcpyAsync(operands + o.configs, configs,
                                   options_.draft_rows * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        sampled_configs_ = coupled;
    }
    const auto rows  = static_cast<std::int32_t>(b);
    const auto steps = static_cast<std::int32_t>(k);
    auto* inputs     = reinterpret_cast<std::int32_t*>(operands + o.inputs);
    const Tensor anchor_ids(inputs, DType::I32, {rows});
    const Tensor frontiers(inputs + kMaxRows, DType::I32, {rows});
    const Tensor valid(inputs + 2 * kMaxRows, DType::I32, {rows});
    const Tensor lane_ids(inputs + 3 * kMaxRows, DType::I32, {rows});
    Tensor out_drafts(operands + o.drafts, DType::I32, {steps, rows});
    Tensor candidates(operands + o.candidates, DType::I32, {16, steps, rows});
    Tensor q(operands + o.q, DType::FP32, {16, steps, rows});
    Tensor out_confidence(operands + o.confidence, DType::FP32, {steps, rows});
    const ProposalCall call{.anchors       = anchor_ids,
                       .frontiers     = frontiers,
                       .valid_columns = valid,
                       .lanes         = lane_ids,
                       .configs = reinterpret_cast<const ops::SamplingConfig*>(operands + o.configs),
                       .batch      = rows,
                       .width      = steps + 1,
                       .drafts     = out_drafts,
                       .candidates = candidates,
                       .proposal_q = q,
                       .confidence = out_confidence,
                       .coupled    = coupled,
                       .edges = tree ? Tensor(operands + o.bytes, DType::FP32,
                                              {16, 16, steps, rows})
                                     : Tensor{}};
    const std::uint32_t key = (tree ? 1U << 17 : 0U) | (coupled ? 1U << 16 : 0U) |
                              (static_cast<std::uint32_t>(rows) << 8) |
                              static_cast<std::uint32_t>(steps);
    replay_graph(draft_graphs_[key], options_.cuda_graphs, stream, [&] {
        work_->reset();
        if (dflash2_) {
            dflash2_->propose(call, views_, *work_, stream);
        } else if (dflash_) {
            dflash_->propose(call, views_, *work_, stream);
        } else {
            drafter_->propose(call, views_, *work_, stream);
        }
        work_->reset();
    });
    auto* back = host + 4 * kMaxRows;
    if (!drafts.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(back, out_drafts.data, b * k * 4, cudaMemcpyDeviceToHost, stream));
    }
    if (tree) {
        auto* ids = static_cast<std::int32_t*>(tree_staging_->data());
        auto* edges = reinterpret_cast<float*>(ids + 16 * k);
        CUDA_CHECK(cudaMemcpyAsync(ids, candidates.data, 16 * k * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(edges, call.edges.data, 256 * k * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        if (!drafts.empty()) { std::memcpy(drafts.data(), back, k * 4); }
        tree->build(anchors.front(), static_cast<int>(k), ids, edges);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(back + b * k, out_confidence.data, b * k * 4,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(ninfer::wait_for_stream(stream));
    std::memcpy(drafts.data(), back, b * k * 4);
    std::memcpy(confidence.data(), back + b * k, b * k * 4);
}

void Runtime::compact_features(std::span<const std::int32_t> path, cudaStream_t stream) {
    auto* base = static_cast<std::uint8_t*>(features_.p);
    const auto stride = std::size_t(geometry_.hidden) * taps() * 2;
    // The parent precedes its children. Each source is still intact at its turn.
    for (std::size_t i = 0; i < path.size(); ++i) {
        require(path[i] >= 0 && std::size_t(path[i]) < options_.feature_columns &&
                    (!i || path[i] > path[i - 1]), "expected increasing feature columns");
        if (std::size_t(path[i]) == i) { continue; }
        CUDA_CHECK(cudaMemcpyAsync(base + i * stride, base + path[i] * stride, stride,
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void Runtime::copy_lane(std::uint32_t from, std::uint32_t to, cudaStream_t stream) {
    if (from == to) { return; }
    require(from < std::uint32_t(rings_.front()->lane_capacity()) &&
                to < std::uint32_t(rings_.front()->lane_capacity()),
            "a lane copy names two lanes");
    for (const auto& ring : rings_) {
        const CyclicKVCacheSlotView source = ring->slot_view(static_cast<std::int32_t>(from));
        const CyclicKVCacheSlotView target = ring->slot_view(static_cast<std::int32_t>(to));
        for (std::uint32_t layer = 0; layer < source.layers; ++layer) {
            const auto* k = static_cast<const std::uint8_t*>(source.k_layer0.data) +
                            std::ptrdiff_t(layer) * source.k_layer_pitch_bytes;
            const auto* v = static_cast<const std::uint8_t*>(source.v_layer0.data) +
                            std::ptrdiff_t(layer) * source.v_layer_pitch_bytes;
            auto* dk = static_cast<std::uint8_t*>(target.k_layer0.data) +
                       std::ptrdiff_t(layer) * target.k_layer_pitch_bytes;
            auto* dv = static_cast<std::uint8_t*>(target.v_layer0.data) +
                       std::ptrdiff_t(layer) * target.v_layer_pitch_bytes;
            CUDA_CHECK(cudaMemcpyAsync(dk, k, source.k_layer_bytes, cudaMemcpyDeviceToDevice,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(dv, v, source.v_layer_bytes, cudaMemcpyDeviceToDevice,
                                       stream));
        }
    }
}

std::uint64_t Runtime::image_bytes(std::uint32_t position) const noexcept {
    std::uint64_t bytes = 0;
    for (const auto& ring : rings_) {
        const std::uint64_t used = std::min<std::uint64_t>(position, ring->capacity());
        bytes += used * std::uint64_t(ring->head_dim()) * 2 * std::uint64_t(ring->num_kv_heads()) *
                 2 * ring->layer_count();
    }
    return bytes;
}

} // namespace ninfer::models::dspine
