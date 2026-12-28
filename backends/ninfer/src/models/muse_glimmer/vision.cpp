#include "models/muse_glimmer/vision.h"

#include "core/qtype.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/vision_kernels.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/linear/stq/orbit_linear.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer {
namespace {

namespace vk = vision_kernels;

constexpr std::size_t kAlign = 256;
// The tower's attention: 16 heads of 96 in the dense flash Op, scale 1/sqrt(96).
constexpr int kHeads       = 16;
constexpr int kHeadDim     = 96;
constexpr float kAttnScale = 0.10206207261596575410f;
// Rows per product call of a block's projections and MLP: the FP32 products of a chunk stay small
// while each call still fills the device.
constexpr int kChunkRows = 4096;

std::size_t round_up(std::size_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

const float* fp32(const Model& model, WeightId id, std::int32_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {count});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

// A contiguous BF16 matrix [n][k] on the device as ops::linear takes it.
Weight bf16_weight(const void* data, int n, int k) {
    Weight w;
    w.payload       = data;
    w.payload_bytes = std::uint64_t(n) * std::uint64_t(k) * 2;
    w.qtype         = QType::BF16;
    w.shape[0] = w.padded_shape[0] = w.n = n;
    w.shape[1] = w.padded_shape[1] = w.k = k;
    w.ndim                               = 2;
    w.qdata                              = data;
    w.layout                             = QuantLayout::Contiguous;
    return w;
}

// Q, K or V (part 0, 1 or 2) of n rows of rotated values [rows][3 hidden], read in place.
Tensor qkv_part(const __nv_bfloat16* rotated, int part, int n, int h) {
    Tensor t(const_cast<__nv_bfloat16*>(rotated) + std::size_t(part) * h, DType::BF16,
             {kHeadDim, kHeads, n});
    t.nb[2] = std::int64_t(3) * h * std::int64_t(sizeof(__nv_bfloat16));
    return t;
}

// The rows of a grid_h x grid_w group in window order: the windows of window_h x window_w patches
// of the grid (padded to whole windows) one after another, row by row, the patches of each in
// raster order; `bounds` the first row of each window and, last, the row count.
struct WindowLayout {
    std::vector<std::int32_t> order;
    std::vector<std::int32_t> bounds;
};

WindowLayout window_layout(int grid_h, int grid_w, int window_h, int window_w) {
    WindowLayout out;
    out.order.reserve(std::size_t(grid_h) * std::size_t(grid_w));
    for (int wy = 0; wy < grid_h; wy += window_h) {
        for (int wx = 0; wx < grid_w; wx += window_w) {
            out.bounds.push_back(int(out.order.size()));
            for (int y = wy; y < std::min(grid_h, wy + window_h); ++y) {
                for (int x = wx; x < std::min(grid_w, wx + window_w); ++x) {
                    out.order.push_back(y * grid_w + x);
                }
            }
        }
    }
    out.bounds.push_back(int(out.order.size()));
    return out;
}

// Points `pointer`, which addresses the stored object `parent` in pinned host memory, at the same
// byte of the object's copy at `target` instead; null stays null.
template <class T>
void relocate(T*& pointer, const WeightParent& parent, std::byte* target) {
    if (pointer == nullptr) { return; }
    const auto* byte  = static_cast<const std::byte*>(static_cast<const void*>(pointer));
    const auto* begin = static_cast<const std::byte*>(static_cast<const void*>(parent.data));
    if (byte < begin || byte >= begin + parent.geometry.bytes) {
        throw std::logic_error("muse_glimmer vision: a block matrix addresses another object");
    }
    pointer = static_cast<T*>(static_cast<void*>(target + (byte - begin)));
}

} // namespace

VisionTower::VisionTower(const Model& model, std::uint32_t max_patches, bool nvfp4_a4,
                         bool nvfp4_int8)
    : max_patches_(max_patches) {
    if (!model.vision() || !model.vision_config()) {
        throw std::invalid_argument("muse_glimmer vision: the model holds no vision tower");
    }
    if (max_patches == 0) { throw std::invalid_argument("muse_glimmer vision: no patch capacity"); }
    config_                = *model.vision_config();
    const VisionWeights& w = *model.vision();
    if (config_.merge_size != 2 || config_.out_hidden_size != 4 * config_.hidden_size) {
        throw std::invalid_argument("muse_glimmer vision: the tower merges 2 x 2 cells");
    }
    if (config_.num_attention_heads != std::uint32_t(kHeads) ||
        config_.head_dim() != std::uint32_t(kHeadDim)) {
        throw std::invalid_argument("muse_glimmer vision: the tower runs 16 heads of 96");
    }
    const int h = int(config_.hidden_size), inner = int(config_.intermediate_size);
    const int patch = int(3 * config_.patch_temporal * config_.patch_size * config_.patch_size);
    const auto bf16 = [&](WeightId id, int n, int k) {
        ops::SingleProjectionWeight p = ops::prepare_linear_weight(model.input(id));
        if ((p.weight.qtype != QType::BF16 && !is_stq(p.weight.qtype)) || p.weight.n != n ||
            p.weight.k != k) {
            throw std::invalid_argument(model.weight(id).name + ": expected BF16 or STQ [" +
                                        std::to_string(n) + ", " + std::to_string(k) + "]");
        }
        p.policy = ops::LinearPolicy::A16Only;
        return p;
    };
    const auto matrix = [&](WeightId id, int n, int k) {
        const BoundWeight& bound = model.weight(id);
        const WeightRegion region = contiguous_weight_region(bound.view);
        const WeightGeometry& g   = region.parent->geometry;
        Matrix out;
        if (is_stq(g.format)) {
            out.stq = ops::prepare_linear_weight(model.input(id)).weight;
            if (out.stq->n != n || out.stq->k != k) {
                throw std::invalid_argument(bound.name + ": expected STQ [" + std::to_string(n) +
                                            ", " + std::to_string(k) + "]");
            }
            return out;
        }
        if (g.format != QType::MXFP8 || g.layout != QuantLayout::RowSplit || g.shape.size() != 2 ||
            g.shape[1] != std::uint64_t(k) || g.padded_columns != std::uint64_t(k)) {
            throw std::invalid_argument(bound.name + ": expected an STQ or MXFP8 RowSplit matrix of " +
                                        std::to_string(k) + " columns");
        }
        const WeightRowPlanes planes = weight_row_planes(region);
        if (planes.row_count != std::uint64_t(n) || planes.codes == nullptr ||
            planes.scales == nullptr) {
            throw std::invalid_argument(bound.name + ": expected " + std::to_string(n) + " rows");
        }
        Mxfp8& m    = out.words;
        m.codes     = reinterpret_cast<const std::uint8_t*>(planes.codes);
        m.scales    = reinterpret_cast<const std::uint8_t*>(planes.scales);
        m.code_row  = std::int64_t(planes.code_row_bytes);
        m.scale_row = std::int64_t(planes.scale_row_bytes);
        m.n         = n;
        m.k         = k;
        return out;
    };
    patch_embedding_ = bf16(w.patch_embedding, h, patch);
    adapter_fc1_     = bf16(w.adapter_fc1, int(config_.projector_hidden_size),
                            int(config_.out_hidden_size));
    adapter_fc2_     = bf16(w.adapter_fc2, int(config_.projector_hidden_size),
                            int(config_.projector_hidden_size));
    projection_      = bf16(w.projection, int(config_.text_hidden_size),
                            int(config_.projector_hidden_size));
    {
        const std::int32_t cells =
            std::int32_t(config_.pos_emb_height) * std::int32_t(config_.pos_emb_width);
        const Tensor table = weight_tensor(model.weight(w.position_table).view, {h, cells});
        if (table.dtype != DType::BF16) {
            throw std::invalid_argument("muse_glimmer vision: the position table must be BF16");
        }
        position_table_ = static_cast<const __nv_bfloat16*>(table.data);
    }
    ln_pre_weight_  = fp32(model, w.ln_pre_weight, h);
    ln_pre_bias_    = fp32(model, w.ln_pre_bias, h);
    ln_post_weight_ = fp32(model, w.ln_post_weight, h);
    ln_post_bias_   = fp32(model, w.ln_post_bias, h);
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const VisionLayerWeights& lw = w.layers[i];
        Layer layer;
        layer.full         = config_.full_attention.at(i);
        layer.query        = matrix(lw.query, h, h);
        layer.key          = matrix(lw.key, h, h);
        layer.value        = matrix(lw.value, h, h);
        layer.output       = matrix(lw.output, h, h);
        layer.fc2          = matrix(lw.fc2, h, inner);
        if (layer.query.stq.has_value() != layer.key.stq.has_value() ||
            layer.query.stq.has_value() != layer.value.stq.has_value()) {
            throw std::invalid_argument(model.weight(lw.query).name +
                                        ": STQ beside MXFP8 key or value rows");
        }
        layer.fc1          = ops::prepare_linear_weight(model.input(lw.fc1));
        const bool nvfp4 = layer.fc1.weight.qtype == QType::NVFP4;
        if ((!nvfp4 && !is_stq(layer.fc1.weight.qtype)) || layer.fc1.weight.n != inner ||
            layer.fc1.weight.k != h) {
            throw std::invalid_argument(model.weight(lw.fc1).name + ": expected NVFP4 or STQ [" +
                                        std::to_string(inner) + ", " + std::to_string(h) + "]");
        }
        if (nvfp4 && !nvfp4_a4) { layer.fc1.policy = ops::LinearPolicy::A16Only; }
        if (nvfp4 && nvfp4_int8 && inner % 128 == 0 && h % 64 == 0) {
            layer.fc1.policy = ops::LinearPolicy::AllowNvfp4Int8;
        }
        layer.norm1_weight = fp32(model, lw.norm1_weight, h);
        layer.norm1_bias   = fp32(model, lw.norm1_bias, h);
        layer.norm2_weight = fp32(model, lw.norm2_weight, h);
        layer.norm2_bias   = fp32(model, lw.norm2_bias, h);
        layer.query_bias   = fp32(model, lw.query_bias, h);
        layer.key_bias     = fp32(model, lw.key_bias, h);
        layer.value_bias   = fp32(model, lw.value_bias, h);
        layer.output_bias  = fp32(model, lw.output_bias, h);
        layer.fc1_bias     = fp32(model, lw.fc1_bias, inner);
        layer.fc2_bias     = fp32(model, lw.fc2_bias, h);
        layers_.push_back(layer);
    }
    if (model.vision_overlay()) {
        // Each stored object of a block goes whole to its place in the slot, once for all the
        // matrices it holds (the query, key and value rows share one), and the block's pointers
        // move from the pinned copy to the slot's.
        std::vector<std::vector<const WeightParent*>> parents(w.layers.size());
        std::vector<std::vector<std::size_t>> places(w.layers.size());
        copies_.resize(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            const VisionLayerWeights& lw = w.layers[i];
            std::size_t offset           = 0;
            for (const WeightId id : {lw.query, lw.key, lw.value, lw.output, lw.fc1, lw.fc2}) {
                const WeightParent* parent = contiguous_weight_region(model.weight(id).view).parent;
                const auto held = std::find(parents[i].begin(), parents[i].end(), parent);
                const bool copied = held != parents[i].end();
                places[i].push_back(copied ? places[i][std::size_t(held - parents[i].begin())]
                                           : offset);
                parents[i].push_back(parent);
                if (copied) { continue; }
                copies_[i].push_back({parent->data, offset, std::size_t(parent->geometry.bytes)});
                pinned_bytes_ += std::size_t(parent->geometry.bytes);
                offset += round_up(std::size_t(parent->geometry.bytes));
            }
            slot_bytes_ = std::max(slot_bytes_, offset);
        }
        for (DeviceBuffer& slot : slots_) { slot = DeviceBuffer(slot_bytes_); }
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            auto* slot   = static_cast<std::byte*>(slots_[i % 2].p);
            Layer& layer = layers_[i];
            const auto at = [&](std::size_t m) { return slot + places[i][m]; };
            std::size_t m = 0;
            const auto move_weight = [&](Weight& w) {
                for (const void** p :
                     {&w.payload, &w.qdata, &w.qhigh, &w.scales, &w.weight_divisors}) {
                    relocate(*p, *parents[i][m], at(m));
                }
            };
            const auto move = [&](Matrix& x) {
                relocate(x.words.codes, *parents[i][m], at(m));
                relocate(x.words.scales, *parents[i][m], at(m));
                if (x.stq) { move_weight(*x.stq); }
            };
            for (Matrix* x : {&layer.query, &layer.key, &layer.value, &layer.output}) {
                move(*x);
                ++m;
            }
            Weight& fc1 = layer.fc1.weight;
            move_weight(fc1);
            if (fc1.input_columns != nullptr || fc1.output_rows != nullptr) {
                throw std::logic_error("muse_glimmer vision: fc1 carries a gather");
            }
            ++m;
            move(layer.fc2);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&copied_[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&used_[s], cudaEventDisableTiming));
        }
    }
    text_eps_ = model.config().rms_norm_eps;
    // The axial RoPE frequencies: theta^(-2i / (D/2)), i < D/4, as the release computes them.
    const int quarter = int(config_.head_dim() / 4);
    std::vector<float> freq(static_cast<std::size_t>(quarter));
    const float spatial = float(config_.head_dim() / 2);
    for (int i = 0; i < quarter; ++i) {
        freq[std::size_t(i)] =
            1.0f / std::pow(config_.rope_theta, float(2 * i) / spatial);
    }
    inv_freq_ = DeviceBuffer(freq.size() * sizeof(float));
    inv_freq_.copy_from_host(freq.data(), freq.size() * sizeof(float));
}

VisionTower::~VisionTower() {
    for (int s = 0; s < 2; ++s) {
        if (copied_[s] != nullptr) { (void)cudaEventDestroy(copied_[s]); }
        if (used_[s] != nullptr) { (void)cudaEventDestroy(used_[s]); }
    }
    if (copy_stream_ != nullptr) { (void)cudaStreamDestroy(copy_stream_); }
}

void VisionTower::upload(std::size_t i) const {
    const int s = int(i % 2);
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, used_[s], 0));
    auto* slot = static_cast<std::byte*>(slots_[s].p);
    for (const Copy& c : copies_[i]) {
        CUDA_CHECK(cudaMemcpyAsync(slot + c.offset, c.source, c.bytes, cudaMemcpyHostToDevice,
                                   copy_stream_));
    }
    CUDA_CHECK(cudaEventRecord(copied_[s], copy_stream_));
}

std::size_t VisionTower::workspace_bytes() const {
    const std::size_t n = max_patches_, h = config_.hidden_size, inner = config_.intermediate_size;
    const std::size_t chunk = std::min<std::size_t>(n, kChunkRows);
    const std::size_t cells = n / 4;
    const std::size_t big   = config_.projector_hidden_size, text = config_.text_hidden_size;
    const auto linear       = [&](const ops::SingleProjectionWeight& w, std::size_t tokens) {
        return round_up(ops::linear_workspace_capacity_bytes(
            w.weight.qtype, w.weight.n, w.weight.k, w.policy, 1,
            std::int32_t(std::max<std::size_t>(tokens, 1))));
    };
    const auto bf16_linear = [&](std::size_t rows, std::size_t columns, std::size_t tokens) {
        return round_up(ops::linear_workspace_capacity_bytes(
            QType::BF16, std::int32_t(rows), std::int32_t(columns), ops::LinearPolicy::A16Only, 1,
            std::int32_t(std::max<std::size_t>(tokens, 1))));
    };
    // The window order, the windows' first rows, the residual and a block's input.
    const std::size_t persistent =
        round_up(n * 4) + round_up((n + 1) * 4) + round_up(n * h * 4) + round_up(n * h * 2);
    const std::size_t embed = round_up(n * h * 4) + linear(patch_embedding_, n);
    // The flash Op's tile descriptors for up to one window a row (a bound past any grid).
    const std::size_t windows = round_up(ops::packed_softmax_attention_workspace_capacity_bytes(
        {kHeadDim, kHeads, kHeads}, std::int32_t(n), std::int32_t(n), 1, std::int32_t(n)));
    // The rows that a stack's matrices decode to, and the workspace of its product.
    const auto decoded = [&](const Matrix& first, std::size_t rows, std::size_t columns) {
        return first.stq ? std::size_t(0) : round_up(rows * columns * 2);
    };
    const auto product = [&](const Matrix& first, std::size_t rows, std::size_t columns) {
        // An FP32 plane where a stack's matrices fill a part of the output's columns each.
        return first.stq ? round_up(ops::detail::orbit_workspace_bytes(
                               std::int32_t(rows), std::int32_t(columns), std::int32_t(chunk)))
                         : bf16_linear(rows, columns, chunk);
    };
    std::size_t attention = 0, mlp = 0;
    for (const Layer& layer : layers_) {
        attention = std::max(
            attention,
            decoded(layer.query, 3 * h, h) + round_up(n * 3 * h * 2) +
                std::max(round_up(chunk * 3 * h * 4) + product(layer.query, 3 * h, h),
                         round_up(n * h * 2) +
                             std::max(windows, decoded(layer.output, h, h) +
                                                   round_up(chunk * h * 4) +
                                                   product(layer.output, h, h))));
        mlp = std::max(mlp, decoded(layer.fc2, h, inner) + round_up(chunk * inner * 4) +
                                round_up(chunk * inner * 2) + round_up(chunk * h * 4) +
                                std::max(linear(layer.fc1, chunk), product(layer.fc2, h, inner)));
    }
    const std::size_t post = round_up(n * h * 4) + round_up(cells * 4 * h * 2) +
                             round_up(cells * std::max(big, text) * 4) + round_up(cells * big * 2) +
                             std::max({linear(adapter_fc1_, cells), linear(adapter_fc2_, cells),
                                       linear(projection_, cells)});
    return persistent + std::max({embed, attention, mlp, post}) + (std::size_t(4) << 20);
}

void VisionTower::linear(const __nv_bfloat16* x, int tokens, const ops::SingleProjectionWeight& w,
                         float* out, WorkspaceArena& workspace, cudaStream_t stream) const {
    const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.weight.k, tokens});
    Tensor o(out, DType::FP32, {w.weight.n, tokens});
    ops::linear(in, w.weight, o, w.policy, workspace, stream);
}

VisionTower::Stack VisionTower::stack(std::initializer_list<const Matrix*> parts,
                                      WorkspaceArena& workspace, cudaStream_t stream) {
    Stack out;
    if ((*parts.begin())->stq) {
        for (const Matrix* part : parts) { out.push_back(*part->stq); }
        return out;
    }
    int n       = 0;
    const int k = (*parts.begin())->words.k;
    for (const Matrix* part : parts) { n += part->words.n; }
    auto* rows = static_cast<__nv_bfloat16*>(
        workspace.alloc_bytes(std::size_t(n) * std::size_t(k) * 2).data);
    out.push_back(bf16_weight(rows, n, k));
    for (const Matrix* part : parts) {
        const Mxfp8& w = part->words;
        vk::decode_mxfp8(w.codes, w.code_row, w.scales, w.scale_row, w.n, w.k, rows, stream);
        rows += std::int64_t(w.n) * k;
    }
    return out;
}

void VisionTower::product(const Stack& stack, const __nv_bfloat16* x, int tokens, float* out,
                          WorkspaceArena& workspace, cudaStream_t stream) const {
    if (!is_stq(stack.front().qtype)) {
        linear(x, tokens, {stack.front(), ops::LinearPolicy::A16Only}, out, workspace, stream);
        return;
    }
    std::int64_t rows = 0;
    for (const Weight& w : stack) { rows += w.n; }
    std::vector<ops::detail::OrbitProduct> products;
    for (const Weight& w : stack) {
        ops::detail::OrbitProduct& product = products.emplace_back();
        product.weight                     = &w;
        product.out.f32                    = out;
        product.out.column_stride          = rows;
        out += w.n;
    }
    const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {stack.front().k, tokens});
    ops::detail::orbit_project(in, products, workspace, stream);
}

void VisionTower::attend(const __nv_bfloat16* rotated, int n, const std::int32_t* bounds,
                         int windows, __nv_bfloat16* out, WorkspaceArena& workspace,
                         cudaStream_t stream) const {
    const int h = int(config_.hidden_size);
    const Tensor q = qkv_part(rotated, 0, n, h), k = qkv_part(rotated, 1, n, h),
                 v = qkv_part(rotated, 2, n, h);
    Tensor o(out, DType::BF16, {kHeadDim, kHeads, n});
    const ops::AttentionHeadGeometry geometry{kHeadDim, kHeads, kHeads};
    if (bounds == nullptr || windows == 1) {
        ops::packed_softmax_attention(q, k, v, geometry, kAttnScale, n, o, stream);
        return;
    }
    const Tensor cu_seqlens(const_cast<std::int32_t*>(bounds), DType::I32, {windows + 1});
    ops::packed_softmax_attention(q, k, v, geometry, kAttnScale, cu_seqlens, workspace, o, stream);
}

void VisionTower::encode(const __nv_bfloat16* patches, int grid_h, int grid_w, int pool,
                         __nv_bfloat16* out, WorkspaceArena& workspace,
                         cudaStream_t stream) const {
    const int n = grid_h * grid_w;
    if (grid_h <= 0 || grid_w <= 0 || pool <= 0 || grid_h % (2 * pool) != 0 ||
        grid_w % (2 * pool) != 0 || std::uint32_t(n) > max_patches_) {
        throw std::invalid_argument("muse_glimmer vision: invalid group grid " +
                                    std::to_string(grid_h) + " x " + std::to_string(grid_w));
    }
    const int h = int(config_.hidden_size), inner = int(config_.intermediate_size);
    const int d = int(config_.head_dim());
    const int big = int(config_.projector_hidden_size), text = int(config_.text_hidden_size);
    const int cells = int(rows(grid_h, grid_w, pool));
    const int chunk = std::min(n, kChunkRows);
    const float eps = config_.layer_norm_eps;
    const WindowLayout layout =
        window_layout(grid_h, grid_w, int(config_.pos_emb_height), int(config_.pos_emb_width));
    auto scope      = workspace.scope();
    const auto bf16 = [&](std::size_t count) {
        return static_cast<__nv_bfloat16*>(workspace.alloc_bytes(count * 2).data);
    };
    const auto f32 = [&](std::size_t count) {
        return static_cast<float*>(workspace.alloc_bytes(count * 4).data);
    };
    auto* order = static_cast<std::int32_t*>(workspace.alloc_bytes(std::size_t(n) * 4).data);
    const int windows = int(layout.bounds.size()) - 1;
    auto* bounds      = static_cast<std::int32_t*>(
        workspace.alloc_bytes(layout.bounds.size() * sizeof(std::int32_t)).data);
    // Pageable sources: each call returns once its bytes are staged.
    CUDA_CHECK(cudaMemcpyAsync(order, layout.order.data(), std::size_t(n) * 4,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(bounds, layout.bounds.data(),
                               layout.bounds.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    float* residual  = f32(std::size_t(n) * h);
    __nv_bfloat16* x = bf16(std::size_t(n) * h);
    {
        auto embed_scope = workspace.scope();
        float* projected = f32(std::size_t(n) * h);
        linear(patches, n, patch_embedding_, projected, workspace, stream);
        vk::embed(projected, position_table_, order, grid_h, grid_w, int(config_.pos_emb_height),
                  int(config_.pos_emb_width), h, ln_pre_weight_, ln_pre_bias_, eps, residual,
                  stream);
    }
    const auto* inv_freq = static_cast<const float*>(inv_freq_.p);
    const bool streamed  = copy_stream_ != nullptr;
    if (streamed) { upload(0); }
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        if (streamed) {
            // The next block goes to the other slot while this one computes.
            if (i + 1 < layers_.size()) { upload(i + 1); }
            CUDA_CHECK(cudaStreamWaitEvent(stream, copied_[i % 2], 0));
        }
        {
            auto attention_scope = workspace.scope();
            vk::layer_norm(residual, layer.norm1_weight, layer.norm1_bias, n, h, eps, x, nullptr,
                           nullptr, stream);
            const Stack qkv = stack({&layer.query, &layer.key, &layer.value}, workspace, stream);
            __nv_bfloat16* rotated = bf16(std::size_t(n) * 3 * h);
            {
                auto product_scope = workspace.scope();
                float* products    = f32(std::size_t(chunk) * 3 * h);
                for (int at = 0; at < n; at += chunk) {
                    const int m = std::min(chunk, n - at);
                    product(qkv, x + std::int64_t(at) * h, m, products, workspace, stream);
                    vk::qkv_rope(products, layer.query_bias, layer.key_bias, layer.value_bias,
                                 order, at, m, grid_w, h, d, inv_freq,
                                 rotated + std::int64_t(at) * 3 * h, stream);
                }
            }
            __nv_bfloat16* attended = bf16(std::size_t(n) * h);
            attend(rotated, n, layer.full ? nullptr : bounds, windows, attended, workspace,
                   stream);
            const Stack output = stack({&layer.output}, workspace, stream);
            float* products    = f32(std::size_t(chunk) * h);
            for (int at = 0; at < n; at += chunk) {
                const int m = std::min(chunk, n - at);
                product(output, attended + std::int64_t(at) * h, m, products, workspace, stream);
                vk::residual(residual + std::int64_t(at) * h, products, layer.output_bias, m, h,
                             stream);
            }
        }
        {
            auto mlp_scope = workspace.scope();
            vk::layer_norm(residual, layer.norm2_weight, layer.norm2_bias, n, h, eps, x, nullptr,
                           nullptr, stream);
            const Stack fc2    = stack({&layer.fc2}, workspace, stream);
            float* up          = f32(std::size_t(chunk) * inner);
            __nv_bfloat16* mid = bf16(std::size_t(chunk) * inner);
            float* down        = f32(std::size_t(chunk) * h);
            for (int at = 0; at < n; at += chunk) {
                const int m = std::min(chunk, n - at);
                linear(x + std::int64_t(at) * h, m, layer.fc1, up, workspace, stream);
                vk::gelu(up, layer.fc1_bias, m, inner, mid, stream);
                product(fc2, mid, m, down, workspace, stream);
                vk::residual(residual + std::int64_t(at) * h, down, layer.fc2_bias, m, h, stream);
            }
        }
        if (streamed) { CUDA_CHECK(cudaEventRecord(used_[i % 2], stream)); }
    }
    // Back to raster order through the post-norm, then the pooled 2 x 2 cells, the adapter and the
    // projection with its weightless norm.
    float* raster = f32(std::size_t(n) * h);
    vk::layer_norm(residual, ln_post_weight_, ln_post_bias_, n, h, eps, nullptr, raster, order,
                   stream);
    __nv_bfloat16* merged = bf16(std::size_t(cells) * 4 * h);
    vk::merge(raster, grid_h, grid_w, pool, h, merged, stream);
    float* wide        = f32(std::size_t(cells) * std::max(big, text));
    __nv_bfloat16* act = bf16(std::size_t(cells) * big);
    linear(merged, cells, adapter_fc1_, wide, workspace, stream);
    vk::gelu(wide, nullptr, cells, big, act, stream);
    linear(act, cells, adapter_fc2_, wide, workspace, stream);
    vk::gelu(wide, nullptr, cells, big, act, stream);
    linear(act, cells, projection_, wide, workspace, stream);
    kernels::rms_norm(wide, nullptr, text, cells, text_eps_, out, nullptr, stream);
}

} // namespace ninfer::models::muse_glimmer
