#include "models/dexter/executor.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "ninfer/ops/gated_delta_net.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::dexter {
namespace {

namespace g = geometry;
namespace k = kernels;
using Half  = __nv_bfloat16;

constexpr int kGdnLayers           = g::kLayers - g::kLayers / 4;
constexpr int kAttentionLayers     = g::kLayers / 4;
constexpr int kKvWidth             = g::kKvHeads * g::kHeadDim;
constexpr int kHistoryRows         = g::kConvTaps - 1;
constexpr std::size_t kStateFloats = std::size_t(g::kGdnDim) * g::kGdnDim * g::kGdnHeads;
// The answer is read from a prefix's last tokens, so an INT8 model's mixers read and write these
// many of them as fine codes (kernels::Int8Rows). Fine codes in the MLPs would not bring the
// answers closer to FP32.
constexpr int kFineTokens = 64;
constexpr int kFineRows   = 2 * k::kTile; // the tiles that hold them

template <class T, class Allocator>
T* take(Allocator& from, std::size_t count) {
    return static_cast<T*>(from.alloc_bytes(count * sizeof(T)).data);
}

// Rows a tower's matrix multiplies, in the matrices' kind; INT8 ones are fine from `fine_first` on.
template <class Allocator>
k::Rows take_rows(Allocator& from, std::size_t count, int width, bool int8, int fine_first = -1) {
    k::Rows rows;
    if (int8) {
        if (fine_first >= 0) {
            rows.int8.fine       = take<std::int8_t>(from, std::size_t(kFineRows) * width);
            rows.int8.fine_from  = fine_first / k::kTile * k::kTile;
            rows.int8.fine_first = fine_first;
        }
        rows.int8.code  = take<std::int8_t>(from, count * width);
        rows.int8.scale = take<float>(from, count * (width / k::kGroup));
    } else {
        rows.bf16 = take<Half>(from, count * width);
    }
    return rows;
}

// The transient buffers, each described once for the real arena and for its dry run.
struct VisionBuffers {
    uchar4 *resized, *crop;
    Half *patches, *merged, *merged_up;
    k::Rows normed, qkv, attended, up;
    float *residual, *embeddings;

    template <class A>
    VisionBuffers(A& a, int rows, int crop_side, int render_side, bool int8) {
        const std::size_t n = std::size_t(rows), d = g::kVisionDim;
        resized  = take<uchar4>(a, std::size_t(render_side) * crop_side);
        crop     = take<uchar4>(a, std::size_t(render_side) * render_side);
        patches  = take<Half>(a, n * g::kPatchValues);
        normed   = take_rows(a, n, g::kVisionDim, int8);
        qkv      = take_rows(a, n, 3 * g::kVisionDim, int8);
        attended = take_rows(a, n, g::kVisionDim, int8);
        up       = take_rows(a, n, g::kVisionWidth, int8);
        // The last block has read them.
        merged     = int8 ? reinterpret_cast<Half*>(qkv.int8.code) : qkv.bf16;
        merged_up  = take<Half>(a, n / 4 * g::kMerged);
        residual   = take<float>(a, n * d);
        embeddings = take<float>(a, n / 4 * g::kHidden);
    }
};

struct TextBuffers {
    Half *mixed, *q, *k, *v, *recurrent;
    Half *query, *gate, *narrow_key, *narrow_value; // of a causal attention
    k::CodedHeads coded_query;
    float* attention_parts;
    k::Rows normed, mlp_normed; // one memory, the second without fine codes
    float* squares;             // what the products that end in a norm share
    k::Rows product, up;        // `product`: what a mixer's output matrix reads
    float *g_gate, *beta;
    float* last_states;

    template <class A>
    TextBuffers(A& a, int rows, int live, int tokens, bool int8) { // `live` rows, the prefix's last
        const std::size_t n = std::size_t(rows);
        const int fine      = std::max(0, live - kFineTokens);
        normed              = take_rows(a, n, g::kHidden, int8, fine);
        mlp_normed          = {normed.bf16, {normed.int8.code, normed.int8.scale}};
        squares             = int8 ? take<float>(a, n * (g::kHidden / k::kGroup)) : nullptr;
        mixed               = take<Half>(a, n * kernels::kGdnWidth);
        q                   = take<Half>(a, n * g::kGdnInner);
        k                   = take<Half>(a, n * g::kGdnInner);
        v                   = take<Half>(a, n * g::kGdnInner);
        recurrent           = take<Half>(a, n * g::kGdnInner);
        product             = take_rows(a, n, g::kGdnInner, int8, fine);
        up                  = take_rows(a, n, g::kWidth, int8);
        g_gate              = take<float>(a, n * g::kGdnHeads);
        beta                = take<float>(a, n * g::kGdnHeads);
        last_states         = take<float>(a, kStateFloats);
        // The two kinds of layers take turns.
        query                = q;
        gate                 = k;
        narrow_key           = v;
        narrow_value         = v + n * kKvWidth;
        const std::size_t to = n * g::kGdnInner;
        coded_query          = {reinterpret_cast<std::int8_t*>(recurrent),
                                reinterpret_cast<float*>(reinterpret_cast<std::int8_t*>(recurrent) + to),
                                rows};
        attention_parts = int8 ? take<float>(a, k::attention_part_floats(tokens, rows)) : nullptr;
    }
};

struct HeadBuffers {
    float *hidden, *rows, *split, *action, *pointer_query, *results;

    template <class A>
    HeadBuffers(A& a, int tokens, int images) {
        hidden        = take<float>(a, std::size_t(tokens) * g::kHidden);
        rows          = take<float>(a, std::size_t(tokens) * g::kHidden);
        split         = take<float>(a, k::pointer_split_floats());
        action        = take<float>(a, g::kActionTokens * g::kHidden);
        pointer_query = take<float>(a, g::kPointerDim);
        results       = take<float>(a, std::size_t(images) + g::kGestures + g::kStatuses);
    }
};

constexpr int kMadeTiles = 1024; // of the shortest tile: 32768 tokens

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// What a step sends to the device, packed into one copy.
struct UploadBuffers {
    std::uint32_t* plan;
    int3* positions;
    float* states;
    float2* image_xy;
    int* image_rows;
    Half* text;

    template <class A>
    UploadBuffers(A& a, int rows, int images, int states_count, int text_rows) {
        plan       = take<std::uint32_t>(a, std::size_t(rows));
        positions  = take<int3>(a, std::size_t(rows));
        states     = take<float>(a, std::size_t(states_count) * g::kStateDim);
        image_xy   = take<float2>(a, std::size_t(images));
        image_rows = take<int>(a, std::size_t(images));
        text       = take<Half>(a, std::size_t(text_rows) * g::kHidden);
    }
};

// A bump allocator over host memory, for the host side of UploadBuffers.
struct HostRegion {
    std::byte* base;
    std::size_t used = 0;

    DeviceSpan alloc_bytes(std::size_t bytes) {
        const std::size_t at = used;
        used                 = aligned(used + bytes);
        return {base + at, bytes};
    }
};

// The cursor history as the model reads it: [0, 1] to [-1, 1], positions in standard units of
// screen pixels, in float32 throughout.
void state_features(std::span<const CursorState> states, int width, int height,
                    const PolicyConfig& policy, float* out) {
    const float size[2] = {float(width), float(height)};
    for (const auto& state : states) {
        for (int i = 0; i < g::kStateDim; ++i) {
            float value = 2.0f * state[std::size_t(i)];
            value       = value - 1.0f;
            if (i < 2) {
                value = value + 1.0f;
                value = value * 0.5f;
                value = value * size[i];
                value = value - policy.pixel_mean[std::size_t(i)];
                value = value / policy.pixel_scale;
            }
            *out++ = value;
        }
    }
}

} // namespace

void SessionCache::clear() {
    tokens_.clear();
    screen_key_ = {};
    fovea_key_  = {};
    for (auto& snapshot : snapshot_) { snapshot.tokens = 0; }
}

struct Executor::Plan {
    int start  = 0; // the first token to run
    int tokens = 0; // the prefix's
    int rows   = 0; // of the pass: the tokens from `start` on, rounded up to whole tiles

    // Tokens after which the recurrent states are kept, ascending, each in its own slot.
    struct Stop {
        int tokens = 0;
        int slot   = 0;
    };

    std::vector<Stop> stops;
    int resume = -1; // the snapshot the pass starts from
};

Executor::Executor(const Model& model, DeviceContext& device)
    : model_(model), device_(device), done_(device) {
    const auto& text = model.config().text;
    // The pairs take turns over the axes until an axis has as many as its section.
    for (int i = 0; i < g::kRotaryDim / 2; ++i) {
        const float exponent = float(2 * i) / float(g::kRotaryDim);
        rotary_.frequency[i] = 1.0f / std::pow(text.rope_theta, exponent);
        rotary_.axis[i]      = 0;
        for (int axis = 1; axis < 3; ++axis) {
            if (i % 3 == axis && i < 3 * text.mrope_section[std::size_t(axis)]) {
                rotary_.axis[i] = axis;
            }
        }
    }
    constants_ =
        std::make_unique<DeviceArena>(3 * 256 * sizeof(Half) + kStateFloats * sizeof(float) +
                                      kMadeTiles * sizeof(unsigned) + 2048);
    auto* const levels = take<Half>(*constants_, 3 * 256);
    auto* const zeros  = take<float>(*constants_, kStateFloats);
    made_              = take<unsigned>(*constants_, kMadeTiles);
    std::array<Half, 3 * 256> values;
    const auto& vision = model.config().vision;
    for (int c = 0; c < 3; ++c) {
        for (int level = 0; level < 256; ++level) {
            const float unit  = float(level) / 255.0f;
            const float value = (unit - vision.mean[std::size_t(c)]) / vision.std[std::size_t(c)];
            values[std::size_t(c * 256 + level)] = __float2bfloat16(value);
        }
    }
    CUDA_CHECK(cudaMemcpy(levels, values.data(), sizeof(values), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(zeros, 0, kStateFloats * sizeof(float)));
    CUDA_CHECK(cudaMemset(made_, 0, kMadeTiles * sizeof(unsigned)));
    pixel_values_ = levels;
    zero_states_  = zeros;
}

Executor::~Executor() = default;

std::size_t Executor::workspace_bytes() const noexcept {
    return workspace_ ? workspace_->capacity() : 0;
}

std::shared_ptr<const Capture> Executor::capture(int width, int height) {
    for (const auto& known : captures_) {
        if (known->width() == width && known->height() == height) { return known; }
    }
    captures_.push_back(std::make_shared<Capture>(
        model_.config(), model_.weights().position_embedding, width, height, device_));
    return captures_.back();
}

std::vector<int> Executor::encode_instruction(const std::string& text, int width,
                                              int height) const {
    return model_.tokenizer().encode("Device: pc. Screen: " + std::to_string(width) + "x" +
                                     std::to_string(height) + ". Task: " + text + "\n");
}

// Makes room for a prefix of `tokens` tokens, in the session and in the workspace.
void Executor::reserve(SessionCache& s, int tokens) {
    const Capture& capture = s.capture();
    const int images       = capture.screen().tokens() + capture.fovea().tokens();
    const int rows         = k::tiled(tokens) + k::kTile; // a pass may start between tiles
    if (rows > kMadeTiles * k::kShortestTile) {
        throw std::invalid_argument("dexter: the instruction is too long");
    }
    if (rows > s.capacity_) {
        // The first session of a size gets room for the longest instruction the release plans
        // for; a longer one grows it.
        const int others = tokens - int(model_.config().policy.max_prompt_tokens);
        const int wanted =
            std::max(rows, others + 2 * int(model_.config().policy.max_prompt_tokens));
        const int capacity = (wanted + k::kKeyTile - 1) / k::kKeyTile * k::kKeyTile;
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        s.clear();
        s.memory_.reset();
        const auto lay_out = [&](auto& a) {
            for (k::Rows* const cache : {&s.key_, &s.value_}) {
                const std::size_t rows = std::size_t(kAttentionLayers) * capacity;
                if (model_.weights().int8) {
                    cache->int8.code  = take<std::int8_t>(a, rows * kKvWidth);
                    cache->int8.scale = take<float>(a, rows * g::kKvHeads);
                } else {
                    cache->bf16 = take<Half>(a, rows * kKvWidth);
                }
            }
            s.screen_       = take<float>(a, std::size_t(capture.screen().tokens()) * g::kHidden);
            s.fovea_        = take<float>(a, std::size_t(capture.fovea().tokens()) * g::kHidden);
            s.pointer_key_  = take<float>(a, std::size_t(images) * g::kPointerDim);
            s.prompt_query_ = take<float>(a, std::size_t(capacity) * g::kPointerDim);
            for (auto& snapshot : s.snapshot_) {
                snapshot.states = take<float>(a, kGdnLayers * kStateFloats);
                snapshot.history =
                    take<Half>(a, std::size_t(kGdnLayers) * kHistoryRows * k::kGdnWidth);
            }
        };
        WorkspaceLayoutBuilder dry;
        lay_out(dry);
        s.memory_ = std::make_unique<DeviceArena>(dry.peak_bytes());
        lay_out(*s.memory_);
        if (model_.weights().int8) { // finite past the last token, as the attention reads them
            for (const k::Rows& cache : {s.key_, s.value_}) {
                CUDA_CHECK(cudaMemsetAsync(cache.int8.scale, 0,
                                           std::size_t(kAttentionLayers) * capacity * g::kKvHeads *
                                               sizeof(float),
                                           device_.stream));
            }
        }
        s.capacity_ = capacity;
    }

    WorkspaceLayoutBuilder dry;
    const auto& policy = model_.config().policy;
    {
        const auto scope = dry.scope();
        (void)VisionBuffers(
            dry, (capture.fovea_begin() + k::tiled(capture.fovea_patches()) + 255) / 256 * 256,
            int(policy.fovea_crop), int(policy.fovea_render), model_.weights().int8);
    }
    {
        const auto scope = dry.scope();
        const int count  = s.capacity_;
        (void)UploadBuffers(dry, count, images, int(policy.history), count);
        (void)take<float>(dry, std::size_t(count) * g::kHidden);
        (void)take<float2>(dry, std::size_t(count) * g::kRotaryDim / 2);
        {
            const auto layers = dry.scope();
            (void)TextBuffers(dry, count, count, count, model_.weights().int8);
            (void)dry.alloc_bytes(ops::gated_delta_net_workspace_capacity_bytes(
                g::kGdnHeads, g::kGdnHeads, true, 1, count));
        }
        (void)HeadBuffers(dry, count, images);
    }
    const std::size_t upload =
        aligned(std::size_t(s.capacity_) *
                (sizeof(std::uint32_t) + sizeof(int3) + g::kHidden * sizeof(Half))) +
        std::size_t(images) * (sizeof(float2) + sizeof(int)) +
        policy.history * g::kStateDim * sizeof(float) + 8 * 256;
    const std::size_t results = (std::size_t(images) + g::kGestures + g::kStatuses) * sizeof(float);
    if (!workspace_ || workspace_->capacity() < dry.peak_bytes() + 4096) {
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        workspace_.reset();
        workspace_ = std::make_unique<DeviceArena>(dry.peak_bytes() + 4096);
    }
    if (!upload_ || upload_->size() < upload) {
        upload_ = std::make_unique<PinnedHostBuffer>(upload);
    }
    if (!results_ || results_->size() < results) {
        results_ = std::make_unique<PinnedHostBuffer>(results);
    }
}

// Runs the vision tower over the images that changed and keeps their embeddings in the session.
void Executor::encode_images(SessionCache& s, const HistoryWindow& window, const FoveaBox& box,
                             bool screen, bool fovea) {
    const Capture& capture = s.capture();
    const auto& policy     = model_.config().policy;
    const auto& w          = model_.weights();
    const cudaStream_t on  = device_.stream;
    const int first        = screen ? capture.screen_patches() : 0;
    const int second       = fovea ? capture.fovea_patches() : 0;
    const int second_begin = screen ? capture.fovea_begin() : 0;
    const int rows         = fovea ? second_begin + k::tiled(second) : k::tiled(first);
    // The tables hold the screen's rows first.
    const int offset             = screen ? 0 : capture.fovea_begin();
    const float* const positions = capture.positions() + std::size_t(offset) * g::kVisionDim;
    const float2* const rotation = capture.rotation() + std::size_t(offset) * 32;

    const auto scope = workspace_->scope();
    VisionBuffers b(*workspace_, (rows + 255) / 256 * 256, int(policy.fovea_crop),
                    int(policy.fovea_render), w.int8);
    window.newest->wait(on);
    if (screen) {
        window.earlier->wait(on);
        k::patchify(window.earlier->screen(), window.newest->screen(), capture.screen().rows,
                    capture.screen().cols, pixel_values_, b.patches, on);
    }
    if (fovea) {
        k::resize(window.newest->pixels(), capture.width(), capture.height(), box.x0, box.y0,
                  capture.crop(), capture.crop(), b.resized, b.crop, on);
        k::patchify(b.crop, b.crop, capture.fovea().rows, capture.fovea().cols, pixel_values_,
                    b.patches + std::size_t(second_begin) * g::kPatchValues, on);
    }
    // The rows between the images and past the last are zero patches: finite, and read by none.
    const auto clear = [&](int begin, int end) {
        if (end > begin) {
            CUDA_CHECK(cudaMemsetAsync(b.patches + std::size_t(begin) * g::kPatchValues, 0,
                                       std::size_t(end - begin) * g::kPatchValues * sizeof(Half),
                                       on));
        }
    };
    if (screen) { clear(first, k::tiled(first)); }
    if (fovea) { clear(second_begin + second, rows); }

    k::embed_patches(b.patches, w.patch_embedding.weight.bf16, w.patch_embedding.bias, positions,
                     b.residual, rows, on);
    constexpr int d = g::kVisionDim;
    for (const auto& block : w.blocks) {
        k::vision_norm(b.residual, block.norm1.weight, block.norm1.bias, b.normed, rows, on);
        k::vision_qkv(b.normed, block.qkv.weight, block.qkv.bias, rotation, b.qkv, rows, on);
        if (screen && fovea) {
            k::vision_attention(b.qkv, first, second_begin, second, b.attended, rows, on);
        } else {
            k::vision_attention(b.qkv, screen ? first : second, 0, 0, b.attended, rows, on);
        }
        add_product(b.attended, block.output.weight, block.output.bias, b.residual, d, d, rows);
        k::vision_norm(b.residual, block.norm2.weight, block.norm2.bias, b.normed, rows, on);
        k::vision_mlp_up(b.normed, block.up.weight, block.up.bias, block.down_balance, b.up, rows,
                         on);
        add_product(b.up, block.down.weight, block.down.bias, b.residual, d, g::kVisionWidth, rows);
    }
    k::vision_norm(b.residual, w.merger_norm.weight, w.merger_norm.bias, {b.merged, {}}, rows, on);
    k::merger_up(b.merged, w.merger_up.weight.bf16, w.merger_up.bias, b.merged_up, rows / 4, on);
    k::merger_down(b.merged_up, w.merger_down.weight.bf16, w.merger_down.bias, b.embeddings,
                   rows / 4, on);
    const auto keep = [&](float* to, int begin, int patches) {
        CUDA_CHECK(cudaMemcpyAsync(to, b.embeddings + std::size_t(begin / 4) * g::kHidden,
                                   std::size_t(patches / 4) * g::kHidden * sizeof(float),
                                   cudaMemcpyDeviceToDevice, on));
    };
    if (screen) { keep(s.screen_, 0, first); }
    if (fovea) { keep(s.fovea_, second_begin, second); }
}

void Executor::add_product(const k::Rows& x, const Matrix& weight, const float* bias,
                           float* residual, int outputs, int inputs, int rows) {
    if (weight.bf16 == nullptr || !products_.add(x.bf16, weight.bf16, bias, residual, outputs,
                                                 inputs, rows, device_.stream)) {
        k::add_product(x, weight, bias, residual, outputs, inputs, rows, device_.stream);
    }
}

void Executor::run_layers(SessionCache& s, const Plan& plan, float* residual,
                          const float2* rotation) {
    const auto& config    = model_.config().text;
    const cudaStream_t on = device_.stream;
    const int rows        = plan.rows;
    const float eps       = config.rms_norm_eps;
    const auto scope      = workspace_->scope();
    TextBuffers b(*workspace_, rows, plan.tokens - plan.start, plan.start + rows,
                  model_.weights().int8);
    const float scale = 1.0f / std::sqrt(float(g::kGdnDim));
    int gdn = 0, attention = 0;
    k::text_norm(residual, model_.weights().layers[0].input_norm, eps, b.normed, rows, on);
    // Adds a product to the residual; `to` receives its norm by `norm`, if any follows.
    const auto add_and_norm = [&](const k::Rows& x, const Matrix& weight, int inputs,
                                  const float* norm, k::Rows& to) {
        if (norm != nullptr && weight.bf16 == nullptr) {
            k::add_product_norm(x, weight, residual, inputs, norm, eps, b.squares, made_, to, rows,
                                on);
            return;
        }
        add_product(x, weight, nullptr, residual, g::kHidden, inputs, rows);
        if (norm != nullptr) { k::text_norm(residual, norm, eps, to, rows, on); }
    };
    for (int i = 0; i < g::kLayers; ++i) {
        const LayerWeights& w = model_.weights().layers[std::size_t(i)];
        if (config.full_attention[std::size_t(i)]) {
            const std::size_t layer = std::size_t(attention++) * s.capacity_;
            if (b.product.bf16 != nullptr) {
                Half* const keys     = s.key_.bf16 + layer * kKvWidth;
                Half* const values   = s.value_.bf16 + layer * kKvWidth;
                const std::size_t at = std::size_t(plan.start) * kKvWidth;
                k::attention_input(b.normed, w.attention_input, b.query, b.gate, keys + at,
                                   values + at, rows, on);
                k::attention_rotate(b.query, keys + at, w.query_norm, w.key_norm, eps, rotation,
                                    rows, on);
                k::causal_attention(b.query, keys, values, b.gate, b.product.bf16, plan.start, rows,
                                    on);
            } else {
                // A layer's heads from token `start` on.
                const auto cached = [&](const k::Rows& cache, int start) {
                    return k::CodedHeads{cache.int8.code + (layer + std::size_t(start)) * kKvWidth,
                                         cache.int8.scale + layer * g::kKvHeads + start,
                                         s.capacity_};
                };
                k::attention_input(b.normed, w.attention_input, b.query, b.gate, b.narrow_key,
                                   b.narrow_value, rows, on);
                k::attention_encode(b.query, b.narrow_key, b.narrow_value, w.query_norm, w.key_norm,
                                    eps, rotation, b.coded_query, cached(s.key_, plan.start),
                                    cached(s.value_, plan.start), rows, on);
                k::causal_attention(b.coded_query, cached(s.key_, 0), cached(s.value_, 0), b.gate,
                                    w.output_balance, b.product.int8, plan.start, rows,
                                    b.attention_parts, on);
            }
            add_and_norm(b.product, w.attention_output, g::kGdnInner, w.mlp_norm, b.mlp_normed);
        } else {
            const std::size_t state   = std::size_t(gdn) * kStateFloats;
            const std::size_t history = std::size_t(gdn) * kHistoryRows * k::kGdnWidth;
            ++gdn;
            const auto* resumed =
                plan.resume < 0 ? nullptr : &s.snapshot_[std::size_t(plan.resume)];
            if (w.gdn_input.bf16 == nullptr) {
                k::gdn_input(b.normed, w.gdn_input, w.a_log, w.dt_bias, b.mixed, b.g_gate, b.beta,
                             rows, on);
            } else {
                if (!products_.multiply(b.normed.bf16, w.gdn_input.bf16, b.mixed, k::kGdnWidth,
                                        g::kHidden, rows, on)) {
                    k::gdn_input(b.normed, w.gdn_input, b.mixed, rows, on);
                }
                k::gdn_gates(b.mixed, w.a_log, w.dt_bias, b.g_gate, b.beta, rows, on);
            }
            k::gdn_convolution(b.mixed, resumed ? resumed->history + history : nullptr,
                               w.convolution, b.q, b.k, b.v, rows, on);
            const auto states = [](const float* at) {
                return Tensor(const_cast<float*>(at), DType::FP32,
                              {g::kGdnDim, g::kGdnDim, g::kGdnHeads});
            };
            const auto heads = [&](Half* base) {
                return Tensor(base, DType::BF16, {g::kGdnDim, g::kGdnHeads, rows});
            };
            const auto gates = [&](float* base) {
                return Tensor(base, DType::FP32, {g::kGdnHeads, rows});
            };
            std::vector<ops::GatedDeltaNetStop> stops;
            for (const auto& stop : plan.stops) {
                auto& snapshot = s.snapshot_[std::size_t(stop.slot)];
                const int end  = stop.tokens - plan.start;
                stops.push_back({end, states(snapshot.states + state)});
                CUDA_CHECK(cudaMemcpyAsync(snapshot.history + history,
                                           b.mixed + std::size_t(end - kHistoryRows) * k::kGdnWidth,
                                           std::size_t(kHistoryRows) * k::kGdnWidth * sizeof(Half),
                                           cudaMemcpyDeviceToDevice, on));
            }
            const Tensor in = states(resumed ? resumed->states + state : zero_states_);
            Tensor last = states(b.last_states), recurrent = heads(b.recurrent);
            ops::gated_delta_net(heads(b.q), heads(b.k), heads(b.v), gates(b.g_gate), gates(b.beta),
                                 scale, true, *workspace_, in, stops, last, recurrent, on);
            k::gdn_output(b.recurrent, b.mixed, w.gdn_norm, eps, w.output_balance, b.product, rows,
                          on);
            add_and_norm(b.product, w.gdn_output, g::kGdnInner, w.mlp_norm, b.mlp_normed);
        }
        k::swiglu_up(b.mlp_normed, w.gate_up, b.up, rows, on);
        add_and_norm(b.up, w.down, g::kWidth,
                     i + 1 < g::kLayers ? model_.weights().layers[std::size_t(i) + 1].input_norm
                                        : nullptr,
                     b.normed);
    }
}

StepReadout Executor::step(SessionCache& s, const HistoryWindow& window,
                           std::span<const int> prompt, bool reuse, StepStats* stats) {
    const Capture& capture = s.capture();
    const auto& config     = model_.config();
    const auto& policy     = config.policy;
    const auto& w          = model_.weights();
    const cudaStream_t on  = device_.stream;

    // The prefix.
    const CursorState& cursor = window.states.back();
    const FoveaBox box =
        fovea_box(cursor[0], cursor[1], capture.width(), capture.height(), int(policy.fovea_crop));
    std::vector<std::array<float, 2>> cursors;
    for (const auto& state : window.states) { cursors.push_back({state[0], state[1]}); }
    const auto seconds = row_seconds(window.times);
    std::vector<std::vector<int>> stamps(window.states.size());
    for (std::size_t row = 0; row < stamps.size(); ++row) {
        if (has_timestamp(int(row), int(stamps.size()), int(policy.action_offset),
                          int(policy.chunk_size))) {
            stamps[row] = model_.tokenizer().encode(timestamp_text(seconds[row]));
        }
    }
    const std::vector<std::span<const int>> timestamps(stamps.begin(), stamps.end());
    Layout layout    = build_layout({.prompt       = prompt,
                                     .screen       = capture.screen(),
                                     .fovea        = capture.fovea(),
                                     .fovea_box    = box,
                                     .cursors      = cursors,
                                     .timestamps   = timestamps,
                                     .vision_start = config.text.vision_start,
                                     .vision_end   = config.text.vision_end,
                                     .head_tokens  = g::kHeadTokens});
    const int tokens = int(layout.tokens.size()), images = int(layout.patches.size());
    reserve(s, tokens);
    if (!reuse) { s.clear(); }

    // What the last step leaves valid.
    const std::array<std::uint64_t, 2> screen_key = {window.earlier->id(), window.newest->id()};
    const SessionCache::FoveaKey fovea_key        = {window.newest->id(), box.x0, box.y0};
    const bool new_screen = s.screen_key_ != screen_key, new_fovea = s.fovea_key_ != fovea_key;
    int common = int(std::mismatch(s.tokens_.begin(), s.tokens_.end(), layout.tokens.begin(),
                                   layout.tokens.end())
                         .second -
                     layout.tokens.begin());
    if (new_screen) { common = std::min(common, layout.screen_begin); }
    if (new_fovea) { common = std::min(common, layout.fovea_begin); }
    Plan plan;
    plan.tokens = tokens;
    // A snapshot serves the passes that run every token before it as this one does. The pointer's
    // queries come from the whole prompt.
    const int last_snapshot =
        common < layout.prompt_tokens ? 0 : std::min(common, tokens - kFineTokens);
    for (int slot = 0; slot < int(s.snapshot_.size()); ++slot) {
        auto& snapshot = s.snapshot_[std::size_t(slot)];
        if (snapshot.tokens > last_snapshot) { snapshot.tokens = 0; }
        if (snapshot.tokens > plan.start) {
            plan.start  = snapshot.tokens;
            plan.resume = slot;
        }
    }
    plan.rows = k::tiled(tokens - plan.start);
    // The prompt stays. A still screen makes the next step likely to share its tokens, a still
    // cursor the fovea's too; only then are their states worth keeping.
    const bool still = reuse && (!new_screen || screen_key[0] == screen_key[1]);
    const int chunk  = ops::gated_delta_net_chunk(g::kGdnHeads, k::kTile, s.capacity_);
    const auto keep  = [&](int slot, int end, bool wanted) {
        const int at = end / chunk * chunk;
        if (wanted && at > plan.start && at <= tokens - kFineTokens &&
            (plan.stops.empty() || plan.stops.back().tokens < at)) {
            plan.stops.push_back({at, slot});
        }
    };
    keep(0, layout.prompt_tokens, reuse);
    keep(1, layout.screen_begin + capture.screen().tokens(), still);
    keep(2, layout.fovea_begin + capture.fovea().tokens(), still && !new_fovea);
    for (const auto& stop : plan.stops) { s.snapshot_[std::size_t(stop.slot)].tokens = 0; }
    s.tokens_.clear(); // until this step is complete

    if (new_screen || new_fovea) {
        if (new_screen) { s.screen_key_ = {}; }
        if (new_fovea) { s.fovea_key_ = {}; }
        encode_images(s, window, box, new_screen, new_fovea);
    }

    // The inputs of the tokens to run.
    const int rows = plan.rows;
    const int first_image =
        int(std::ranges::lower_bound(layout.patches, plan.start, {}, &ImagePatch::token) -
            layout.patches.begin());
    int text_rows = 0;
    for (int i = plan.start; i < tokens; ++i) {
        text_rows += layout.tokens[std::size_t(i)].kind == TokenKind::Text;
    }
    const auto scope = workspace_->scope();
    HostRegion host{static_cast<std::byte*>(upload_->data())};
    const UploadBuffers from(host, rows, images, int(window.states.size()), text_rows);
    auto* const staged = static_cast<std::byte*>(workspace_->alloc_bytes(host.used).data);
    HostRegion there{staged};
    const UploadBuffers to(there, rows, images, int(window.states.size()), text_rows);
    int next_text = 0;
    for (int i = 0; i < rows; ++i) {
        if (plan.start + i >= tokens) {
            from.plan[i]      = k::embed_plan(k::EmbedSource::Zero, 0);
            from.positions[i] = {0, 0, 0};
            continue;
        }
        const auto& slot  = layout.tokens[std::size_t(plan.start + i)];
        from.positions[i] = {slot.position[0], slot.position[1], slot.position[2]};
        switch (slot.kind) {
        case TokenKind::Text:
            std::memcpy(from.text + std::size_t(next_text) * g::kHidden,
                        w.token_embedding + std::size_t(slot.index) * g::kHidden,
                        g::kHidden * sizeof(Half));
            from.plan[i] = k::embed_plan(k::EmbedSource::Text, next_text++);
            break;
        case TokenKind::Screen:
            from.plan[i] = k::embed_plan(k::EmbedSource::Screen, slot.index);
            break;
        case TokenKind::Fovea:
            from.plan[i] = k::embed_plan(k::EmbedSource::Fovea, slot.index);
            break;
        case TokenKind::State:
            from.plan[i] = k::embed_plan(k::EmbedSource::State, slot.index);
            break;
        case TokenKind::Head:
            from.plan[i] = k::embed_plan(k::EmbedSource::Head, slot.index);
            break;
        }
    }
    state_features(window.states, capture.width(), capture.height(), policy, from.states);
    for (int i = 0; i < images; ++i) {
        const auto& patch  = layout.patches[std::size_t(i)];
        from.image_xy[i]   = {patch.x, patch.y};
        from.image_rows[i] = patch.token - plan.start;
    }
    CUDA_CHECK(cudaMemcpyAsync(staged, upload_->data(), host.used, cudaMemcpyHostToDevice, on));

    auto* const residual = take<float>(*workspace_, std::size_t(rows) * g::kHidden);
    auto* const rotation = take<float2>(*workspace_, std::size_t(rows) * g::kRotaryDim / 2);
    k::embed_tokens(to.plan,
                    {.text         = to.text,
                     .screen       = s.screen_,
                     .fovea        = s.fovea_,
                     .states       = to.states,
                     .state_weight = w.state_projection.weight,
                     .state_bias   = w.state_projection.bias,
                     .head_tokens  = w.head_tokens},
                    residual, rows, on);
    k::rotary_table(to.positions, rotary_, rotation, rows, on);
    run_layers(s, plan, residual, rotation);

    // The heads: the pointer scores every image token against the action tokens and the prompt.
    HeadBuffers h(*workspace_, rows, images);
    const int live = tokens - plan.start;
    k::final_norm(residual, w.final_norm, config.text.rms_norm_eps, h.hidden, live, on);
    const int fresh_images = images - first_image;
    float* const keys      = s.pointer_key_ + std::size_t(first_image) * g::kPointerDim;
    k::plain_norm(h.hidden, to.image_rows + first_image, g::kHidden, h.rows, fresh_images, on);
    k::pointer_product(h.rows, w.pointer_key.weight, keys, fresh_images, h.split, on);
    k::finish_keys(keys, to.image_xy + first_image, w.pointer_key_position, w.pointer_key.bias,
                   fresh_images, on);
    if (plan.start == 0) {
        k::plain_norm(h.hidden, nullptr, g::kHidden, h.rows, layout.prompt_tokens, on);
        k::pointer_product(h.rows, w.pointer_prompt_query.weight, s.prompt_query_,
                           layout.prompt_tokens, h.split, on);
        k::add_bias(s.prompt_query_, w.pointer_prompt_query.bias, layout.prompt_tokens, on);
    }
    const float* const status = h.hidden + std::size_t(live - g::kHeadTokens) * g::kHidden;
    const float* const action = status + g::kStatusTokens * g::kHidden;
    float* const gesture      = h.results + images;
    k::plain_norm(action, nullptr, g::kActionTokens * g::kHidden, h.action, 1, on);
    k::project_vector(h.action, w.pointer_query.weight, w.pointer_query.bias, h.pointer_query,
                      g::kPointerDim, g::kActionTokens * g::kHidden, on);
    k::project_vector(action, w.gesture.weight, w.gesture.bias, gesture, g::kGestures,
                      g::kActionTokens * g::kHidden, on);
    k::project_vector(status, w.status.weight, w.status.bias, gesture + g::kGestures, g::kStatuses,
                      g::kStatusTokens * g::kHidden, on);
    k::pointer_scores(h.pointer_query, s.prompt_query_, layout.prompt_tokens, s.pointer_key_,
                      h.results, images, on);
    const std::size_t count = std::size_t(images) + g::kGestures + g::kStatuses;
    CUDA_CHECK(cudaMemcpyAsync(results_->data(), h.results, count * sizeof(float),
                               cudaMemcpyDeviceToHost, on));
    done_.record(on);
    done_.synchronize();

    const std::span<const float> results(static_cast<const float*>(results_->data()), count);
    if (!std::ranges::all_of(results, [](float x) { return std::isfinite(x); })) {
        s.clear();
        throw std::runtime_error("the model returned a value that is not finite");
    }
    HeadOutputs heads;
    heads.scores = results.first(std::size_t(images));
    std::ranges::copy(results.subspan(std::size_t(images), g::kGestures), heads.gesture.begin());
    std::ranges::copy(results.last(g::kStatuses), heads.status.begin());
    s.screen_key_ = screen_key;
    s.fovea_key_  = fovea_key;
    for (const auto& stop : plan.stops) {
        s.snapshot_[std::size_t(stop.slot)].tokens = stop.tokens;
    }
    if (stats) {
        *stats = {tokens, live,
                  (new_screen ? capture.screen_patches() : 0) +
                      (new_fovea ? capture.fovea_patches() : 0),
                  heads.gesture, heads.status};
    }
    auto out =
        read_step(heads, layout.patches, cursor[2] > 0, capture.width(), capture.height(), policy);
    s.tokens_ = std::move(layout.tokens);
    return out;
}

} // namespace ninfer::models::dexter
