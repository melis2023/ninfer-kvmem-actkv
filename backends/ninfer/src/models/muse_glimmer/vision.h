#pragma once

// Muse Glimmer's vision tower on the device, as the release (and vLLM's port) computes it: a
// temporal group's patches in (an image, or a pair of a video's frames), its prompt rows out. The
// patch projection (no bias) plus the position table sampled at the grid ("ij" bilinear, zero
// padding), the pre-LayerNorm; the rows in window order (the 32 x 32 windows of the grid); then
// every block adds to the FP32 residual the attention of its LayerNormed input (Q, K and V with
// biases, the 2D RoPE of Q and K, softmax attention with scale 1/sqrt(D) within each window, or
// over the whole group in a full-attention block, the output projection with bias) and its erf
// GELU MLP (biases). The rows go back to raster order through the post-LayerNorm; a video's
// groups average each 2 x 2 block of patches; each 2 x 2 cell becomes one row of 4 hidden values;
// the adapter (two matrices without biases, the erf GELU after each) and the projection take it
// to the text width, and the weightless RMS norm ends it.
//
// The attention and fc2 matrices are MXFP8: each decodes exactly to BF16 rows in the workspace,
// which ops::linear multiplies; fc1 is NVFP4 and the patch projection, the adapter and the
// projection BF16, which ops::linear multiplies as stored. Any of them may be STQ instead, whose
// product is the format's own. The attention runs in the dense flash Op (16 heads of 96, no score
// matrix), the windows as its segments.
//
// The block matrices are resident on the device, or (Model::vision_overlay) they stay in pinned
// host memory and pass through a window of two device slots: block i's go to slot i % 2 on a copy
// stream while block i - 1 computes from the other. The arithmetic is the same either way.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "models/muse_glimmer/model.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

namespace ninfer::models::muse_glimmer {

class VisionTower {
public:
    // `max_patches`: the most patches one temporal group may have, which sizes the workspace.
    // `nvfp4_a4`: fc1 may take NVFP4 activations where its recipe permits them; `nvfp4_int8`: it
    // takes int8 activations on the int8 tensor cores instead (--nvfp4-w4a8-int).
    VisionTower(const Model& model, std::uint32_t max_patches, bool nvfp4_a4, bool nvfp4_int8);
    ~VisionTower();
    VisionTower(const VisionTower&)            = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::uint32_t max_patches() const noexcept { return max_patches_; }
    // The workspace one encode() of up to max_patches patches takes.
    [[nodiscard]] std::size_t workspace_bytes() const;
    // Overlaid: the window's device bytes (two slots) and the block matrices' pinned host bytes.
    [[nodiscard]] std::size_t window_bytes() const noexcept { return 2 * slot_bytes_; }
    [[nodiscard]] std::size_t pinned_bytes() const noexcept { return pinned_bytes_; }
    // The rows a group of grid_h x grid_w patches gives, pooled pool x pool (a video's: 2).
    [[nodiscard]] static std::uint32_t rows(int grid_h, int grid_w, int pool) noexcept {
        return std::uint32_t(grid_h / (2 * pool)) * std::uint32_t(grid_w / (2 * pool));
    }

    // The patches (BF16 [grid_h * grid_w][patch features] on the device, raster order; features
    // frame, channel, row and column within the patch) to the group's rows, BF16 [rows][text
    // width] in `out` on the device.
    // The patch projection finishes reading its input on stream before the final
    // projection writes the rows. The caller may use the same buffer for both.
    void encode(const __nv_bfloat16* patches, int grid_h, int grid_w, int pool,
                __nv_bfloat16* out, WorkspaceArena& workspace, cudaStream_t stream) const;

private:
    // An MXFP8 matrix's planes (RowSplit codes and E8M0 exponents), on the device.
    struct Mxfp8 {
        const std::uint8_t* codes  = nullptr;
        const std::uint8_t* scales = nullptr;
        std::int64_t code_row = 0, scale_row = 0;
        int n = 0, k = 0;
    };
    // An attention or fc2 matrix: MXFP8 planes or STQ rows.
    struct Matrix {
        Mxfp8 words;
        std::optional<Weight> stq;
    };
    // Matrices of one input whose products lie one after the other in a row of FP32 values: STQ
    // ones as they are stored, or the BF16 rows that MXFP8 ones decode to, as one matrix.
    using Stack = std::vector<Weight>;
    struct Layer {
        Matrix query, key, value, output, fc2;
        ops::SingleProjectionWeight fc1;
        const float *norm1_weight = nullptr, *norm1_bias = nullptr, *norm2_weight = nullptr,
                    *norm2_bias = nullptr, *query_bias = nullptr, *key_bias = nullptr,
                    *value_bias = nullptr, *output_bias = nullptr, *fc1_bias = nullptr,
                    *fc2_bias = nullptr;
        bool full = false;
    };

    // A stored object of a block's matrix that an overlaid tower copies to the block's slot.
    struct Copy {
        const void* source = nullptr; // pinned host
        std::size_t offset = 0, bytes = 0;
    };

    // Overlaid: block i's matrices to slot i % 2 once the slot's last block has run.
    void upload(std::size_t i) const;

    // out FP32 [tokens][w.n] = w x for BF16 rows x [tokens][w.k].
    void linear(const __nv_bfloat16* x, int tokens, const ops::SingleProjectionWeight& w,
                float* out, WorkspaceArena& workspace, cudaStream_t stream) const;
    // `parts`, all of one format, as products read them; decoded rows lie in `workspace`.
    static Stack stack(std::initializer_list<const Matrix*> parts, WorkspaceArena& workspace,
                       cudaStream_t stream);
    // out FP32 [tokens][rows of the stack] = its matrices x for BF16 rows x [tokens][k].
    void product(const Stack& stack, const __nv_bfloat16* x, int tokens, float* out,
                 WorkspaceArena& workspace, cudaStream_t stream) const;
    // The softmax attention of n rows, every head: q, k and v BF16 in `rotated` [n][3 hidden], the
    // result BF16 into `out` [n][hidden]. Each row attends the rows of its window (`bounds`, device
    // I32 [windows + 1], the windows' first rows and n), or all n rows when `bounds` is null.
    void attend(const __nv_bfloat16* rotated, int n, const std::int32_t* bounds, int windows,
                __nv_bfloat16* out, WorkspaceArena& workspace, cudaStream_t stream) const;

    VisionConfig config_;
    std::uint32_t max_patches_ = 0;
    ops::SingleProjectionWeight patch_embedding_, adapter_fc1_, adapter_fc2_, projection_;
    const __nv_bfloat16* position_table_ = nullptr;
    const float *ln_pre_weight_ = nullptr, *ln_pre_bias_ = nullptr, *ln_post_weight_ = nullptr,
                *ln_post_bias_ = nullptr;
    std::vector<Layer> layers_; // overlaid, block i's matrices address slot i % 2
    float text_eps_ = 1e-5f;
    DeviceBuffer inv_freq_; // [head_dim / 4]
    // The overlay window.
    std::vector<std::vector<Copy>> copies_; // per block
    DeviceBuffer slots_[2];
    std::size_t slot_bytes_ = 0, pinned_bytes_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copied_[2]    = {}, used_[2] = {};
};

} // namespace ninfer::models::muse_glimmer
