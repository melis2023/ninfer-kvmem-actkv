#pragma once

// The Muse Glimmer vision tower's own kernels. A temporal group's patches are a grid of grid_h x
// grid_w; the tower runs them in window order (`order`: row r holds raster patch order[r], the
// patches of each 32 x 32 window of the grid one window after another, raster within a window), so
// a window layer attends within consecutive rows. Activations are row-major: the FP32 residual
// h[r][i], BF16 projection inputs, FP32 projection outputs.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::muse_glimmer::vision_kernels {

// E4M3 codes with an E8M0 exponent per 32 columns (OCP MXFP8, the RowSplit planes: codes
// [rows][code_row bytes], exponents [rows][scale_row bytes]) to BF16 rows out[r][c] (row stride
// k), exactly: e4m3(code) * 2^(exponent - 127). k % 32 == 0.
void decode_mxfp8(const std::uint8_t* codes, std::int64_t code_row, const std::uint8_t* scales,
                  std::int64_t scale_row, int rows, int k, __nv_bfloat16* out, cudaStream_t stream);

// The tower's input: h[r] = LayerNorm(proj[p] + bf16(pos(p))) with p = order[r], where proj is the
// patch projection (FP32 [patches][hidden], raster) and pos(p) the position table (BF16
// [table_h * table_w][hidden]) sampled bilinearly at patch p's center as the release samples it
// (grid_sample, align_corners false, zero padding; "ij" indexing), the four taps summed in FP32.
void embed(const float* proj, const __nv_bfloat16* table, const std::int32_t* order, int grid_h,
           int grid_w, int table_h, int table_w, int hidden, const float* norm_weight,
           const float* norm_bias, float eps, float* h, cudaStream_t stream);

// LayerNorm of `rows` FP32 rows, y = (x - mean) / sqrt(var + eps) * w + b (biased variance), into
// BF16 rows (out) and FP32 rows (f32, which may be x itself), each when given. With `scatter`,
// row r is written at row scatter[r] of each output. hidden % 4 == 0, at most 4096.
void layer_norm(const float* x, const float* w, const float* b, int rows, int hidden, float eps,
                __nv_bfloat16* out, float* f32, const std::int32_t* scatter, cudaStream_t stream);

// The attention's inputs from the Q, K and V products qkv [rows][3 hidden] (row stride 3 hidden)
// and their biases, as BF16 [rows][3 hidden] (out, row stride 3 hidden): each head of Q and K
// (head_dim D) turned by the 2D RoPE over its D values, the halves' pairs (i, i + D/2) by angle
// a_i = (column + 1) inv_freq[i] for i < D/4 and (row + 1) inv_freq[i - D/4] after, where (row,
// column) is grid patch order[first + r] (inv_freq: [D/4]).
void qkv_rope(const float* qkv, const float* q_bias, const float* k_bias, const float* v_bias,
              const std::int32_t* order, int first, int rows, int grid_w, int hidden, int head_dim,
              const float* inv_freq, __nv_bfloat16* out, cudaStream_t stream);

// h[r] += y[r] + bias.
void residual(float* h, const float* y, const float* bias, int rows, int hidden,
              cudaStream_t stream);

// out[r][i] = bf16(gelu(x[r][i] + bias[i])), the erf GELU (bias null: none).
void gelu(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
          cudaStream_t stream);

// The adapter's input from the tower's output h (FP32 [grid_h][grid_w][hidden], raster): each value
// rounded to BF16 (the release's dtype), each pool x pool block averaged in FP32 (a video's
// temporal group; pool 1: none), then each 2 x 2 cell of the pooled grid one row of 4 hidden values,
// cells row by row, value c * 4 + dy * 2 + dx of cell (Y, X) being channel c of pooled patch
// (2 Y + dy, 2 X + dx). grid_h and grid_w are multiples of 2 pool.
void merge(const float* h, int grid_h, int grid_w, int pool, int hidden, __nv_bfloat16* out,
           cudaStream_t stream);

// h[r][i] = float(rows[r][i]): image rows into the text model's FP32 residual (row stride hidden).
void overlay(float* h, const __nv_bfloat16* rows, int count, int hidden, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::vision_kernels
