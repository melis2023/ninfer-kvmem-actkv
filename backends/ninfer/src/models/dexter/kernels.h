#pragma once

// Dexter-1's device kernels. Activations are contiguous rows, one per token or patch; matrices are
// [outputs][inputs]. The towers' matrices are BF16 or INT8, all of them alike, and so are the rows
// they multiply; the residual streams, norms, rotations, heads and recurrent states are FP32. A
// product writes whole tiles of kTile rows: callers round their token counts up to it and own the
// rows past the end.

#include "models/dexter/config.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace ninfer::models::dexter::kernels {

inline constexpr int kTile = 64;

[[nodiscard]] constexpr int tiled(int rows) { return (rows + kTile - 1) / kTile * kTile; }

// INT8 operands: a value is its code times the scale of its group of kGroup inputs.
inline constexpr int kGroup = 64;

struct Int8Matrix {
    const std::int8_t* code = nullptr; // [outputs][inputs]
    const __half* scale     = nullptr; // [outputs][inputs / kGroup]
};

struct Int8Rows {
    std::int8_t* code = nullptr; // [rows][inputs]
    float* scale      = nullptr; // [inputs / kGroup][rows]
    // Rows from `fine_from` on, a multiple of kTile, have fine codes, [rows - fine_from][inputs]:
    // from `fine_first` on what their codes' rounding left, in steps of a code's 1 / kFineSteps,
    // and zeros before it, which give a product the bits it has without fine codes.
    std::int8_t* fine = nullptr;
    int fine_from     = INT_MAX;
    int fine_first    = INT_MAX;
};

inline constexpr int kFineSteps = 254;

// Either kind; the other's pointers are null.
struct Matrix {
    const __nv_bfloat16* bf16 = nullptr;
    Int8Matrix int8;
};

struct Rows {
    __nv_bfloat16* bf16 = nullptr;
    Int8Rows int8;
};

// ---- pixels ------------------------------------------------------------------------------------

struct JpegPlane {
    std::uint32_t first_block = 0;
    int blocks_w = 0, blocks_h = 0;
    int width = 0, height = 0;
    int h = 1, v = 1;
    int quant[64] = {}; // row-major
};

struct JpegImage {
    int width = 0, height = 0, components = 0, h_max = 1, v_max = 1;
    bool rgb = false;
    JpegPlane plane[3];
};

// Coefficients (models/dexter/jpeg.h) to samples, blocks * 64 bytes.
void inverse_dct(const JpegImage& image, const std::uint32_t* blocks,
                 const std::uint32_t* coefficients, int block_count, std::uint8_t* samples,
                 cudaStream_t stream);
void samples_to_rgb(const JpegImage& image, const std::uint8_t* samples, uchar4* rgb,
                    cudaStream_t stream);

// One axis of a resize (models/dexter/pixels.h) on the device.
struct ResizeTable {
    const int* first            = nullptr;
    const std::int16_t* weights = nullptr;
    int inputs = 0, outputs = 0, taps = 0, precision = 0;
};

// Resizes the crop of `rgb` (image_w x image_h) at (x0, y0), horizontal.inputs x vertical.inputs
// pixels, black outside the image. `scratch` holds horizontal.outputs x vertical.inputs pixels.
void resize(const uchar4* rgb, int image_w, int image_h, int x0, int y0,
            const ResizeTable& horizontal, const ResizeTable& vertical, uchar4* scratch,
            uchar4* out, cudaStream_t stream);

// Two frames of cols*32 x rows*32 pixels to patch rows [rows*cols*4][1536], in merge order.
// `values` holds each channel's 256 normalized levels.
void patchify(const uchar4* earlier, const uchar4* newest, int rows, int cols,
              const __nv_bfloat16* values, __nv_bfloat16* patches, cudaStream_t stream);

// ---- both towers -------------------------------------------------------------------------------

// residual += x * weight + bias: the projections [1024][2048] and [1024][3584] without a bias,
// [768][768] and [768][3072] with one.
void add_product(const Rows& x, const Matrix& weight, const float* bias, float* residual,
                 int outputs, int inputs, int count, cudaStream_t stream);

// ---- vision ------------------------------------------------------------------------------------

// Patch positions: out[p] = sum of four rows of `table`, weighted.
struct PositionMix {
    int row[4];
    float weight[4];
};

void mix_positions(const float* table, const PositionMix* mix, int patches, float* out,
                   cudaStream_t stream);

void embed_patches(const __nv_bfloat16* patches, const __nv_bfloat16* weight, const float* bias,
                   const float* positions, float* residual, int count, cudaStream_t stream);
void vision_norm(const float* residual, const float* weight, const float* bias, const Rows& out,
                 int count, cudaStream_t stream);
// q, k and v [count][3][12][64]; q and k rotated by `rotation` [count][32] (cos, sin).
void vision_qkv(const Rows& x, const Matrix& weight, const float* bias, const float2* rotation,
                const Rows& qkv, int count, cudaStream_t stream);
// Patches attend within their own span: [0, first) and [second_begin, second_begin + second), all
// of them below `count`.
void vision_attention(const Rows& qkv, int first, int second_begin, int second, const Rows& out,
                      int count, cudaStream_t stream);
// INT8 outputs are multiplied by `balance` (null for BF16), as are those of the two mixers below:
// the matrix that reads them holds its columns divided by it.
void vision_mlp_up(const Rows& x, const Matrix& weight, const float* bias, const float* balance,
                   const Rows& out, int count, cudaStream_t stream);
void merger_up(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias,
               __nv_bfloat16* out, int count, cudaStream_t stream);
void merger_down(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias, float* out,
                 int count, cudaStream_t stream);

// ---- text --------------------------------------------------------------------------------------

// One entry per token: the source in the four high bits, the row of its table below.
enum class EmbedSource : std::uint32_t { Text, Screen, Fovea, State, Head, Zero };

[[nodiscard]] constexpr std::uint32_t embed_plan(EmbedSource source, int row) {
    return static_cast<std::uint32_t>(source) << 28 | static_cast<std::uint32_t>(row);
}

struct EmbedInputs {
    const __nv_bfloat16* text = nullptr; // [rows][1024], gathered
    const float* screen       = nullptr; // [tokens][1024]
    const float* fovea        = nullptr;
    const float* states       = nullptr; // [rows][5]
    const float* state_weight = nullptr; // [1024][5]
    const float* state_bias   = nullptr;
    const float* head_tokens  = nullptr;
};

void embed_tokens(const std::uint32_t* plan, const EmbedInputs& inputs, float* residual, int count,
                  cudaStream_t stream);

// cos and sin per token and rotary pair: pair i turns by position[axis[i]] * frequency[i].
struct RotaryAxes {
    float frequency[geometry::kRotaryDim / 2];
    int axis[geometry::kRotaryDim / 2];
};

void rotary_table(const int3* positions, const RotaryAxes& axes, float2* rotation, int count,
                  cudaStream_t stream);

void text_norm(const float* residual, const float* weight, float eps, const Rows& out, int count,
               cudaStream_t stream);

// Adds an INT8 product of `inputs` inputs to the residual and writes the codes of its norm, as
// text_norm does, to `out`. `squares` holds kHidden / kGroup floats a row, `made` a word per
// kShortestTile rows, zero before the first use and zero again after each.
inline constexpr int kShortestTile = 32;
void add_product_norm(const Rows& x, const Matrix& weight, float* residual, int inputs,
                      const float* norm, float eps, float* squares, unsigned* made, const Rows& out,
                      int count, cudaStream_t stream);
void final_norm(const float* residual, const float* weight, float eps, float* out, int count,
                cudaStream_t stream);
void swiglu_up(const Rows& x, const Matrix& weight, const Rows& out, int count,
               cudaStream_t stream);

// A recurrent layer's projections in one product, [count][kGdnWidth]: q, k and v before their
// convolution (6144), z (2048), the gates a and b (16 each) and zeros up to two tiles of rows.
inline constexpr int kGdnWidth = 4 * geometry::kGdnInner + 2 * kTile;
void gdn_input(const Rows& x, const Matrix& weight, __nv_bfloat16* mixed, int count,
               cudaStream_t stream);
// The INT8 form leaves the gates' columns of `mixed` alone and writes g and beta of `gdn_gates`.
void gdn_input(const Rows& x, const Matrix& weight, const float* a_log, const float* dt_bias,
               __nv_bfloat16* mixed, float* g, float* beta, int count, cudaStream_t stream);
// g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b); [count][16] each.
void gdn_gates(const __nv_bfloat16* mixed, const float* a_log, const float* dt_bias, float* g,
               float* beta, int count, cudaStream_t stream);
// Causal four-tap convolution per channel, then silu. `before` holds the rows of `mixed` of the
// three tokens before the first; null at the start of a sequence. Each output is [count][16][128].
void gdn_convolution(const __nv_bfloat16* mixed, const __nv_bfloat16* before,
                     const __nv_bfloat16* taps, __nv_bfloat16* q, __nv_bfloat16* k,
                     __nv_bfloat16* v, int count, cudaStream_t stream);
// rms-norm of each head's 128 values, times silu(z).
void gdn_output(const __nv_bfloat16* x, const __nv_bfloat16* mixed, const float* weight, float eps,
                const float* balance, const Rows& out, int count, cudaStream_t stream);

// [query 2048 | gate 2048 | key 512 | value 512]; the gate leaves as its sigmoid.
void attention_input(const Rows& x, const Matrix& weight, __nv_bfloat16* query, __nv_bfloat16* gate,
                     __nv_bfloat16* key, __nv_bfloat16* value, int count, cudaStream_t stream);
// rms-norm and rotation of q [count][8][256] and k [count][2][256], in place.
void attention_rotate(__nv_bfloat16* query, __nv_bfloat16* key, const float* query_norm,
                      const float* key_norm, float eps, const float2* rotation, int count,
                      cudaStream_t stream);
// Queries [first, first + count) attend to keys [0, own position]; `key` and `value` start at
// token 0, `query`, `gate` and `out` at token `first`.
void causal_attention(const __nv_bfloat16* query, const __nv_bfloat16* key,
                      const __nv_bfloat16* value, const __nv_bfloat16* gate, __nv_bfloat16* out,
                      int first, int count, cudaStream_t stream);

// The same two steps over INT8 heads, a scale per token and head.
struct CodedHeads {
    std::int8_t* code = nullptr; // [tokens][heads][256]
    float* scale      = nullptr; // [heads][rows]
    int rows          = 0;
};

void attention_encode(const __nv_bfloat16* query, const __nv_bfloat16* key,
                      const __nv_bfloat16* value, const float* query_norm, const float* key_norm,
                      float eps, const float2* rotation, const CodedHeads& coded_query,
                      const CodedHeads& coded_key, const CodedHeads& coded_value, int count,
                      cudaStream_t stream);
// Keys and values are read in whole tiles of kKeyTile: the scales past the last are finite.
inline constexpr int kKeyTile = 128;
void causal_attention(const CodedHeads& query, const CodedHeads& key, const CodedHeads& value,
                      const __nv_bfloat16* gate, const float* balance, const Int8Rows& out,
                      int first, int count, float* parts, cudaStream_t stream);
// What `parts` holds for `count` queries whose last is token `tokens` - 1.
[[nodiscard]] std::size_t attention_part_floats(int tokens, int count);

// ---- heads -------------------------------------------------------------------------------------

// Layer norm without parameters of rows[i] (a row index of x, or consecutive rows when null),
// eps 1e-5. Width 1024 or 2048.
void plain_norm(const float* x, const int* rows, int width, float* out, int count,
                cudaStream_t stream);
// out [count][256] = x [count][1024] times the rows of weight [256][1024]; `split` holds
// pointer_split_floats() floats.
[[nodiscard]] std::size_t pointer_split_floats();
void pointer_product(const float* x, const float* weight, float* out, int count, float* split,
                     cudaStream_t stream);
// key[i] += position_weight * (x, y)[i] + bias.
void finish_keys(float* key, const float2* positions, const float* position_weight,
                 const float* bias, int count, cudaStream_t stream);
void add_bias(float* rows, const float* bias, int count, cudaStream_t stream); // width 256
// out = weight [outputs][inputs] * x + bias; inputs a multiple of 32.
void project_vector(const float* x, const float* weight, const float* bias, float* out, int outputs,
                    int inputs, cudaStream_t stream);
// scores[i] = log of the sum over queries of exp(query . key[i] / 16): the pointer's query and
// the prompt's.
void pointer_scores(const float* pointer_query, const float* prompt_queries, int prompts,
                    const float* keys, float* scores, int count, cudaStream_t stream);

} // namespace ninfer::models::dexter::kernels
