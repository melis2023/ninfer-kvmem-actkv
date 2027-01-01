#pragma once

// Plain entry points into the vendored ggml CUDA kernels (third_party/ggml-quants). The ggml headers
// define their own CUDA_CHECK and friends, so only the bridge's own translation unit includes them;
// everything here is raw pointers and cudaStream_t.

#include "ggml_bridge_args.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::gguf {

// The block type's id in a GGUF tensor directory (ggml_type). The kernel units hold it opaque
// (ggml_bridge_args.h): a new type recompiles the bridge's dispatch, not every type's kernels.
enum class GgmlType : int {
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,
    Q2_0    = 42,
    T3_2    = 67,  // TernaryNet's ternary experts, among them P5_1 ones (moe_experts.h)
    PTQ1_0  = 143, // PrismML's ternary blocks (dense products only)
    TQ2_T   = 144, // Agention's trellis types (routed experts only)
    TQK6    = 145,
    TQK7    = 146,
    TQP5    = 147,
    TQP6    = 148,
    TQP7    = 149,
    TQ1_G   = 150, // Loyal Puli's ternary blocks (256 values / 58 bytes)
};

struct BlockShape {
    int elements = 0;
    int bytes    = 0;
};

[[nodiscard]] BlockShape block_shape(GgmlType type);

// Streaming multiprocessors of the current device (cached per device).
[[nodiscard]] int multiprocessor_count();

// Agention's trellis types and T3_2, which have products over routed experts only.
[[nodiscard]] constexpr bool is_expert_only(GgmlType type) {
    return (type >= GgmlType::TQ2_T && type <= GgmlType::TQP7) || type == GgmlType::T3_2;
}
// Whether the integer tensor-core prefill kernel exists for the type's dense products. IQ1_M's and
// MXFP4's wide dense products dequantize and take a BF16 GEMM; IQ1_M's routed experts do have one
// (moe_matrix_supported), off sm_70.
[[nodiscard]] bool has_matrix_kernel(GgmlType type);

// Columns every type's vector kernel takes in one launch; wider products take the matrix kernel.
inline constexpr int kMaxVectorColumns = 8;
// The most columns any type's vector kernel takes (vector_columns).
inline constexpr int kMaxTypeVectorColumns = 20;
// Columns the type's vector kernel takes in one launch on the current device: kMaxVectorColumns, or
// for PTQ1_0 on sm_80 and newer kMaxTypeVectorColumns (its tensor-core form).
[[nodiscard]] int vector_columns(GgmlType type);

// Activation for the vector kernel: q8_1 blocks of 32 values, [columns][k / 32].
[[nodiscard]] std::size_t vector_activation_bytes(int k, int columns);
// Its layout: int8 values [columns][k] from byte 0, then half2 (d, sum) pairs [columns][k / 32]
// from this byte offset; d = max|x| / 127 over the 32 values, sum their (unquantized) total.
// PTQ1_0's lane kernel reads a transposed form of the same bytes (vector_activation_transposed): a
// column's value e of 128-value block b at byte (e / 16) * (k / 128) * 16 + 16 b + e % 16 of the
// column, so that the lanes reading neighbouring blocks read neighbouring 16 bytes, and in place
// of each pair's sum the exact total of its 32 int8 values, an int16 in the half's bits.
[[nodiscard]] std::size_t vector_activation_scales_offset(int k, int columns);
// Whether `type`'s vector product of `columns` columns reads the transposed form: PTQ1_0 where its
// lane kernel takes the columns (one column on sm_80 and newer, up to eight before).
[[nodiscard]] bool vector_activation_transposed(GgmlType type, int columns);
// `input_columns` (optional, [k]) makes element c of each column x[input_columns[c]].
// `transposed` writes the transposed form (k a multiple of 128).
void quantize_vector_activation(const __nv_bfloat16* x, int k, int columns,
                                const std::int32_t* input_columns, void* out, cudaStream_t stream,
                                bool transposed = false);
// The same activation from FP32 columns: output column c holds x column source[c] (zeros for a
// negative entry; column c without `source`), each value first multiplied by scale[i] when `scale`
// ([k]) is given, quantized as the BF16 form quantizes its values.
void quantize_vector_activation_f32(const float* x, int k, int columns, const std::int32_t* source,
                                    const float* scale, void* out, cudaStream_t stream,
                                    bool transposed = false);

struct VectorOutput {
    __nv_bfloat16* bf16 = nullptr; // exactly one of bf16 / f32
    float* f32          = nullptr;
    std::int64_t column_stride = 0; // elements between consecutive columns
    Epilogue epilogue          = Epilogue::Store;
    const float* gate          = nullptr; // GateProduct only
    std::int64_t gate_column_stride = 0;
    GateActivation activation       = GateActivation::Silu; // GateProduct only
    // Multiplies every sum before the epilogue (Weight::multiplier): NVFP4 products, or any plane
    // of store_plane.
    float scale = 1.0f;
};

// out[r, c] <- epilogue(sum_k W[r, k] x[k, c]) for rows [0, rows) and columns [0, columns),
// columns <= vector_columns(type). `weight` points at row 0; rows are `row_bytes` apart. The
// activation is transposed where vector_activation_transposed(type, columns) says so.
void vector_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                    const void* activation, int columns, const VectorOutput& out,
                    cudaStream_t stream);

// One of vector_products' products: `rows` rows of `weight` times `activation` into `out`. With
// `row_map` (INT32 [rows], Weight::output_rows) output row r reads stored row row_map[r]: such a
// product takes a call of its own, unfused; PTQ1_0 refuses it.
struct VectorJob {
    const void* weight     = nullptr;
    int rows               = 0;
    const void* activation = nullptr;
    VectorOutput out;
    const std::int32_t* row_map = nullptr;
};
inline constexpr int kMaxVectorJobs = 4;

// vector_product for up to kMaxVectorJobs weights of one block type, K and row size in one launch,
// each with its own activation and output (the products of one layer's input).
void vector_products(GgmlType type, std::int64_t row_bytes, int k,
                     std::span<const VectorJob> products, int columns, cudaStream_t stream);

// out[r, c] = act(gate_r . x_c) * (up_r . x_c) where gate row r and up row r are rows r and
// rows + r of one parent of this type. `scale` multiplies both sums first (Weight::multiplier, NVFP4
// only).
void vector_swiglu(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                   const void* activation, int columns, __nv_bfloat16* out,
                   std::int64_t out_column_stride, cudaStream_t stream,
                   GateActivation gate_activation = GateActivation::Silu, float scale = 1.0f);

// Activation for the matrix kernel, laid out for the type's scale/sum schedule. Types that share a
// schedule share an activation, see matrix_activation_layout().
[[nodiscard]] int matrix_activation_layout(GgmlType type);
// Lossy, off by default: the activations of wide dense matrix products hold one scale per 128 values
// where they hold one per 32, and the kernels multiply by it once per 128. Process-wide, set before
// the first product (EngineOptions::gguf_shared_scales; matrix_shares_scales in ggml_bridge_args.h).
void set_matrix_shared_scales(bool on);
// Whether the type's matrix activation keeps each 32 values' sum in F16 (Q4_0, Q4_1, Q5_1, Q4_K,
// Q5_K, IQ1_S): a sum past 65504 is infinite there, so callers whose rows can reach it scale them.
[[nodiscard]] bool matrix_activation_f16_sums(GgmlType type);
// Whether the type's vector dot reads each 32 values' F16 sum of its vector activation (Q4_K, Q5_K,
// IQ1_S): the same limit holds there.
[[nodiscard]] bool vector_activation_f16_sums(GgmlType type);
[[nodiscard]] std::size_t matrix_activation_bytes(int k, int columns);
void quantize_matrix_activation(GgmlType type, const __nv_bfloat16* x, int k, int columns,
                                const std::int32_t* input_columns, void* out, cudaStream_t stream);

// Bytes of the stream-k fixup plane the matrix kernel may need for this product on the current
// device (zero when the tiles divide evenly across the machine).
[[nodiscard]] std::size_t matrix_fixup_bytes(GgmlType type, int rows, int columns, int k);
// Capacity for any supported matrix product on the current device.
[[nodiscard]] std::size_t matrix_fixup_capacity_bytes();

// out[c * out_column_stride + r] = sum_k W[r, k] x[k, c] in FP32. `k` is a whole number of the
// kernel's 256-value steps. A matrix whose rows are shorter (row_bytes holds fewer than k values) is
// read past each row's end into the next row, and past the last row into zeros the caller promises
// (`tail`); its activation must be zero from the row width up to k (quantize_matrix_activation_padded).
// `column_scales` (optional, FP32 [columns] on the device, NVFP4 only) multiplies each column's sums.
void matrix_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                    const void* activation, int columns, float* out,
                    std::int64_t out_column_stride, void* fixup, cudaStream_t stream,
                    bool tail = false, const float* column_scales = nullptr);
// `n` device floats of `value`.
void fill_scales(float value, int n, float* out, cudaStream_t stream);
// The 256-value step a padded matrix product covers for rows of `k` values.
[[nodiscard]] int matrix_padded_k(int k);
// The activation of a padded product: x BF16 [k, columns] quantized with zeros from k up to
// matrix_padded_k(k), into matrix_activation_bytes(matrix_padded_k(k), columns).
void quantize_matrix_activation_padded(GgmlType type, const __nv_bfloat16* x, int k, int columns,
                                       const std::int32_t* input_columns, void* out,
                                       cudaStream_t stream);

void matrix_product_bf16(GgmlType type, const void* weight, std::int64_t row_bytes, int rows,
                         int k, const void* activation, int columns, __nv_bfloat16* out,
                         std::int64_t out_column_stride, float* partial, void* fixup,
                         cudaStream_t stream, bool accumulate = false, bool tail = false,
                         const float* column_scales = nullptr);

// out <- epilogue(out.scale * in) for an FP32 [rows, columns] plane whose columns are `in_column_stride` apart.
void store_plane(const float* in, std::int64_t in_column_stride, int rows, int columns,
                 const VectorOutput& out, cudaStream_t stream);

// out[c * k + i] = x[c * k + input_columns[i]] for each of `columns` BF16 columns of width k.
void gather_columns(const __nv_bfloat16* x, int k, int columns, const std::int32_t* input_columns,
                    __nv_bfloat16* out, cudaStream_t stream);

// Rows per pass of dequantized_product for a scratch of `scratch_bytes`.
[[nodiscard]] int dequantized_rows_per_pass(int k, std::size_t scratch_bytes);

// The same product as matrix_product for a type without an integer kernel: each pass dequantizes
// up to dequantized_rows_per_pass rows into `scratch` (BF16) and runs a cuBLAS BF16 GEMM with an
// FP32 accumulator. x is BF16 [k, columns].
void dequantized_product(GgmlType type, const void* weight, std::int64_t row_bytes, int rows, int k,
                         const __nv_bfloat16* x, int columns, float* out,
                         std::int64_t out_column_stride, void* scratch, std::size_t scratch_bytes,
                         cudaStream_t stream);

// --- Mixture of experts -------------------------------------------------------------------------
// A product over the experts a router selected: pair p (token p / per_token, its slot p %
// per_token) multiplies the rows of expert ids[p]. Experts are reached through a device table of
// base pointers, so an expert may live in a device bank, a cache slot or mapped host memory. The
// pairs grouped by expert are a MoeRouting (ggml_bridge_args.h).

[[nodiscard]] std::size_t moe_routing_bytes(int experts, int pairs);
// Groups the pairs of `ids` ([pairs]) into `workspace` (moe_routing_bytes); a pair whose id lies
// outside [0, experts) is left out (expert parallelism marks another device's pairs -1), and the
// positions of `sorted` past the kept pairs name pair 0. Within one expert the pairs keep no
// particular order; every product below writes each pair's result to its own place, so the order
// changes no value.
[[nodiscard]] MoeRouting moe_sort_routes(const std::int32_t* ids, int pairs, int experts,
                                         void* workspace, cudaStream_t stream);
// The routing an earlier moe_sort_routes of the same pairs and experts left in `workspace`, without
// sorting again.
[[nodiscard]] MoeRouting moe_sorted_routes(void* workspace, int pairs, int experts);
// The same grouping divided by how many pairs each expert has, for a call whose few-pair experts
// take the vector products and the others the matrix kernel: `all` is moe_sort_routes's routing,
// `vector` lists as active only the experts with 1 to `vector_pairs` pairs, and `matrix` lists the
// column tiles of the experts with more. All three share the bounds and sorted pairs. `workspace`
// holds moe_split_routing_bytes.
struct MoeSplitRouting {
    MoeRouting all, vector, matrix;
};
[[nodiscard]] std::size_t moe_split_routing_bytes(int experts, int pairs);
[[nodiscard]] MoeSplitRouting moe_sort_routes_split(const std::int32_t* ids, int pairs, int experts,
                                                    int vector_pairs, void* workspace,
                                                    cudaStream_t stream);

// Expert parallelism: a device's part of a MoE call runs the routed experts it holds.
// moe_keep_experts copies ids into `out` with -1 for every pair of an expert whose `held` entry (an
// INT32 flag per expert, on the device) is 0: another device's, which moe_sort_routes then leaves
// out. moe_local_experts takes a device holding experts [begin, end). moe_weighted_rows sums the FP32 rows [pairs][row_values] of a
// matrix product weighted into the 2^-32 fixed-point sum [tokens][row_values] (token =
// p / per_token), each contribution rounded as MoeOutput::weighted rounds it; a pair whose `ids`
// entry is negative is skipped and its row never read. The parts' sums then add as integers
// (add_fixed_parts: sums += each of `count` parts of n values, up to 8 parts), independent of how
// the experts are divided.
void moe_keep_experts(const std::int32_t* ids, int pairs, const std::int32_t* held,
                      std::int32_t* out, cudaStream_t stream);
// The same with each kept id less `begin`: ids into tables of the device's experts alone.
void moe_local_experts(const std::int32_t* ids, int pairs, int begin, int end, std::int32_t* out,
                       cudaStream_t stream);
// Fused local-expert filter + fast vector-only route sort (pairs <= 64, experts = end - begin <=
// 512): computes bounds, sorted, active, active_count in one 128-thread block without matrix tile
// scans. Also writes the same per-pair local IDs (or -1) as moe_local_experts.
MoeRouting moe_local_sort_vector(const std::int32_t* ids, int pairs, int begin, int end,
                                 std::int32_t* local, void* workspace, cudaStream_t stream);
void moe_weighted_rows(const float* rows, const std::int32_t* ids, const float* weights, int tokens,
                       int per_token, int row_values, unsigned long long* fixed,
                       cudaStream_t stream);
void add_fixed_parts(unsigned long long* sums, const unsigned long long* const* parts, int count,
                     std::int64_t n, cudaStream_t stream);

// Where a product over experts puts pair p's row r.
struct MoeOutput {
    __nv_bfloat16* bf16 = nullptr; // [pairs][rows], or
    float* f32          = nullptr; // [pairs][rows], or
    // sum over a token's pairs of weights[p] * value, as 2^-32 fixed point in two's complement:
    // [tokens][rows] where token = p / per_token. Integer addition is associative, so the sum does
    // not depend on the order the experts finish in. The caller zeroes it first.
    unsigned long long* weighted = nullptr;
    const float* weights         = nullptr; // [pairs], with `weighted`
    // Multiplies the value by act(gate[p][r]) first ([pairs][rows]).
    const float* gate = nullptr;
    GateActivation activation = GateActivation::Silu;
};

// Activation column of pair p is p / column_group: the token's (column_group = per_token) for the
// first projection, the pair's own middle (column_group = 1) for the second. `max_active` bounds
// *routing.active_count (min(pairs, experts)); `chunk` is how many of an expert's columns share one
// pass over its rows (1, 2, 4 or 8).
void moe_vector_product(GgmlType type, const MoeTable& table, const MoeRouting& routing,
                        int max_active, int column_group, int per_token, const void* activation,
                        int columns, const MoeOutput& out, int chunk, cudaStream_t stream);

// The columns a pass of a call of `tokens` tokens over routed experts: all of them up to eight
// tokens, two up to 64, eight past that. Few pairs of a call of 9 to 64 tokens share an expert, and a
// pass of four or eight columns holds registers for all of them. Over eight pairs of formats and
// shapes with even and with skewed routes on an RTX 3090, 4090 and 5090, a product at two columns
// took a median of 0 to 2% longer than at its best number (24% at most), at four 1 to 21% (65%) and
// at eight 10 to 49% (105%).
[[nodiscard]] constexpr int moe_columns(int tokens) {
    if (tokens > kMaxVectorColumns && tokens <= 64) { return 2; }
    return tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
}

// silu(gate . x) * (up . x) of each pair into out [pairs][rows] (BF16): gate and up are two tables
// of one block type. With `scales` (FP32 [experts][3] by expert id, NVFP4 only) the gate and up sums
// are first multiplied by entries 0 and 1, as MoeDecodeUpArgs::scales are.
void moe_vector_swiglu(GgmlType type, const MoeTable& gate, const MoeTable& up,
                       const MoeRouting& routing, int max_active, int column_group, int per_token,
                       const void* activation, int columns, __nv_bfloat16* out, int chunk,
                       cudaStream_t stream, GateActivation gate_activation = GateActivation::Silu,
                       const float* scales = nullptr);
// The same from gate and up tables of two block types, as a product each: `gate_rows`
// ([pairs][rows] FP32) takes the gate products. Every row is the one-type kernel's, bit for bit.
// Neither type reads a transposed activation (vector_activation_transposed).
void moe_vector_swiglu_pair(GgmlType gate_type, GgmlType up_type, const MoeTable& gate,
                            const MoeTable& up, const MoeRouting& routing, int max_active,
                            int column_group, int per_token, const void* activation, int columns,
                            float* gate_rows, __nv_bfloat16* out, int chunk, cudaStream_t stream);

// One decode or verification call's experts (up to 8 tokens) in few launches: moe_decode_up writes
// silu(gate . x) * (up . x) of every listed pair to `middle`, quantizing its tokens' BF16 inputs
// itself; moe_decode_down runs the down rows of every listed pair into the 2^-32 fixed-point sum
// and, when `y` is given, its last block adds the external products and stores y. Each block row
// serves one expert's pairs, found by scanning the ids (no sort). The arithmetic of every row is
// moe_vector_swiglu's and moe_vector_product's, so the sums are theirs bit for bit. `chunk` is how
// many of an expert's pairs share a pass over its rows (1, 2, 4 or 8).
//
// A call can be prepared once instead of in every block: moe_decode_prep lists each slot's pairs
// (records) and quantizes the tokens' inputs, and the up launches quantize the pairs' middles for
// the down kernel (and list the second stage's slots, whose ids are final only then). The down
// kernel of a prepared call runs one block a multiprocessor, whose warps share the experts' rows
// evenly. Their arguments are in ggml_bridge_args.h.
//
// A prepared call of 9 to kMoeDecodeWideTokens tokens is wide: moe_decode_prep groups its pairs by
// expert (MoeDecodePlace), and one up and one down launch serve them all, the up launch quantizing
// the middles by place.
void moe_decode_prep(GgmlType type, const MoeDecodePrepArgs& args, cudaStream_t stream);
// Whether `type`'s decode kernels read transposed activations (MoeDecodeUpArgs::middle_transposed).
[[nodiscard]] bool moe_decode_transposed(GgmlType type);
// Whether a block of this device holds what a wide call's down launches of `down_type` rows over
// middles of `width` values load.
[[nodiscard]] bool moe_decode_wide(GgmlType down_type, int width);

void moe_decode_up(GgmlType type, const MoeDecodeUpArgs& args, int chunk, cudaStream_t stream);
void moe_decode_down(GgmlType type, const MoeDecodeDownArgs& args, int chunk, cudaStream_t stream);

// The decode kernels over a call of 2 to 8 tokens that a MoeRouting groups by expert, or over the
// stage of it the routing's active experts are (Gemma 4 26B, Flint): moe_grouped_up writes the
// middles of their pairs, lists the pairs for moe_grouped_down and, with `quantize`, leaves the
// middles' vector activation for it; without, the caller fills that activation in between.
// Middles, activations and sums are moe_vector_swiglu's, quantize_vector_activation's and
// moe_vector_product's, bit for bit. moe_grouped_supported tells which calls take these kernels: one
// token's run faster as separate products (Gemma 4 26B decoded 199.2 and 197.5 tok/s instead of 192.0
// and 191.1 on an RTX 3090, Flint 450.8 instead of 435.6 on an RTX 5090).
struct MoeGroupedCall {
    GgmlType gate_up_type{}, down_type{};
    MoeTable gate, up, down;
    MoeRouting routing;
    int tokens = 0, per_token = 0;
    const void* activation    = nullptr; // the tokens' inputs (quantize_vector_activation)
    __nv_bfloat16* middle     = nullptr; // [pairs][width]
    void* middle_activation   = nullptr; // vector_activation_bytes(width, pairs)
    void* state               = nullptr; // moe_grouped_state_bytes, zeroed once before the first call
    const float* weights      = nullptr; // [pairs]
    unsigned long long* fixed = nullptr; // [tokens][k]
    const float* scales       = nullptr; // moe_vector_swiglu's
};
[[nodiscard]] bool moe_grouped_supported(GgmlType gate_up_type, GgmlType down_type, int k, int width,
                                         int tokens, int per_token, GateActivation gate_activation);
[[nodiscard]] std::size_t moe_grouped_state_bytes(int per_token, int width);
void moe_grouped_up(const MoeGroupedCall& call, bool quantize, cudaStream_t stream);
void moe_grouped_down(const MoeGroupedCall& call, cudaStream_t stream);

// The matrix kernel over the experts a router selected, for products wide enough for its tiles:
// pair p's FP32 row lands at out[p * table.rows]. The activation holds the pairs' columns in
// routing order (quantize_moe_matrix_activation into moe_matrix_activation_bytes); `routing` comes
// from moe_sort_routes over the same pairs, and `max_active` bounds its active experts. One CTA
// runs per row tile and listed column tile. The kernel reads k in whole 256-value steps: a
// geometry whose k is not a whole number of them needs `tail`, the caller's promise that zeros
// follow each bank's last expert (Binder::device_tail, a zeroed slot pool), since a row's last
// step reads into the next row. A type without an integer kernel, or a geometry no tile fits
// (rows a whole number of row tiles), is not supported and stays on moe_vector_product.
[[nodiscard]] bool moe_matrix_supported(GgmlType type, int rows, int k, bool tail, bool a4);
// Whether the matrix products of `type` with the engine's permission `a4` (MoeTable::a4) take
// NVFP4 activations and run on the FP4 tensor cores (W4A4) instead of taking ggml's q8_1 on the
// integer ones: NVFP4 weights on a device that runs the 120a code. Each column of the activation
// takes the factor amax / 1536 of its largest magnitude amax, and each 16 values the E4M3 scale
// that maps their largest magnitude to 6 or the one that maps it to 4, whichever reconstructs them
// with the smaller sum of absolute errors: the rule of the NVFP4 checkpoints that store these
// experts (Inkling 2, vLLM's fouroversix_mae). The kernel reads k in 512-value steps, so a row's
// last step may read 448 values (252 bytes) past its end: `tail` promises at least 256 zero bytes
// after each bank. Decode calls of up to eight tokens keep q8_1 on the vector kernels.
[[nodiscard]] bool moe_matrix_fp4(GgmlType type, bool a4);
// Whether a wide call's IQ1_M routed experts take the matrix kernel rather than the vector kernel
// in groups of eight columns: their gate and up products (`gate_up`) once the call's `pairs`
// routed rows average more than 16 for each of the `experts`, where moe_matrix_product's column
// tiles become 32 wide, their down products from 6. With fewer rows most of the matrix kernel's
// tile columns stay empty, and it gathers and quantizes a row for every pair. In DeepSeek-V4.1's
// prompt steps on an RTX 4090, gate and up products on 16-wide tiles ran at 0.89 to 1.02 times
// the vector kernel's speed and at 1.37 times on 32-wide ones, down products at 1.30 times from
// 7.3 rows. ninfer_gguf_moe_matrix_bench, which times the products alone over uniform routes, puts
// the matrix kernel further ahead; its down crossovers on an RTX 2080 Ti, 3090, 4090 and 5090 lie
// at or below 6 rows.
[[nodiscard]] constexpr bool iq1m_moe_matrix_pays(bool gate_up, std::int64_t pairs,
                                                  std::int64_t experts) {
    return gate_up ? pairs > 16 * experts : pairs >= 6 * experts;
}
// The vector kernel's time (in groups of up to eight columns) over the matrix kernel's for the
// routed experts' product of `type` over reduction length k, at a decode call's `pairs` routed rows
// over a layer of `experts` experts: fitted on an RTX 3090 for the decode calls of 9 to 64 tokens
// at the GGUF MoE families' expert shapes, interpolated in k between them. 0 for a type without a
// matrix kernel, infinity for one never measured.
[[nodiscard]] double moe_vector_matrix_ratio(GgmlType type, int k, std::int64_t pairs,
                                             std::int64_t experts);
// Whether a decode call's routed experts, products of `gate` and `up` (width rows over hidden each)
// and of `down` (hidden rows over width), take no longer with all on the vector kernels than with
// all on the matrix kernel: the products' ratios weighted by their weights' bytes.
[[nodiscard]] bool moe_vector_call_pays(GgmlType gate, GgmlType up, GgmlType down, int hidden,
                                        int width, std::int64_t pairs, std::int64_t experts);
// The activation is moe_matrix_activation(type, table.k, table.a4)'s.
void moe_matrix_product(GgmlType type, const MoeTable& table, const MoeRouting& routing,
                        int max_active, int pairs, bool tail, const void* activation, float* out,
                        cudaStream_t stream);
// Column c of the activation is x column routing.sorted[c] / column_group, in the layout of the
// type's scale/sum schedule (matrix_activation_layout), zero past k up to a whole 256-value step.
// On a device that runs sm_70 code, which has no integer tensor cores, the activation is instead
// an FP16 plane with a power-of-two factor per column and the product runs on the FP16 tensor
// cores over the blocks' values rounded to FP16 (ggml_bridge_sm70.cuh); there it takes any rows
// that are whole 32-row warps and any k of whole blocks, and needs no `tail`. Where
// moe_matrix_fp4 holds, it is NVFP4 (matrix_activation.cuh), zero past k up to a whole 512-value
// step, then one FP32 factor per column.
[[nodiscard]] std::size_t moe_matrix_activation_bytes(int k, int pairs);

// The form of that activation for weights of `type` over k values on the current device: the
// type's schedule (matrix_activation_layout), k up to its whole step, and whether the device takes
// Volta's FP16 plane or the products NVFP4 (moe_matrix_fp4 with the permission `a4`).
// quantize_moe_glu_activation (matrix_activation.cuh) writes it from a functor of the middle
// values.
struct MoeMatrixActivation {
    int layout = 0, k = 0, k_padded = 0;
    bool sm70  = false;
    bool fp4   = false;
};

[[nodiscard]] MoeMatrixActivation moe_matrix_activation(GgmlType type, int k, bool a4);
void quantize_moe_matrix_activation(const MoeMatrixActivation& plan, const __nv_bfloat16* x,
                                    const MoeRouting& routing, int pairs, int column_group,
                                    void* out, cudaStream_t stream);
// The same activation from FP32 columns: column c (routing order) holds x column
// source[routing.sorted[c]] (zeros for a negative entry; the pair's own column without `source`),
// each value first multiplied by scale[i] when `scale` ([k]) is given. k is a multiple of 32.
void quantize_moe_matrix_activation_f32(const MoeMatrixActivation& plan, const float* x,
                                        const MoeRouting& routing, int pairs,
                                        const std::int32_t* source, const float* scale, void* out,
                                        cudaStream_t stream);

// out[i, :] = dequantize(W[row_ids ? row_ids[i] : i, :]) as BF16, rows `out_row_stride` apart.
void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, __nv_bfloat16* out,
                     std::int64_t out_row_stride, cudaStream_t stream);
// The same rows in FP32, where every value is exact.
void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, float* out,
                     std::int64_t out_row_stride, cudaStream_t stream);
// The same rows in FP16, the operand type of sm_70's tensor cores (ops/linear/sm70).
void dequantize_rows(GgmlType type, const void* weight, std::int64_t row_bytes, int k,
                     const std::int32_t* row_ids, int rows, __half* out,
                     std::int64_t out_row_stride, cudaStream_t stream);
// Rows row_ids[0, rows) of a BF16 table of k values a row, `out_row_stride` values apart.
void bf16_rows(const __nv_bfloat16* table, int k, const std::int32_t* row_ids, int rows, float* out,
               std::int64_t out_row_stride, cudaStream_t stream);
void bf16_rows(const __nv_bfloat16* table, int k, const std::int32_t* row_ids, int rows,
               __nv_bfloat16* out, std::int64_t out_row_stride, cudaStream_t stream);

} // namespace ninfer::ops::gguf
