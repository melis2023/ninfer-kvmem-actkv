#pragma once

// The products of a model whose matrices keep a format each: ggml's blocks, BF16 or OrbitQuant's STQ
// tiles. gguf_project, gguf_linear, gguf_linear_add, gguf_swiglu, gguf_embedding and table_rows take
// any mix of them (block_product_format), so a family that multiplies through them runs all three.
//
// - A GGUF product quantizes its activation to ggml's q8_1 exactly as llama.cpp does -- that is the
//   format's arithmetic, so it happens whatever the Use's policy says -- and accumulates in FP32:
//   ggml's vector kernel through eight columns (PTQ1_0's own kernels through gguf::vector_columns),
//   its integer tensor-core kernel above. Scaled Hadamard projections (required for TQ1_G) have
//   their own FP32 path in scaled_hadamard.h.
// - A BF16 matrix (a mixed-format GGUF's, F16 stored as BF16) multiplies the BF16 activation as
//   ops::linear does, unquantized.
// - An STQ matrix turns the BF16 activation into its basis (Weight::rpbh) and quantizes it to INT8
//   (stq/orbit_linear.h); consecutive STQ products of one basis share that.
//
// The functions that take only a q8_1 activation (gguf_vector_project) run GGUF matrices alone.

#include "core/arena.h"
#include "core/graph_branch.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

[[nodiscard]] gguf::GgmlType gguf_type(QType format);
[[nodiscard]] bool gguf_or_bf16(QType format) noexcept;

// Throws unless `w` is a resident GGUF matrix over whole blocks.
void require_gguf(const Weight& w, const char* label);

// Whether gguf_project runs a matrix of this format: a GGUF block format, BF16 or STQ.
[[nodiscard]] bool block_product_format(QType format) noexcept;
// Stored bytes of one row of `w`, in any of those formats, without an STQ row's norm.
[[nodiscard]] std::int64_t row_bytes(const Weight& w);
// Rows [first, first + n) of `w`, in any of those formats: of an STQ matrix, whole 16-row tiles.
[[nodiscard]] Weight matrix_rows(const Weight& w, std::int32_t first, std::int32_t n);

enum class GgufEpilogue {
    Store,       // out = W x
    Accumulate,  // out += W x
    GateProduct, // out = silu(gate) * (W x), gate an FP32 plane of the same rows
};

// One matrix and where its rows land: rows [row, row + weight->n) of `out` (BF16 [R,T]) or,
// with `f32`, of an FP32 plane with `f32_rows` rows per column.
struct GgufProduct {
    const Weight* weight  = nullptr;
    Tensor* out           = nullptr;
    std::int32_t row      = 0;
    GgufEpilogue epilogue = GgufEpilogue::Store;
    const float* gate     = nullptr;
    float* f32            = nullptr;
    std::int32_t f32_rows = 0;
    gguf::GateActivation activation = gguf::GateActivation::Silu; // GateProduct only
    // A BF16 Store product that reads the caller's quantized_x may run on this branch of the
    // capture (gguf_vector_project), which the caller joins before it reads `out`; otherwise it
    // runs in line.
    GraphBranch* branch = nullptr;
};

// What a workspace query needs of a product: its format and [rows, k]. A gather of the input
// (Weight::input_columns) is assumed wherever it can cost bytes.
struct GgufShape {
    QType qtype       = QType::GGUF_Q8_0;
    std::int32_t rows = 0;
    std::int32_t k    = 0;
    // The product stores every row of its output, unscaled: an STQ one then takes no FP32 plane.
    bool whole = false;
};

// Transient bytes gguf_project needs for these products (one K) at every width in
// [min_tokens, max_tokens].
[[nodiscard]] std::size_t gguf_project_workspace_bytes(std::span<const GgufShape> shapes,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens);

// Within a scope on the calling thread, a gguf_project or gguf_swiglu of more than
// gguf::vector_columns and at most gguf::kWideVectorColumns columns takes the vector kernel's wide
// form, which gives every column the bits of a call of that column alone (a decode step), in place of
// the matrix kernel: an exact verification of many drafts. Every block type but PTQ1_0. A Q6 weight
// of a shape with a table takes a form of its one-column route there (linear_columns_alone), and a
// Q8 weight the rows kernel.
class GgufColumnsAlone {
public:
    explicit GgufColumnsAlone(bool on);
    ~GgufColumnsAlone();
    GgufColumnsAlone(const GgufColumnsAlone&)            = delete;
    GgufColumnsAlone& operator=(const GgufColumnsAlone&) = delete;

private:
    bool previous_;
};
[[nodiscard]] bool gguf_columns_alone();

// A matrix with a multiplier of its own (Weight::multiplier) multiplies its sums by it before the
// epilogue, here and in the functions below that take a Weight.
//
// Runs every product against one BF16 activation x [K,T], quantizing x once per activation layout
// (and once more per distinct input gather). A caller that already holds x's vector activation
// (gguf::quantize_vector_activation of x without a gather, transposed where
// gguf::vector_activation_transposed says so for the first product's type at T) passes it as
// `quantized_x`; up to the products' gguf::vector_columns the products without a gather that read
// that form then read it instead of a new one.
void gguf_project(const Tensor& x, std::span<const GgufProduct> products,
                  WorkspaceArena& workspace, cudaStream_t stream,
                  const void* quantized_x = nullptr);

// One product of gguf_vector_project: `weight` times a planar vector activation
// (gguf::quantize_vector_activation, transposed where gguf::vector_activation_transposed says so)
// into `out`.
struct GgufVectorProduct {
    const Weight* weight   = nullptr;
    const void* activation = nullptr;
    gguf::VectorOutput out;
    GraphBranch* branch = nullptr; // a Store product's branch, as GgufProduct::branch
};

// gguf::vector_product for each product, t <= gguf::vector_columns of each: the stored products
// between two whose epilogue reads an output (Accumulate, or a GateProduct's gate plane, which an
// earlier product may write) run in any order, those of one block type, K and row size sharing
// launches (up to gguf::kMaxVectorJobs), and on a capturing stream of an sm_90+ device each such
// group is a parallel branch of the graph; a product whose epilogue reads an output runs alone,
// after the ones before it. No product reads another's output as its activation. The products with
// a `branch` are forked onto it (GraphBranch::fork) after the others, from the dependencies the
// stream had at the call, so on a capturing stream the others' successors do not wait for them.
void gguf_vector_project(std::span<const GgufVectorProduct> products, std::int32_t t,
                         cudaStream_t stream);

// `quantized_x`: x's vector activation, as gguf_project takes it.
void gguf_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                 cudaStream_t stream, const void* quantized_x = nullptr);
// `quantized_x`: x's vector activation, as gguf_project takes it.
void gguf_linear_add(const Tensor& x, const Weight& w, Tensor& residual,
                     WorkspaceArena& workspace, cudaStream_t stream,
                     const void* quantized_x = nullptr);

// out = act(gate x) * (up x), act SiLU unless `activation` says GELU (tanh). `up` null means
// `gate` is one [gate; up] parent of 2 * out rows.
// `quantized_x`: x's vector activation, as gguf_project takes it.
void gguf_swiglu(const Tensor& x, const Weight& gate, const Weight* up, Tensor& out,
                 WorkspaceArena& workspace, cudaStream_t stream,
                 gguf::GateActivation activation = gguf::GateActivation::Silu,
                 const void* quantized_x = nullptr);
// `up` null: `gate` is the one [gate; up] parent.
[[nodiscard]] std::size_t gguf_swiglu_workspace_bytes(const GgufShape& gate, const GgufShape* up,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens);

// Gather of token-table rows: out[:, i] = W[ids[i], :] as BF16.
void gguf_embedding(const Weight& table, const Tensor& ids, Tensor& out, cudaStream_t stream);

// Rows ids[0, n) of a table in any format of block_product_format, `stride` values apart: a GGUF or
// BF16 table's values exact in FP32, an STQ one's turned back out of its basis, or either in BF16.
void table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, float* out,
                std::int64_t stride, cudaStream_t stream);
void table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, __nv_bfloat16* out,
                std::int64_t stride, cudaStream_t stream);

} // namespace ninfer::ops::detail
