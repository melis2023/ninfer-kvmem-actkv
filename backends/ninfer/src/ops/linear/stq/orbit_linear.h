#pragma once

// Products of OrbitQuant's STQ matrices (QType::STQ*_ROW_BF16 in QuantLayout::TrellisTiles) through
// its library, orbitquant_stq. A product turns the BF16 activation into the matrix's basis (its
// RPBH rotations), quantizes it to INT8 with one scale per column and multiplies the tiles, whose
// weights the kernels decode in registers to INT8:
//
//   y[n] = norm[n] / sqrt(K) * int8_scale(bits) * scale(x) * sum_k code(w)[n, k] * code(x)[k]
//
// This is the format's own arithmetic, as OrbitQuant runs it, so it happens whatever the Use's
// policy says. The sums are integers: a column has the same bits in a call of any width.
// The library picks the kernel and the shape of its blocks from the call and the card: integer dot
// products for one column, INT8 tensor cores for more from compute capability 7.5 on, on Volta its
// FP16 ones above 32 columns where they are faster, and dot products elsewhere. A rotation whose
// column does not fit the shared memory of a block runs in parts, a few long columns in those of
// orbit_long_rows.h, one whose Hadamard block does not fit in the kernels of orbit_long_block.h.
// The library multiplies matrices of 2, 3, 4 and 5 bits; those of the other widths run in the
// kernels of the STQ experts (ops::stq_matrix_rows), whose arithmetic is the same.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

// Columns that are rotated at a time and share one FP32 plane where the epilogue needs one, and
// those that share one quantized activation: four times as many up to 8,192 inputs, whose buffers
// then take 40 MiB at most. The workspace of a call stops growing there.
inline constexpr std::int32_t kOrbitPlaneColumns = 512;

[[nodiscard]] constexpr std::int32_t orbit_columns(std::int32_t k) {
    return k <= 8192 ? 4 * kOrbitPlaneColumns : kOrbitPlaneColumns;
}

// One matrix and where its rows land. `out` names column 0; its `scale` and gate are not read.
struct OrbitProduct {
    const Weight* weight = nullptr;
    gguf::VectorOutput out;
};

// Transient bytes of a call of up to max_tokens columns over K inputs. `rows` is the height of the
// FP32 plane: the largest matrix whose product accumulates or fills a part of an output's rows,
// both rows of a gate and up parent, 0 without either.
[[nodiscard]] std::size_t orbit_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                std::int32_t max_tokens);

// The factor of an STQ product beside its column's scale and its row's norm.
[[nodiscard]] float orbit_factor(QType format, std::int32_t k, float code_scale);

// `columns` BF16 columns of x [columns, K] in the basis: INT8 codes [columns, K] and one FP32 scale
// a column. `rotated` holds BF16 [columns, K] between two rounds and may be null for one. `turned`
// has orbit_parts_bytes(K, columns) for calls that share out a long column's parts, or is null.
void orbit_quantize(const void* x, const RpbhInput& basis, std::int32_t k, std::int32_t columns,
                    void* rotated, std::int8_t* codes, float* scales, cudaStream_t stream,
                    void* turned = nullptr);

// Every product against one BF16 activation [K,T], quantized once for consecutive weights of one
// input basis.
void orbit_project(const Tensor& x, std::span<const OrbitProduct> products,
                   WorkspaceArena& workspace, cudaStream_t stream);

// out = W x, BF16 or FP32.
void orbit_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream);
// residual += W x, rounded once.
void orbit_linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& workspace,
                      cudaStream_t stream);
// out = act(gate x) * (up x), rounded once; the weight is one [gate; up] parent.
void orbit_swiglu(const Tensor& x, const Weight& gate_up, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream,
                  gguf::GateActivation activation = gguf::GateActivation::Silu);

} // namespace ninfer::ops::detail
