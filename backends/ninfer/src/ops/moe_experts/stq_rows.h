#pragma once

// Routed-expert products over OrbitQuant's STQ rows (QType::STQ*_ROW_BF16 in
// QuantLayout::TrellisTiles) for the pairs a routing groups by expert (gguf::MoeRouting).
//
// An expert's `rows` x K matrix is its 16 x 16 tiles, sixteen rows' together, and one BF16 norm a
// row; the experts of a layer may differ in width. Its input is a column of the experts' basis
// (Weight::rpbh): the column's RPBH rotation as INT8 codes with one FP32 scale. For every pair p of
// an active expert e
//
//   out[p][r] = ((sum_j code(W_e)[r][j] * codes[p / x_div][j]) * scales[p / x_div] * norm_e[r])
//               * factor
//
// in FP32, factor = int8_scale(width of e) / sqrt(K) * code_scale: the arithmetic and the bits of
// ops::detail::orbit_linear on that expert. The sum is an integer, so a pair's row does not depend
// on the call's other pairs or on the route. Other pairs' rows of out are left as they are. The
// call says whether out holds that value or a function of it in BF16 (StqRowsOut).
//
// Every width of the format runs. 1.5, 1.75, 2, 2.5, 3, 4 and 5 bits have decoders of their own;
// the others, and all experts of a layer that has one of them, share a slower decoder that takes
// the width from the call.
//
// Three routes, whose kernels decode the weights as they multiply:
//  - simt (every card): a block a (16 rows, expert), four pairs at a time, each decoding the rows.
//  - wide (every card): a block a (32 rows, 64 pairs of an expert), decoding the rows once.
//  - mma (sm_75 and newer): a block a (128 rows, 64 pairs of an expert) on tensor cores.
// The device profile's key "moe_stq_rows" names the route of a call of `pairs` pairs. Without an
// answer, calls of kStqRowsMmaPairs pairs or more take mma where the card has tensor cores, and
// calls of kStqRowsWidePairs or more wide elsewhere.

#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ops/linear/gguf/ggml_bridge_args.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace orbitquant::stq::cuda {
struct AnyWidth;
} // namespace orbitquant::stq::cuda

namespace ninfer::ops {

inline constexpr int kStqRowsMmaPairs  = 1024;
inline constexpr int kStqRowsWidePairs = 2048;
// One matrix fills every block of 64 columns but the last, so its calls leave simt early.
inline constexpr int kStqMatrixSimtColumns = 8;

enum class StqRowsRoute : std::uint8_t { Simt, Wide, Mma };

// What a product's value becomes in its output: itself in FP32, rounded to BF16, or clamped_relu2
// of it (ops/common/clamped_relu2.h) rounded to BF16.
enum class StqRowsOut : std::uint8_t { Fp32, Bf16, ClampedRelu2 };

// The route a call of `pairs` pairs takes on the current device.
[[nodiscard]] StqRowsRoute stq_rows_route(int pairs);

// The formats of a layer's experts on the current device: one for all, or a table by expert.
class StqExpertWidths {
public:
    StqExpertWidths() = default;
    explicit StqExpertWidths(std::span<const QType> formats); // by expert

    // stq_width of every expert's format, or 0 where they differ and table() holds each one's.
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] const std::uint8_t* table() const noexcept {
        return static_cast<const std::uint8_t*>(table_.p);
    }

    // Whether every width has a decoder of its own (orbitquant::stq::has_own_code).
    [[nodiscard]] bool own_code() const noexcept { return own_code_; }

    // Every expert's decoder constants, where the widths differ and one has no decoder of its own.
    [[nodiscard]] const orbitquant::stq::cuda::AnyWidth* any() const noexcept {
        return static_cast<const orbitquant::stq::cuda::AnyWidth*>(any_.p);
    }

private:
    int width_     = 0;
    bool own_code_ = true;
    DeviceBuffer table_, any_;
};

// The experts' matrices by expert: the tiles (4-byte aligned) and the BF16 norms of the rows, as
// addresses or, with `offsets`, as the bytes from the expert's tiles to its norms.
struct StqExpertBank {
    const void* const* tiles      = nullptr;
    const void* const* norms      = nullptr;
    const StqExpertWidths* widths = nullptr;
    bool offsets                  = false;
};

// The input columns of a call in the experts' basis.
struct StqExpertInput {
    const std::int8_t* codes = nullptr; // [columns][k]
    const float* scales      = nullptr; // [columns]
};

// `factor` for rows of `format` over k values.
[[nodiscard]] float stq_expert_factor(QType format, int k, const RpbhInput& basis);

// Bytes of stq_expert_input's workspace for `columns` columns of k values, a multiple of 256.
[[nodiscard]] std::size_t stq_expert_input_bytes(int columns, int k, const RpbhInput& basis);

// Rotates and quantizes the BF16 rows x [columns][k] into `workspace` (256-byte aligned).
[[nodiscard]] StqExpertInput stq_expert_input(const __nv_bfloat16* x, int columns, int k,
                                              const RpbhInput& basis, void* workspace,
                                              cudaStream_t stream);

// `rows` rows an expert over k values, both whole tiles. A routing of `active` alone gives the
// expert of each of max_active == pairs pairs, -1 for none: no grouping, for pairs of which no two
// share an expert.
void stq_expert_rows(const StqExpertBank& bank, int rows, int k, const RpbhInput& basis,
                     const gguf::MoeRouting& routing, int max_active, int pairs,
                     const StqExpertInput& x, int x_div, void* out, StqRowsOut form,
                     cudaStream_t stream);

// The rows of one matrix of any STQ width for `columns` columns of its basis, out [columns][w.n]
// BF16 or FP32: the kernels above with the matrix as the only expert. ops::detail::orbit_linear
// calls it for the widths that the library's own product does not take.
void stq_matrix_rows(const Weight& w, const StqExpertInput& x, int columns, void* out, bool bf16,
                     cudaStream_t stream);

} // namespace ninfer::ops
