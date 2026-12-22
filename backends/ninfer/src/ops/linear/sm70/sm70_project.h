#pragma once

// sm_70 wide projections of any dense weight format (sm70_dequantize.h) through the FP16 cuBLAS
// route of sm70_gemm.h, with the epilogues the fused Linear Ops need: a parent's row ranges stored
// into or added onto BF16 planes, and SwiGLU over a [gate; up] pair. Callers gate on
// sm70::takes(tokens) && sm70::dequantizable(weight).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear_policy.h"
#include "ops/linear/sm70/sm70_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail::sm70 {

// Parent rows [row_begin, row_begin + rows) land at destination rows from row_offset of a BF16
// plane with `leading` rows per column: stored, or added onto (the residual epilogue). With `fp32`
// set they land unrounded in that FP32 plane instead (a tensor-parallel rank's partial sum).
struct Destination {
    __nv_bfloat16* data     = nullptr;
    std::int32_t leading    = 0;
    std::int32_t row_offset = 0;
    std::int32_t row_begin  = 0;
    std::int32_t rows       = 0;
    bool accumulate         = false;
    float* fp32             = nullptr;
};

inline constexpr int kMaxDestinations = 4;

// The columns a wide call converts and multiplies at once: every prompt chunk in one pass, a
// Vision item's patches in several, which bounds its FP16 activations and FP32 product plane.
inline constexpr std::int32_t kWideColumns = 8192;

// The activations of one call in FP16 (or, for the small-T route's direct widths, as the caller's
// BF16 plane) and the slab scratch every parent of up to `max_rows` rows shares. A wide call of
// more than kWideColumns columns keeps its BF16 plane and converts each pass's columns into `pass`.
struct Activation {
    const __half* data        = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    __half* pass              = nullptr;
    // The small-T route's flags of its FP16 plane: nonzero for each 64-value chunk of a column
    // holding a value beyond FP16 ([T][k / 64]; sm70_small.h).
    const std::uint8_t* beyond_chunks = nullptr;
    std::int32_t k            = 0;
    std::int32_t tokens       = 0;
    std::int32_t max_rows     = 0;
    void* scratch             = nullptr;
    // The integer route's quantized form (sm70_integer.h), when the call takes it.
    const std::int8_t* codes      = nullptr;
    const float* code_scales      = nullptr;
    const std::int32_t* code_sums = nullptr;
};

// Workspace of prepare() for parents of at most `max_rows` rows.
[[nodiscard]] std::size_t workspace_bytes(std::int32_t max_rows, std::int32_t k,
                                          std::int32_t tokens);

[[nodiscard]] Activation prepare(const Tensor& x, std::int32_t max_rows, WorkspaceArena& workspace,
                                 cudaStream_t stream);

// Every row of `w` into the destination that takes it (at most kMaxDestinations).
void project(const Activation& x, const Weight& w, std::span<const Destination> destinations,
             cudaStream_t stream);

// out[i, t] = silu(gate_i . x_t) * (up_i . x_t), with gate rows [0, rows) and up rows [rows,
// 2 rows) of one parent (`up` null) or rows of two weights. `out` is BF16 [rows, T].
void swiglu(const Activation& x, const Weight& gate, const Weight* up, Tensor& out,
            cudaStream_t stream);

// --- Both sm_70 routes ------------------------------------------------------------------------
// The wide route above and the small-T one (sm70_small.h) together take every width of a dense
// format on sm_70; the *_for functions pick the one a call's width takes.

// The Ops whose own Turing kernels these routes compete with; a fused kernel of one Op reads its
// codes faster than another's, so each has its own widths.
enum class Product {
    Linear,
    Add,
    SwiGLU,
    Attention,
    Gdn,
};

// The column counts of a format's products that these routes take on the current device: [first,
// last] without [gap_first, gap_last] (none where gap_last is 0). Pascal and Volta take every one.
// Turing takes the widths where FP16 products beat the Op's own routes, as measured: emulated BF16
// tensor products, and the integer prompt routes of Q4 and Q5.
struct Band {
    std::int32_t first     = 0;
    std::int32_t last      = 0;
    std::int32_t gap_first = 0;
    std::int32_t gap_last  = 0;

    [[nodiscard]] bool contains(std::int32_t tokens) const {
        return first > 0 && tokens >= first && tokens <= last &&
               (tokens < gap_first || tokens > gap_last);
    }
};

[[nodiscard]] Band band(QType format, Product product);

// The larger of taken(lo, hi) over the widths of [min_tokens, max_tokens] in the band and
// others(lo, hi) over the widths outside it.
template <class Taken, class Others>
[[nodiscard]] std::size_t over_band(const Band& band, std::int32_t min_tokens,
                                    std::int32_t max_tokens, Taken&& taken, Others&& others) {
    if (band.first <= 0) { return others(min_tokens, max_tokens); }
    std::size_t bytes = 0;
    const auto part   = [&](std::int32_t lo, std::int32_t hi, auto&& of) {
        lo = std::max(lo, min_tokens);
        hi = std::min(hi, max_tokens);
        if (lo <= hi) { bytes = std::max<std::size_t>(bytes, of(lo, hi)); }
    };
    part(1, band.first - 1, others);
    if (band.gap_last > 0 && band.gap_first <= band.gap_last) {
        part(band.first, band.gap_first - 1, taken);
        part(band.gap_first, band.gap_last, others);
        part(band.gap_last + 1, band.last, taken);
    } else {
        part(band.first, band.last, taken);
    }
    if (band.last < max_tokens) { part(band.last + 1, max_tokens, others); }
    return bytes;
}

// Whether a dense weight of this format and input width has both routes (whole chunks of the
// small-T route: 128 values for T2, 64 for the other formats).
[[nodiscard]] bool covered_format(QType format, std::int32_t k);
[[nodiscard]] bool covers(const Weight& w, std::int32_t tokens, Product product);

// Whether these routes also take the prompt widths that --prefill-cublas gives the INT8 cuBLAS
// route (w4_cublas_prefill.h): on Pascal and Volta. On Turing the INT8 route is faster there and
// keeps them.
[[nodiscard]] inline bool precedes_int8_prompts() { return enabled(); }

// Workspace over [min_tokens, max_tokens] for parents of up to `max_rows` rows: these routes' over
// the widths of the format's band, the integer route's (sm70_integer.h) included where `policy`
// admits it, and routes(lo, hi), the Op's own routes, over the widths outside it and over those
// where the policy's INT8 prompt route comes first.
template <class Routes>
[[nodiscard]] std::size_t capacity(Product product, QType format, std::int32_t max_rows,
                                   std::int32_t k, std::int32_t min_tokens, std::int32_t max_tokens,
                                   LinearPolicy policy, Routes&& routes);

// The activations of a call; `integer` (sm70::integer_takes for the call's weights) adds the
// integer route's quantized form.
[[nodiscard]] Activation prepare_for(const Tensor& x, std::int32_t max_rows,
                                     WorkspaceArena& workspace, cudaStream_t stream,
                                     bool integer = false);
// The activations of a call no wider than the small-T route's direct widths, which need no
// workspace (callers without an arena check direct_tokens first).
[[nodiscard]] bool direct_tokens(std::int32_t tokens);
[[nodiscard]] Activation prepare_direct(const Tensor& x);
void project_for(const Activation& x, const Weight& w, std::span<const Destination> destinations,
                 cudaStream_t stream);
void swiglu_for(const Activation& x, const Weight& gate, const Weight* up, Tensor& out,
                cudaStream_t stream);

[[nodiscard]] std::size_t covered_bytes(QType format, std::int32_t max_rows, std::int32_t k,
                                        std::int32_t min_tokens, std::int32_t max_tokens,
                                        LinearPolicy policy);

template <class Routes>
std::size_t capacity(Product product, QType format, std::int32_t max_rows, std::int32_t k,
                     std::int32_t min_tokens, std::int32_t max_tokens, LinearPolicy policy,
                     Routes&& routes) {
    if (!covered_format(format, k)) { return routes(min_tokens, max_tokens); }
    const std::size_t bytes = over_band(
        band(format, product), min_tokens, max_tokens,
        [&](std::int32_t lo, std::int32_t hi) {
            return covered_bytes(format, max_rows, k, lo, hi, policy);
        },
        routes);
    return allows_cublas_prefill(policy) && !precedes_int8_prompts()
               ? std::max<std::size_t>(bytes, routes(min_tokens, max_tokens))
               : bytes;
}

} // namespace ninfer::ops::detail::sm70
