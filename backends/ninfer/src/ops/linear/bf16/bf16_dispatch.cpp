#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_shapes_unified.h"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/linear/common/route_table.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
};
constexpr std::array kUnifiedShapes{
    ShapeEntry{14336, 5120, unified::select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, unified::select_bf16_n5120_k6144},
    ShapeEntry{256, 5120, unified::select_bf16_n256_k5120},
};
} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    const bool unified =
        linear_route_table(LinearRouteFamily::Bf16, t) == LinearRouteTable::Unified;
    for (const auto& entry : unified ? kUnifiedShapes : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    // Shapes without a specialised kernel (for example a full-precision vocab head) fall back to the
    // general runtime-shape GEMM.
    return select_bf16_general_launch(t);
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    // An FP32 result takes the runtime-shape GEMM whatever the shape.
    const Bf16Launch launch = out.dtype == DType::FP32
                                  ? select_bf16_general_launch(x.ne[1])
                                  : select_bf16_launch(weight.n, weight.k, x.ne[1], policy);
    launch(x, weight, out, stream);
}

bool bf16_dispatch_vector(const Tensor& x, const Weight& weight, const Tensor& out,
                          LinearPolicy policy) {
    return bf16_general_vector(x, weight) &&
           (out.dtype == DType::FP32 ||
            (out.dtype == DType::BF16 &&
             select_bf16_launch(weight.n, weight.k, x.ne[1], policy) ==
                 select_bf16_general_launch(x.ne[1])));
}

bool bf16_dispatch_vector_columns(const Weight& weight, std::int32_t columns) {
    for (std::int32_t t = 1; t <= columns; ++t) {
        if (select_bf16_a16_launch(weight.n, weight.k, t) != select_bf16_general_launch(t)) {
            return false;
        }
    }
    return columns > 0 && bf16_general_vector_columns(weight, columns);
}
} // namespace ninfer::ops::detail
