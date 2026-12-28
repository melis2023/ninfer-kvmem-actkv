#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_vector.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q4/fractional.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_gemm.h"
#include "ops/linear/sm70/sm70_integer.h"
#include "ops/linear/sm70/sm70_project.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/t2/t2_a8.h"
#include "ops/linear/t2/t2_dispatch.h"
#include "ops/linear/t5/t5_project.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {

using detail::sm70::Product;
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

// The integer-A8 policies reach a plain linear for T2 weights, whose integer prefill route lives
// here rather than in a fused op; every other format's dispatcher treats them as A16.
void validate_linear_policy(LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("linear: invalid compute policy");
    }
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy, std::optional<std::int32_t> row = std::nullopt) {
    if (x.dtype != DType::BF16 ||
        (out.dtype != DType::BF16 && !(out.dtype == DType::FP32 && linear_writes_fp32(w.qtype)))) {
        throw std::invalid_argument("linear: x must be BF16 and out BF16 (or FP32 for BF16, GGUF, "
                                    "row-split Q4/Q5/Q6/Q8/T2, FP8, NVFP4 and fractional Q4 weights)");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (w.output_rows != nullptr && !is_gguf(w.qtype)) {
        throw std::invalid_argument("linear: an output-row gather needs a GGUF weight");
    }
    if (row && (*row < 0 || *row > out.ne[0] || w.n > out.ne[0] - *row)) {
        throw std::invalid_argument("linear_together: rows outside out");
    }
    if (x.ne[0] != w.k || (!row && out.ne[0] != w.n) || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

// The sm_70 routes take every dense format, into BF16 or an FP32 partial sum; they are this Op's
// only routes that read the panel layout. Without an arena, the widths that need none. The NVFP4
// int8 family is excluded: that policy is the caller telling this Op which kernels it wants, and
// sm_70's FP16 route is not one of them.
bool sm70_route(const Tensor& x, const Weight& w, LinearPolicy policy,
                const WorkspaceArena* workspace) {
    // A GGUF weight under detail::GgufColumnsAlone keeps the vector kernel's bits; an output-row
    // gather is read by the vector kernels only.
    if (w.output_rows != nullptr || (is_gguf(w.qtype) && w.qtype != QType::GGUF_PTQ1_0 &&
                                     detail::gguf_columns_alone() &&
                                     x.ne[1] <= gguf::kWideVectorColumns)) {
        return false;
    }
    return policy != LinearPolicy::AllowNvfp4Int8 &&
           detail::sm70::covers(w, x.ne[1], Product::Linear) &&
           (workspace != nullptr || detail::sm70::direct_tokens(x.ne[1]));
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream,
                     const void* vector_input = nullptr) {
    if (is_fractional_q4(w.qtype)) {
        detail::fractional_q4(x, w, out, policy, workspace, stream);
        return;
    }
    if (is_stq(w.qtype)) {
        if (workspace == nullptr) {
            throw std::invalid_argument("linear: an STQ weight needs the workspace overload");
        }
        detail::orbit_linear(x, w, out, *workspace, stream);
        return;
    }
    if (sm70_route(x, w, policy, workspace)) {
        detail::sm70::Destination all{nullptr, w.n, 0, 0, w.n, false};
        if (out.dtype == DType::FP32) {
            all.fp32 = static_cast<float*>(out.data);
        } else {
            all.data = static_cast<__nv_bfloat16*>(out.data);
        }
        if (workspace == nullptr) {
            detail::sm70::project_for(detail::sm70::prepare_direct(x), w, {&all, 1}, stream);
            return;
        }
        auto scope            = workspace->scope();
        const auto activation = detail::sm70::prepare_for(
            x, w.n, *workspace, stream, detail::sm70::integer_takes(w, x.ne[1], policy));
        detail::sm70::project_for(activation, w, {&all, 1}, stream);
        return;
    }
    if (is_gguf(w.qtype)) {
        if (workspace == nullptr) {
            throw std::invalid_argument("linear: a GGUF weight needs the workspace overload");
        }
        detail::gguf_linear(x, w, out, *workspace, stream, vector_input);
        return;
    }
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        detail::q8_dispatch(x, w, out, policy, stream);
        return;
    case QType::T2_G128_FP16:
        if (workspace != nullptr && (out.dtype == DType::BF16 || out.dtype == DType::FP32) &&
            detail::t2_a8_admits(policy) && detail::t2_a8_supported(w, x.ne[1])) {
            detail::t2_a8_linear(x, w, out, *workspace, stream);
            return;
        }
        detail::t2_dispatch(x, w, out, policy, stream);
        return;
    case QType::T5_G128_FP16: {
        Tensor* outputs[]{&out};
        detail::t5_project(x, w, outputs, false, policy, workspace, stream);
        return;
    }
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP32:
    case QType::INT32:
    default:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

std::size_t linear_route_workspace_bytes(QType qtype, std::int32_t output_rows,
                                         std::int32_t input_rows, LinearPolicy policy,
                                         std::int32_t min_tokens, std::int32_t max_tokens) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::T2_G128_FP16:
        (void)detail::select_t2_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_t2_launch(output_rows, input_rows, max_tokens, policy);
        return detail::t2_a8_workspace_bytes(output_rows, input_rows, policy, max_tokens);
    case QType::T5_G128_FP16:
        if (output_rows <= 0) {
            throw std::invalid_argument("linear workspace: T5 rows must be positive");
        }
        return detail::t5_workspace_capacity_bytes(policy, input_rows, max_tokens);
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::FP32:
    case QType::INT32:
    default:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}


} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    if (is_fractional_q4(qtype)) {
        detail::validate_fractional_q4(output_rows, input_rows, policy);
        return policy == LinearPolicy::AllowA8Int && qtype == QType::FRACTIONAL_Q4_G256_MMA
                   ? detail::fractional_q4_int8_bytes(input_rows, max_tokens)
                   : 0;
    }
    if (is_stq(qtype)) { return detail::orbit_workspace_bytes(0, input_rows, max_tokens); }
    if (is_gguf(qtype)) {
        const detail::GgufShape shape{qtype, output_rows, input_rows};
        return detail::gguf_project_workspace_bytes({&shape, 1}, min_tokens, max_tokens);
    }
    const auto routes = [&](std::int32_t lo, std::int32_t hi) {
        return linear_route_workspace_bytes(qtype, output_rows, input_rows, policy, lo, hi);
    };
    // Every width of a dense format takes an sm_70 route there, except the NVFP4 int8 family.
    if (policy == LinearPolicy::AllowNvfp4Int8) { return routes(min_tokens, max_tokens); }
    return detail::sm70::capacity(Product::Linear, qtype, output_rows, input_rows, min_tokens,
                                  max_tokens, policy, routes);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream, const void* vector_input) {
    validate_linear_semantics(x, w, out, policy);
    dispatch_linear(x, w, out, policy, &workspace, stream, vector_input);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

void linear_together(const Tensor& x, std::span<const LinearInto> list, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    std::vector<detail::Bf16VectorProduct> vectors;
    std::vector<detail::Q8RowsProduct> q8_rows;
    // The GGUF problems without an input gather, grouped by block type and by whether their rows
    // are whole 128-row tiles (the matrix kernels' condition): each group runs as one gguf_project,
    // which quantizes x once for all of its products and needs no more workspace than the group's
    // largest problem alone.
    std::vector<std::vector<detail::GgufProduct>> gguf;
    const bool sm70_gguf = current_device_volta() && detail::sm70::takes(x.ne[1]);
    for (const LinearInto& into : list) {
        const Weight& w = *into.weight;
        validate_linear_semantics(x, w, *into.out, into.policy, into.row);
        const bool part = into.row != 0 || into.out->ne[0] != w.n;
        if (w.qtype == QType::BF16 && !sm70_route(x, w, into.policy, &workspace) &&
            detail::bf16_dispatch_vector(x, w, *into.out, into.policy)) {
            vectors.push_back({.weight = into.weight, .out = into.out, .row = into.row});
            continue;
        }
        if (w.qtype == QType::Q8_G32_FP16 && !sm70_route(x, w, into.policy, &workspace) &&
            detail::q8_rows_route(w, x.ne[1]) &&
            (into.out->dtype == DType::BF16 || detail::q8_tile_route(w, x.ne[1])) &&
            (q8_rows.empty() || (q8_rows.front().weight->padded_shape[1] == w.padded_shape[1] &&
                                 q8_rows.front().out->dtype == into.out->dtype))) {
            q8_rows.push_back({.weight = into.weight, .out = into.out, .row = into.row});
            continue;
        }
        // An output-row gather takes the vector kernels at any width, which a product sharing its
        // call would then take too: it runs alone.
        const bool stq = is_stq(w.qtype);
        if ((stq || (is_gguf(w.qtype) && !sm70_gguf)) && w.input_columns == nullptr &&
            w.output_rows == nullptr && !sm70_route(x, w, into.policy, &workspace)) {
            detail::GgufProduct product{.weight = &w, .out = into.out, .row = into.row};
            if (into.out->dtype == DType::FP32) {
                product.f32      = static_cast<float*>(into.out->data);
                product.f32_rows = into.out->ne[0];
            }
            const auto group = std::find_if(gguf.begin(), gguf.end(), [&](const auto& g) {
                const Weight& first = *g.front().weight;
                // STQ matrices of any width share x: it is turned and quantized once a basis.
                if (stq || is_stq(first.qtype)) { return stq && is_stq(first.qtype); }
                return first.qtype == w.qtype && (first.n % 128 == 0) == (w.n % 128 == 0);
            });
            if (group == gguf.end()) {
                gguf.push_back({product});
            } else {
                group->push_back(product);
            }
            continue;
        }
        if (part) {
            auto scope         = workspace.scope();
            const auto element = dtype_size(into.out->dtype);
            Tensor rows        = workspace.alloc(into.out->dtype, {w.n, x.ne[1]});
            dispatch_linear(x, w, rows, into.policy, &workspace, stream);
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<std::byte*>(into.out->data) + std::size_t(into.row) * element,
                std::size_t(into.out->ne[0]) * element, rows.data, std::size_t(w.n) * element,
                std::size_t(w.n) * element, x.ne[1], cudaMemcpyDeviceToDevice, stream));
            continue;
        }
        dispatch_linear(x, w, *into.out, into.policy, &workspace, stream);
    }
    for (const auto& group : gguf) { detail::gguf_project(x, group, workspace, stream); }
    if (q8_rows.size() == 1 && q8_rows.front().out->ne[0] == q8_rows.front().weight->n) {
        dispatch_linear(x, *q8_rows.front().weight, *q8_rows.front().out, LinearPolicy::A16Only,
                        &workspace, stream);
    } else if (!q8_rows.empty()) {
        const bool tiles = detail::q8_tile_route(*q8_rows.front().weight, x.ne[1]);
        tiles ? detail::launch_q8_a16_tiles(x, q8_rows, stream)
              : detail::launch_q8_a16_rows_together(x, q8_rows, stream);
    }
    if (!vectors.empty()) { detail::bf16_general_vector_together(x, vectors, stream); }
}

bool linear_columns_alone(const Weight& w, std::int32_t columns) {
    return linear_columns_together(w, columns) &&
           (w.qtype != QType::Q8_G32_FP16 || !detail::q8_tile_route(w, columns));
}

bool linear_columns_together(const Weight& w, std::int32_t columns) {
    if (columns <= 0 || detail::sm70::covers(w, columns, Product::Linear)) { return false; }
    switch (w.qtype) {
    case QType::Q8_G32_FP16:
        return detail::q8_rows_route(w, columns);
    case QType::BF16:
        return detail::bf16_dispatch_vector_columns(w, columns);
    default:
        return false;
    }
}

bool linear_writes_fp32(QType format) noexcept {
    switch (format) {
    case QType::BF16:
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q8_G32_FP16:
    case QType::T2_G128_FP16:
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::NVFP4:
    case QType::FRACTIONAL_Q4_G256:
    case QType::FRACTIONAL_Q4_G256_MMA:
        return true;
    default:
        return is_gguf(format) || is_stq(format);
    }
}

GgufVectorInput gguf_vector_input(const Weight& w, std::int32_t tokens) {
    if (!is_gguf(w.qtype) || tokens <= 0 || w.input_columns != nullptr ||
        (current_device_volta() && detail::sm70::takes(tokens))) {
        return GgufVectorInput::None;
    }
    const gguf::GgmlType type = detail::gguf_type(w.qtype);
    if (tokens > gguf::vector_columns(type)) { return GgufVectorInput::None; }
    return gguf::vector_activation_transposed(type, tokens) ? GgufVectorInput::Transposed
                                                            : GgufVectorInput::Planar;
}

LinearShareUnits linear_share_units(QType format) noexcept {
    switch (format) {
    case QType::T2_G128_FP16:
        return {32, detail::kT2RuntimeShapeK};
    case QType::T5_G128_FP16:
        return {1, 1024};
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::kFp8ShareUnits;
    case QType::FRACTIONAL_Q4_G256:
    case QType::FRACTIONAL_Q4_G256_MMA:
        return {16, 256};
    case QType::NVFP4:
        return detail::kNvfp4ShareUnits;
    default:
        return {};
    }
}

} // namespace ninfer::ops
