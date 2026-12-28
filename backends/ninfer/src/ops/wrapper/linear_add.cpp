#include "core/layout.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/residual_add.h"

#include "ops/linear_add/bf16/bf16_linear_add_plan.h"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_gemm.h"
#include "ops/linear/sm70/sm70_integer.h"
#include "ops/linear/sm70/sm70_project.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/t2/t2_a8.h"
#include "ops/linear/t5/t5_project.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan.h"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "ops/linear_add/q4/q4_linear_add_dispatch.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_add/q8/q8_linear_add_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ops/linear_swiglu/q4a8/q4a8_linear_swiglu.h"
#include "ops/linear_swiglu/q4cublas/cublas_prefill_gate.h"
#include "ops/linear_swiglu/q4cublas/w4_cublas_prefill.h"

namespace ninfer::ops {

using detail::sm70::Product;
namespace {

void require_tensor(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t columns,
                    const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != columns || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || t.data == nullptr) {
        throw std::invalid_argument(std::string("linear_add: invalid ") + name);
    }
}

void require_q4(const Weight& w) {
    if (w.qtype != QType::Q4_G64_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q4_G64_FP16 row-split");
    }
}

void require_q5(const Weight& w) {
    if (w.qtype != QType::Q5_G64_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 64 || w.group != 64 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh == nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q5_G64_FP16 row-split");
    }
}

void require_q8(const Weight& w) {
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit ||
        w.scale_dtype != DType::FP16 || w.group_size != 32 || w.group != 32 ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.qdata == nullptr ||
        w.qhigh != nullptr || w.scales == nullptr) {
        throw std::invalid_argument("linear_add: weight must be Q8_G32_FP16 row-split");
    }
}

void require_bf16(const Weight& w) {
    if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous || w.qdata == nullptr) {
        throw std::invalid_argument("linear_add: weight must be contiguous BF16");
    }
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    return lhs_begin < rhs_begin + rhs.bytes() && rhs_begin < lhs_begin + lhs.bytes();
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::AllowA8Int:
    case LinearPolicy::AllowA8IntDecode:
    case LinearPolicy::AllowNvfp4Int8:
    // The cuBLAS prefill route is registered only for linear_swiglu and linear_add. Everywhere else
    // this policy means exactly what AllowA8Int means, and is accepted rather than rejected so that
    // one engine-wide setting does not have to be threaded per Op.
    case LinearPolicy::AllowPrefillCublas:
        return;
    }
    throw std::invalid_argument("linear_add: invalid compute policy");
}

// Q4 and Q5 share the integer and cuBLAS prefill routes at the two registered shapes; a16 is the
// format's own A16 reservation.
std::size_t grouped_integer_workspace_bytes(std::size_t a16, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    const bool integer_shape = output_rows == 5120 && (input_rows == 17408 || input_rows == 6144);
    if (!allows_a8_int(policy) || !integer_shape) { return a16; }
    // See linear_swiglu: an interval the cuBLAS route takes any width of reserves for it from the
    // narrowest such width, on top of the integer routes it admits as well.
    if (allows_cublas_prefill(policy)) {
        const std::size_t integer = grouped_integer_workspace_bytes(
            a16, output_rows, input_rows, LinearPolicy::AllowA8Int, min_tokens, max_tokens);
        const std::int32_t first = detail::cublas_prefill_first_width(
            *detail::cublas_linear_add_family(input_rows), min_tokens, max_tokens);
        if (first == 0) { return integer; }
        return std::max(integer, detail::w4_cublas_prefill_workspace_capacity_bytes(
                                     output_rows, input_rows, first, max_tokens));
    }
    if (min_tokens == max_tokens) {
        return detail::a8_add_tokens_supported(min_tokens)
                   ? detail::a8_add_workspace_capacity_bytes(input_rows, min_tokens, max_tokens)
                   : a16;
    }
    return std::max(a16,
                    detail::a8_add_workspace_capacity_bytes(input_rows, min_tokens, max_tokens));
}

} // namespace

std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                std::int32_t input_rows, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    return linear_add_workspace_capacity_bytes(qtype, output_rows, input_rows,
                                               LinearPolicy::A16Only, min_tokens, max_tokens);
}

namespace {

std::size_t linear_add_route_workspace_bytes(QType qtype, std::int32_t output_rows,
                                             std::int32_t input_rows, LinearPolicy policy,
                                             std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear_add workspace: invalid token interval");
    }
    if (is_gguf(qtype)) {
        const detail::GgufShape shape{qtype, output_rows, input_rows};
        return detail::gguf_project_workspace_bytes({&shape, 1}, min_tokens, max_tokens);
    }
    if (qtype == QType::T5_G128_FP16) {
        if (output_rows <= 0) {
            throw std::invalid_argument("linear_add workspace: T5 rows must be positive");
        }
        return detail::t5_workspace_capacity_bytes(policy, input_rows, max_tokens);
    }
    if (qtype == QType::T2_G128_FP16) {
        (void)linear_workspace_capacity_bytes(qtype, output_rows, input_rows, LinearPolicy::A16Only,
                                              min_tokens, max_tokens);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {output_rows, max_tokens});
        return std::max(layout.peak_bytes(1),
                        detail::t2_a8_workspace_bytes(output_rows, input_rows, policy, max_tokens));
    }
    if (qtype == QType::BF16) {
        (void)detail::bf16_linear_add_select(output_rows, input_rows, min_tokens);
        (void)detail::bf16_linear_add_select(output_rows, input_rows, max_tokens);
        return 0;
    }
    if (qtype == QType::Q4_G64_FP16) {
        (void)detail::select_q4_linear_add(output_rows, input_rows, min_tokens);
        (void)detail::select_q4_linear_add(output_rows, input_rows, max_tokens);
        return grouped_integer_workspace_bytes(0, output_rows, input_rows, policy, min_tokens,
                                               max_tokens);
    }
    if (qtype == QType::Q8_G32_FP16) {
        (void)detail::q8_linear_add_resolve_plan({output_rows, input_rows, input_rows, min_tokens});
        (void)detail::q8_linear_add_resolve_plan({output_rows, input_rows, input_rows, max_tokens});
        return 0;
    }
    if (qtype == QType::Q5_G64_FP16) {
        return grouped_integer_workspace_bytes(
            detail::q5_linear_add_capacity_workspace_bytes(output_rows, input_rows, input_rows,
                                                           min_tokens, max_tokens),
            output_rows, input_rows, policy, min_tokens, max_tokens);
    }
    if (qtype == QType::NVFP4) {
        const bool supported = (output_rows == detail::Nvfp4N5120K6144::kOutputRows &&
                                input_rows == detail::Nvfp4N5120K6144::kInputRows) ||
                               (output_rows == detail::Nvfp4N5120K17408::kOutputRows &&
                                input_rows == detail::Nvfp4N5120K17408::kInputRows);
        if (!supported) {
            throw std::invalid_argument("linear_add workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_linear_add_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                                 min_tokens, max_tokens);
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const bool supported = (output_rows == detail::Fp8N5120K6144::kOutputRows &&
                                input_rows == detail::Fp8N5120K6144::kInputRows) ||
                               (output_rows == detail::Fp8N5120K17408::kOutputRows &&
                                input_rows == detail::Fp8N5120K17408::kInputRows);
        if (!supported) {
            throw std::invalid_argument("linear_add workspace: unsupported FP8 profile");
        }
        return detail::fp8_linear_add_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                               min_tokens, max_tokens);
    }
    throw std::invalid_argument("linear_add workspace: unsupported weight format");
}

} // namespace

std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                std::int32_t input_rows, LinearPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_policy(policy);
    if (is_stq(qtype)) {
        if (min_tokens <= 0 || max_tokens < min_tokens) {
            throw std::invalid_argument("linear_add workspace: invalid token interval");
        }
        return detail::orbit_workspace_bytes(output_rows, input_rows, max_tokens);
    }
    const auto routes = [&](std::int32_t lo, std::int32_t hi) {
        return linear_add_route_workspace_bytes(qtype, output_rows, input_rows, policy, lo, hi);
    };
    // Every width of a dense format takes an sm_70 route there, except the NVFP4 int8 family.
    if (policy == LinearPolicy::AllowNvfp4Int8) { return routes(min_tokens, max_tokens); }
    return detail::sm70::capacity(Product::Add, qtype, output_rows, input_rows, min_tokens,
                                  max_tokens, policy, routes);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, WorkspaceArena& ws,
                cudaStream_t stream) {
    linear_add(x, w, residual_out, LinearPolicy::A16Only, ws, stream);
}

void linear_add(const Tensor& x, const Weight& w, Tensor& residual_out, LinearPolicy policy,
                WorkspaceArena& ws, cudaStream_t stream, const void* vector_input) {
    validate_policy(policy);
    const std::int32_t t = x.ne[1];
    if (t <= 0) { throw std::invalid_argument("linear_add: T must be positive"); }
    require_tensor(x, DType::BF16, w.k, t, "x");
    require_tensor(residual_out, DType::BF16, w.n, t, "residual_out");
    if (overlaps(x, residual_out)) {
        throw std::invalid_argument("linear_add: x and residual_out must not overlap");
    }

    if (is_gguf(w.qtype)) {
        detail::gguf_linear_add(x, w, residual_out, ws, stream, vector_input);
        return;
    }
    if (is_stq(w.qtype)) {
        detail::orbit_linear_add(x, w, residual_out, ws, stream);
        return;
    }

    // --prefill-cublas's route: about 1.9x the integer one at 4096 tokens on an RTX 3090. Below its
    // width gate it loses, because the dequantise pass costs the same whatever the token count. It
    // takes any token count, so unlike the integer route it is not gated on a 128-token tile: an
    // unaligned final chunk is where it is furthest ahead. The device profile places the gate
    // (cublas_prefill_gate.h).
    const auto* cublas_family = detail::cublas_linear_add_family(w.k);
    const bool int8_prompt    = allows_cublas_prefill(policy) && cublas_family != nullptr &&
                                (w.qtype == QType::Q4_G64_FP16 || w.qtype == QType::Q5_G64_FP16) &&
                                w.n == 5120 && detail::cublas_prefill_takes(*cublas_family, t) &&
                                detail::w4_cublas_prefill_supported(w, t);
    if (policy != LinearPolicy::AllowNvfp4Int8 && detail::sm70::covers(w, t, Product::Add) &&
        (!int8_prompt || detail::sm70::precedes_int8_prompts())) {
        auto scope            = ws.scope();
        const auto activation = detail::sm70::prepare_for(
            x, w.n, ws, stream, detail::sm70::integer_takes(w, t, policy));
        const detail::sm70::Destination residual{
            static_cast<__nv_bfloat16*>(residual_out.data), w.n, 0, 0, w.n, true};
        detail::sm70::project_for(activation, w, {&residual, 1}, stream);
        return;
    }

    if (w.qtype == QType::T5_G128_FP16) {
        Tensor* outputs[]{&residual_out};
        detail::t5_project(x, w, outputs, true, policy, &ws, stream);
        return;
    }

    if (w.qtype == QType::T2_G128_FP16) {
        if (detail::t2_a8_admits(policy) && detail::t2_a8_supported(w, t)) {
            detail::t2_a8_linear_add(x, w, residual_out, ws, stream);
            return;
        }
        // The A16 ternary routes have no fused residual epilogue: project, then add.
        auto scope       = ws.scope();
        Tensor projected = ws.alloc(DType::BF16, {w.n, t});
        linear(x, w, projected, stream);
        residual_add(projected, residual_out, stream);
        return;
    }

    if (w.qtype == QType::BF16) {
        require_bf16(w);
        if (!detail::bf16_linear_add_admits(w.n, w.k, t)) {
            throw std::invalid_argument("linear_add: unsupported BF16 shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16)) {
            throw std::invalid_argument(
                "linear_add: BF16 requires 16-byte x/residual/weight alignment");
        }
        (void)ws;
        detail::bf16_linear_add_dispatch(x, w, residual_out, stream);
        return;
    }

    if (w.qtype == QType::Q4_G64_FP16) {
        require_q4(w);
        const auto launch = detail::select_q4_linear_add(w.n, w.k, t);
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q4 requires 16-byte x/residual/code/scale alignment");
        }
        if (int8_prompt) {
            detail::w4_cublas_add_launch(x, w, residual_out, ws, stream);
            return;
        }
        if (allows_a8_int(policy) && detail::a8_add_supported(w, t)) {
            detail::a8_add_launch(x, w, residual_out, ws, stream);
            return;
        }
        launch(x, w, residual_out, stream);
        return;
    }

    if (w.qtype == QType::Q5_G64_FP16) {
        require_q5(w);
        const bool supported_shape = (w.n == 5120 && w.k == 17408) || (w.n == 5120 && w.k == 6144);
        if (!supported_shape) { throw std::invalid_argument("linear_add: unsupported Q5 shape"); }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.qhigh, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q5 requires 16-byte x/residual/code/high/scale alignment");
        }
        if (int8_prompt) {
            detail::w4_cublas_add_launch(x, w, residual_out, ws, stream);
            return;
        }
        if (allows_a8_int(policy) && detail::a8_add_supported(w, t)) {
            detail::a8_add_launch(x, w, residual_out, ws, stream);
            return;
        }
        detail::q5_linear_add_dispatch(x, w, residual_out, ws, stream);
        return;
    }

    if (w.qtype == QType::Q8_G32_FP16) {
        require_q8(w);
        if (!detail::q8_linear_add_admits({w.n, w.k, w.padded_shape[1], t})) {
            throw std::invalid_argument("linear_add: unsupported Q8 shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16) ||
            !aligned_to(w.qdata, 16) || !aligned_to(w.scales, 16)) {
            throw std::invalid_argument(
                "linear_add: Q8 requires 16-byte x/residual/code/scale alignment");
        }
        (void)ws;
        detail::q8_linear_add_dispatch(x, w, residual_out, stream);
        return;
    }

    if (w.qtype == QType::NVFP4) {
        detail::validate_nvfp4_weight(w, "nvfp4 linear_add");
        const bool supported_shape = (w.n == detail::Nvfp4N5120K6144::kOutputRows &&
                                      w.k == detail::Nvfp4N5120K6144::kInputRows) ||
                                     (w.n == detail::Nvfp4N5120K17408::kOutputRows &&
                                      w.k == detail::Nvfp4N5120K17408::kInputRows);
        if (!supported_shape) {
            throw std::invalid_argument("nvfp4 linear_add: unsupported weight shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16)) {
            throw std::invalid_argument("linear_add: NVFP4 requires 16-byte x/residual alignment");
        }
        detail::nvfp4_linear_add_dispatch(x, w, residual_out, policy, ws, stream);
        return;
    }

    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        (void)detail::validate_fp8_weight(w, "fp8 linear_add");
        const bool supported_shape = (w.n == detail::Fp8N5120K6144::kOutputRows &&
                                      w.k == detail::Fp8N5120K6144::kInputRows) ||
                                     (w.n == detail::Fp8N5120K17408::kOutputRows &&
                                      w.k == detail::Fp8N5120K17408::kInputRows);
        if (!supported_shape) {
            throw std::invalid_argument("fp8 linear_add: unsupported weight shape");
        }
        if (!aligned_to(x.data, 16) || !aligned_to(residual_out.data, 16)) {
            throw std::invalid_argument("linear_add: FP8 requires 16-byte x/residual alignment");
        }
        detail::fp8_linear_add_dispatch(x, w, residual_out, policy, ws, stream);
        return;
    }

    throw std::invalid_argument("linear_add: unsupported weight format");
}

bool linear_add_fused_gated_rmsnorm_fp8_eligible(const Weight& weight, LinearPolicy policy,
                                                 std::int32_t tokens) {
    // The chain answer comes from the plan that owns the route, so a caller that skips its
    // standalone gated_rmsnorm here cannot disagree with the route the projection then takes.
    return detail::fp8_linear_add_fused_gated_eligible(policy, tokens) &&
           weight.qtype == QType::FP8_E4M3FN_ROW_BF16 && weight.layout == QuantLayout::RowScale &&
           weight.n == detail::Fp8N5120K6144::kOutputRows &&
           weight.k == detail::Fp8N5120K6144::kInputRows;
}

void linear_add_fused_gated_rmsnorm_fp8(const Tensor& o, const Tensor& norm_weight,
                                        const Tensor& z, float eps, const Weight& weight,
                                        Tensor& residual, LinearPolicy policy,
                                        WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t tokens = o.ne[1];
    if (!linear_add_fused_gated_rmsnorm_fp8_eligible(weight, policy, tokens)) {
        throw std::invalid_argument("fused gated fp8 linear_add: unsupported route");
    }
    if (!(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "fused gated fp8 linear_add: eps must be positive and finite");
    }
    require_tensor(o, DType::BF16, 6144, tokens, "o");
    require_tensor(z, DType::BF16, 6144, tokens, "z");
    require_tensor(residual, DType::BF16, 5120, tokens, "residual");
    if (overlaps(o, residual)) {
        throw std::invalid_argument("fused gated fp8 linear_add: o and residual must not overlap");
    }
    // The 6144 row holds 48 heads of 128; the gain is the head's 128 BF16 vector, read as scalar
    // bf162 (artifact gain slices are 4-byte aligned, not 16).
    if (norm_weight.dtype != DType::BF16 || norm_weight.ne[0] != 128 || norm_weight.ne[1] != 1 ||
        norm_weight.ne[2] != 1 || norm_weight.ne[3] != 1 || !norm_weight.is_contiguous() ||
        !aligned_to(norm_weight.data, 4)) {
        throw std::invalid_argument("fused gated fp8 linear_add: invalid norm weight");
    }
    (void)detail::validate_fp8_weight(weight, "fused gated fp8 linear_add");
    detail::fp8_linear_add_fused_gated_launch(o, norm_weight, z, eps, weight, residual, workspace,
                                              stream);
}

} // namespace ninfer::ops
