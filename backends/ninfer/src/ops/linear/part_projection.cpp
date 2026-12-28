#include "ops/linear/part_projection.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/sm70/sm70_project.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/t2/t2_a8.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail {
namespace {

bool linear_part(QType format) { return !is_gguf(format) && linear_writes_fp32(format); }

// Whether a part's rows of its output are one contiguous block: one column, or the whole output.
bool contiguous_rows(const Tensor& out, const ProjectionPart& part) {
    return out.ne[1] == 1 || (part.row == 0 && part.weight.n == out.ne[0]);
}

// Every part ternary and on the integer route at this width (and none on the sm_70 routes, which
// Linear would take first): the parts read one quantisation of x.
bool t2_integer_parts(const PartProjectionWeights& weights, std::int32_t columns) {
    if (!t2_a8_admits(weights.policy)) { return false; }
    for (const auto& part : weights.parts) {
        if (part.weight.qtype != QType::T2_G128_FP16 ||
            sm70::covers(part.weight, columns, sm70::Product::Linear) ||
            !t2_a8_supported(part.weight, columns)) {
            return false;
        }
    }
    return true;
}

// Every part an STQ matrix: the parts read one quantisation of x.
bool stq_parts(const PartProjectionWeights& weights) {
    return std::all_of(weights.parts.begin(), weights.parts.end(),
                       [](const auto& part) { return is_stq(part.weight.qtype); });
}

} // namespace

bool gguf_parts(const PartProjectionWeights& weights) {
    if (weights.parts.empty()) { throw std::invalid_argument("a part projection needs parts"); }
    const bool gguf = is_gguf(weights.parts.front().weight.qtype);
    for (const auto& part : weights.parts) {
        if (is_gguf(part.weight.qtype) != gguf || (!gguf && !linear_part(part.weight.qtype))) {
            throw std::invalid_argument("a part projection takes all GGUF parts, or all BF16, "
                                        "row-split, FP8, NVFP4 and STQ parts");
        }
    }
    return gguf;
}

void project_parts(const Tensor& x, const PartProjectionWeights& weights,
                   std::span<Tensor* const> outputs, WorkspaceArena& workspace,
                   cudaStream_t stream, const void* vector_input,
                   std::span<GraphBranch* const> branches) {
    if (gguf_parts(weights)) {
        std::vector<GgufProduct> products;
        products.reserve(weights.parts.size());
        for (const auto& part : weights.parts) {
            const auto output = static_cast<std::size_t>(part.output);
            GgufProduct product;
            product.weight = &part.weight;
            product.out    = outputs[output];
            product.row    = part.row;
            product.branch = output < branches.size() ? branches[output] : nullptr;
            products.push_back(product);
        }
        gguf_project(x, products, workspace, stream, vector_input);
        return;
    }
    if (stq_parts(weights)) {
        std::vector<OrbitProduct> products;
        products.reserve(weights.parts.size());
        for (const auto& part : weights.parts) {
            Tensor& out = *outputs[static_cast<std::size_t>(part.output)];
            OrbitProduct product{&part.weight, {}};
            product.out.bf16          = static_cast<__nv_bfloat16*>(out.data) + part.row;
            product.out.column_stride = out.ne[0];
            products.push_back(product);
        }
        orbit_project(x, products, workspace, stream);
        return;
    }
    const std::int32_t columns = x.ne[1];
    if (x.dtype == DType::BF16 && x.is_contiguous() && t2_integer_parts(weights, columns)) {
        // Each part's rows go straight to their place in its output, whatever the width.
        auto scope                = workspace.scope();
        const T2A8Activations act = t2_a8_quantize(x, workspace, stream);
        for (const auto& part : weights.parts) {
            t2_a8_project_rows(act, part.weight, *outputs[static_cast<std::size_t>(part.output)],
                               part.row, stream);
        }
        return;
    }
    for (const auto& part : weights.parts) {
        Tensor& out = *outputs[static_cast<std::size_t>(part.output)];
        if (contiguous_rows(out, part)) {
            Tensor rows(static_cast<std::byte*>(out.data) + std::size_t(part.row) * sizeof(std::uint16_t),
                        DType::BF16, {part.weight.n, columns});
            linear(x, part.weight, rows, weights.policy, workspace, stream);
            continue;
        }
        auto scope   = workspace.scope();
        Tensor block = workspace.alloc(DType::BF16, {part.weight.n, columns});
        linear(x, part.weight, block, weights.policy, workspace, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(
            static_cast<std::byte*>(out.data) + std::size_t(part.row) * sizeof(std::uint16_t),
            std::size_t(out.ne[0]) * sizeof(std::uint16_t), block.data,
            std::size_t(part.weight.n) * sizeof(std::uint16_t),
            std::size_t(part.weight.n) * sizeof(std::uint16_t), std::size_t(columns),
            cudaMemcpyDeviceToDevice, stream));
    }
}

std::size_t project_parts_workspace_bytes(const PartProjectionWeights& weights,
                                          std::int32_t min_tokens, std::int32_t max_tokens) {
    if (gguf_parts(weights)) {
        std::vector<GgufShape> shapes;
        for (const auto& part : weights.parts) {
            shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
        }
        return gguf_project_workspace_bytes(shapes, min_tokens, max_tokens);
    }
    if (stq_parts(weights)) {
        std::int32_t rows = 0;
        for (const auto& part : weights.parts) { rows = std::max(rows, part.weight.n); }
        return orbit_workspace_bytes(rows, weights.parts.front().weight.k, max_tokens);
    }
    std::size_t widest = 0;
    for (const auto& part : weights.parts) {
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {part.weight.n, max_tokens});
        (void)layout.alloc_bytes(linear_workspace_capacity_bytes(
            part.weight.qtype, part.weight.n, part.weight.k, weights.policy, min_tokens,
            max_tokens));
        widest = std::max(widest, layout.peak_bytes(1));
    }
    return widest;
}

} // namespace ninfer::ops::detail
