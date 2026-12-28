#include "models/tower_matrix.h"

#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/stq/orbit_linear.h"

#include <cstdint>

namespace ninfer::models {
namespace {

std::size_t rows_bytes(const Weight& w) {
    return std::size_t(w.n) * std::size_t(ops::detail::row_bytes(w));
}

std::size_t norms_bytes(const Weight& w) {
    return is_stq(w.qtype) ? std::size_t(w.n) * sizeof(__nv_bfloat16) : 0;
}

} // namespace

std::size_t staged_bytes(const Weight& w) { return rows_bytes(w) + norms_bytes(w); }

Weight staged(const Weight& w, void* slot) {
    Weight out        = w;
    out.payload       = slot;
    out.payload_bytes = staged_bytes(w);
    out.qdata         = slot;
    if (is_stq(w.qtype)) { out.scales = static_cast<std::byte*>(slot) + rows_bytes(w); }
    return out;
}

void stage(const Weight& w, void* slot, cudaStream_t copy) {
    CUDA_CHECK(cudaMemcpyAsync(slot, w.qdata, rows_bytes(w), cudaMemcpyHostToDevice, copy));
    if (norms_bytes(w) != 0) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(slot) + rows_bytes(w), w.scales,
                                   norms_bytes(w), cudaMemcpyHostToDevice, copy));
    }
}

void stq_product(const __nv_bfloat16* x, int tokens, const Weight& w, float* out, int stride,
                 WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope = workspace.scope();
    ops::detail::OrbitProduct product{&w, {}};
    product.out.f32           = out;
    product.out.column_stride = stride;
    const Tensor in(const_cast<__nv_bfloat16*>(x), DType::BF16, {w.k, tokens});
    ops::detail::orbit_project(in, {&product, 1}, workspace, stream);
}

std::size_t stq_product_bytes(const Weight& w, std::size_t tokens) {
    return is_stq(w.qtype) ? ops::detail::orbit_workspace_bytes(w.n, w.k, std::int32_t(tokens)) : 0;
}

} // namespace ninfer::models
