#include "ops/linear/stq/orbit_linear.h"

#include "core/layout.h"
#include "core/qtype.h"
#include "ops/linear/stq/orbit_long_block.h"
#include "ops/linear/stq/orbit_long_rows.h"
#include "ops/linear/stq/orbit_vector.h"
#include "ops/moe_experts/stq_rows.h"

#include <orbitquant/rpbh_cuda.h>
#include <orbitquant/stq.h>
#include <orbitquant/stq_product.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail {
namespace {

namespace orbit = orbitquant::stq;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("STQ product: ") + message); }
}

void require_activation(const Tensor& x) {
    require(x.dtype == DType::BF16 && x.ne[0] > 0 && x.ne[1] > 0 && x.ne[2] == 1 && x.ne[3] == 1 &&
                x.is_contiguous() && x.data != nullptr,
            "x must be contiguous BF16 [K,T]");
}

void require_weight(const Weight& w, std::int32_t k) {
    require(is_stq(w.qtype) && w.layout == QuantLayout::TrellisTiles && w.qdata != nullptr &&
                w.scales != nullptr && w.n > 0 && w.n % kTrellisTileRows == 0 && w.k == k &&
                w.k % kTrellisTileRows == 0,
            "a weight is not a resident matrix of whole trellis tiles over x");
    const RpbhInput& basis = w.rpbh;
    require(basis.permutation != nullptr && basis.signs != nullptr && basis.rounds > 0 &&
                basis.block > 0 && k % basis.block == 0 &&
                (basis.levels == 0 || (basis.boundaries != nullptr && basis.codes != nullptr)),
            "a weight has no input basis");
}

// The widths (stq_width) that the library's own products multiply; the others run in the experts'
// kernels.
constexpr bool library_product(int width) { return width >= 2 && width <= 5; }

struct Buffers {
    std::int8_t* codes = nullptr; // [columns, K]
    float* scales      = nullptr; // [columns]
    void* rotated      = nullptr; // BF16 [kOrbitPlaneColumns, K] between two rotations
    void* turned       = nullptr; // orbit_quantize_parts' own workspace
    void* interleaved  = nullptr; // the library's
    float* plane       = nullptr; // FP32 [kOrbitPlaneColumns, rows]
};

template <class Allocate>
Buffers allocate(Allocate&& bytes, std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    const auto columns = std::size_t(std::min(tokens, orbit_columns(k)));
    const auto part    = std::size_t(std::min(tokens, kOrbitPlaneColumns));
    Buffers out;
    out.codes       = static_cast<std::int8_t*>(bytes(columns * std::size_t(k)));
    out.scales      = static_cast<float*>(bytes(columns * sizeof(float)));
    out.rotated     = bytes(part * std::size_t(k) * sizeof(std::uint16_t));
    out.turned      = bytes(orbit_parts_bytes(k, std::int32_t(part)));
    out.interleaved = bytes(orbit::cuda::product_workspace_bytes(std::int64_t(columns), k));
    out.plane       = static_cast<float*>(bytes(part * std::size_t(rows) * sizeof(float)));
    return out;
}

Buffers allocate(WorkspaceArena& workspace, std::int32_t rows, std::int32_t k,
                 std::int32_t tokens) {
    return allocate(
        [&](std::size_t bytes) -> void* {
            return bytes == 0 ? nullptr : workspace.alloc_bytes(bytes).data;
        },
        rows, k, tokens);
}

orbit::cuda::RotationTables rotation(const RpbhInput& basis, std::int32_t round, std::int32_t k) {
    return {basis.permutation + std::int64_t(round) * k, basis.signs + std::int64_t(round) * k, k,
            basis.block};
}

// out [columns, w.n] = the product of the quantized columns from `first` on.
void multiply(const Weight& w, std::int32_t first, std::int32_t columns, const Buffers& buffers,
              void* out, orbit::ValueType type, cudaStream_t stream) {
    const int bits                 = stq_width(w.qtype);
    const std::int8_t* const codes = buffers.codes + std::int64_t(first) * w.k;
    const float* const scales      = buffers.scales + first;
    const bool bf16                = type == orbit::ValueType::kBfloat16;
    if (!library_product(bits)) {
        stq_matrix_rows(w, {codes, scales}, columns, out, bf16, stream);
        return;
    }
    const OrbitVectorProduct one{&w, out, w.n, bf16};
    if (orbit_vector_products(std::span(&one, 1), codes, scales, columns, stream)) { return; }
    orbit::cuda::Product product{};
    product.x                  = codes;
    product.x_scales           = scales;
    product.packed             = static_cast<const std::uint8_t*>(w.qdata);
    product.bits               = bits;
    product.order              = orbit::TileOrder::kOutputMajor;
    product.output_scales      = w.scales;
    product.output_scales_type = orbit::ValueType::kBfloat16;
    product.scale   = orbit_factor(w.qtype, w.k, w.rpbh.code_scale);
    product.out     = out;
    product.type    = type;
    product.rows    = columns;
    product.outputs = w.n;
    product.inputs  = w.k;
    orbit::cuda::multiply(product, buffers.interleaved, stream);
}

} // namespace

float orbit_factor(QType format, std::int32_t k, float code_scale) {
    return static_cast<float>(double(orbit::int8_scale(stq_width(format))) / std::sqrt(double(k)) *
                              double(code_scale));
}

void orbit_quantize(const void* x, const RpbhInput& basis, std::int32_t k, std::int32_t columns,
                    void* rotated, std::int8_t* codes, float* scales, cudaStream_t stream,
                    void* turned) {
    if (basis.block > kOrbitLongPart && !orbit::cuda::rotation_supported(k, basis.block)) {
        const auto* column = static_cast<const __nv_bfloat16*>(x);
        require(basis.rounds <= 2, "a long Hadamard block takes one or two rounds");
        if (basis.rounds == 2) {
            auto* turned = static_cast<__nv_bfloat16*>(rotated);
            orbit_rotate_long(column, basis, 0, k, columns, turned, stream);
            column = turned;
        }
        orbit_quantize_long(column, basis, k, columns, codes, scales, stream);
        return;
    }
    for (std::int32_t round = 0; round + 1 < basis.rounds; ++round) {
        orbit::cuda::rotate(x, orbit::ValueType::kBfloat16, columns, rotation(basis, round, k),
                            rotated, stream);
        x = rotated;
    }
    if (orbit_quantize_parts(static_cast<const __nv_bfloat16*>(x), basis, k, columns, turned, codes,
                             scales, stream)) {
        return;
    }
    const orbit::cuda::ActivationTables codebook{basis.boundaries, basis.codes, basis.levels,
                                                 basis.eps};
    orbit::cuda::quantize_activations(
        x, orbit::ValueType::kBfloat16, columns, rotation(basis, basis.rounds - 1, k),
        basis.levels > 0 ? &codebook : nullptr, codes, scales, stream);
}

namespace {

// The columns x in the basis, INT8, in the buffers.
void quantize(const std::uint16_t* x, const RpbhInput& basis, std::int32_t k, std::int32_t columns,
              const Buffers& buffers, cudaStream_t stream) {
    for (std::int32_t first = 0; first < columns; first += kOrbitPlaneColumns) {
        orbit_quantize(x + std::int64_t(first) * k, basis, k,
                       std::min(kOrbitPlaneColumns, columns - first), buffers.rotated,
                       buffers.codes + std::int64_t(first) * k, buffers.scales + first, stream,
                       buffers.turned);
    }
}

} // namespace

std::size_t orbit_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t max_tokens) {
    require(rows >= 0 && k > 0 && max_tokens > 0, "invalid workspace query");
    WorkspaceLayoutBuilder layout;
    (void)allocate(
        [&](std::size_t bytes) -> void* {
            if (bytes != 0) { (void)layout.alloc_bytes(bytes); }
            return nullptr;
        },
        rows, k, max_tokens);
    return layout.peak_bytes(1);
}

void orbit_project(const Tensor& x, std::span<const OrbitProduct> products,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    require_activation(x);
    require(!products.empty(), "no weights");
    const std::int32_t k = x.ne[0], tokens = x.ne[1];
    // A product that accumulates takes an FP32 plane, and one whose rows do not fill their output's
    // columns where its kernel stores whole columns only.
    const auto stores = [](const OrbitProduct& p) {
        return p.out.epilogue == gguf::Epilogue::Store;
    };
    const auto direct = [&](const OrbitProduct& p) {
        return stores(p) && (p.out.column_stride == p.weight->n || tokens == 1);
    };
    std::int32_t plane_rows = 0;
    for (const OrbitProduct& p : products) {
        require_weight(*p.weight, k);
        require((p.out.bf16 == nullptr) != (p.out.f32 == nullptr) &&
                    p.out.epilogue != gguf::Epilogue::GateProduct,
                "invalid output");
        if (!direct(p)) { plane_rows = std::max(plane_rows, p.weight->n); }
    }
    auto scope            = workspace.scope();
    const Buffers buffers = allocate(workspace, plane_rows, k, tokens);
    for (std::int32_t first = 0; first < tokens; first += orbit_columns(k)) {
        const std::int32_t columns = std::min(orbit_columns(k), tokens - first);
        const auto* input = static_cast<const std::uint16_t*>(x.data) + std::int64_t(first) * k;
        const auto at              = [&](const OrbitProduct& p, std::int32_t column) {
            gguf::VectorOutput out = p.out;
            const auto offset      = std::int64_t(column) * out.column_stride;
            if (out.bf16 != nullptr) {
                out.bf16 += offset;
            } else {
                out.f32 += offset;
            }
            return out;
        };
        // The products a basis at a time, whatever their order: each writes rows of its own. Those
        // of one width go together where one launch takes them.
        std::vector<const OrbitProduct*> left;
        for (const OrbitProduct& p : products) { left.push_back(&p); }
        const RpbhInput* quantized = nullptr;
        while (!left.empty()) {
            const OrbitProduct& p = *left.front();
            if (quantized == nullptr || p.weight->rpbh != *quantized) {
                quantized = &p.weight->rpbh;
                quantize(input, *quantized, k, columns, buffers, stream);
            }
            std::vector<const OrbitProduct*> group;
            std::vector<OrbitVectorProduct> together;
            std::erase_if(left, [&](const OrbitProduct* other) {
                if (other != &p &&
                    (!stores(p) || !stores(*other) || other->weight->qtype != p.weight->qtype ||
                     other->weight->rpbh != *quantized)) {
                    return false;
                }
                const gguf::VectorOutput out = at(*other, first);
                group.push_back(other);
                together.push_back({other->weight,
                                    out.bf16 != nullptr ? static_cast<void*>(out.bf16)
                                                        : static_cast<void*>(out.f32),
                                    static_cast<std::int32_t>(out.column_stride),
                                    out.bf16 != nullptr});
                return true;
            });
            if (!stores(p) ||
                !orbit_vector_products(together, buffers.codes, buffers.scales, columns, stream)) {
                for (std::size_t i = 0; i < group.size(); ++i) {
                    const Weight& w = *group[i]->weight;
                    if (direct(*group[i])) {
                        multiply(w, 0, columns, buffers, together[i].out,
                                 together[i].bf16 ? orbit::ValueType::kBfloat16
                                                  : orbit::ValueType::kFloat32,
                                 stream);
                        continue;
                    }
                    for (std::int32_t own = 0; own < columns; own += kOrbitPlaneColumns) {
                        const std::int32_t some = std::min(kOrbitPlaneColumns, columns - own);
                        multiply(w, own, some, buffers, buffers.plane, orbit::ValueType::kFloat32,
                                 stream);
                        gguf::store_plane(buffers.plane, w.n, w.n, some, at(*group[i], first + own),
                                          stream);
                    }
                }
            }
            // The rest of the basis before the next.
            std::stable_partition(left.begin(), left.end(), [&](const OrbitProduct* other) {
                return other->weight->rpbh == *quantized;
            });
        }
    }
}

void orbit_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    OrbitProduct product{&w, {}};
    if (out.dtype == DType::FP32) {
        product.out.f32 = static_cast<float*>(out.data);
    } else {
        product.out.bf16 = static_cast<__nv_bfloat16*>(out.data);
    }
    product.out.column_stride = out.ne[0];
    orbit_project(x, {&product, 1}, workspace, stream);
}

void orbit_linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& workspace,
                      cudaStream_t stream) {
    OrbitProduct product{&w, {}};
    product.out.bf16          = static_cast<__nv_bfloat16*>(residual.data);
    product.out.column_stride = residual.ne[0];
    product.out.epilogue      = gguf::Epilogue::Accumulate;
    orbit_project(x, {&product, 1}, workspace, stream);
}

void orbit_swiglu(const Tensor& x, const Weight& gate_up, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream, gguf::GateActivation activation) {
    require_activation(x);
    const std::int32_t k = x.ne[0], tokens = x.ne[1], rows = out.ne[0];
    require_weight(gate_up, k);
    require(out.dtype == DType::BF16 && out.is_contiguous() && out.data != nullptr &&
                out.ne[1] == tokens && gate_up.n == 2 * rows,
            "the weight is not [gate; up] of a BF16 output");
    auto scope            = workspace.scope();
    const Buffers buffers = allocate(workspace, gate_up.n, k, tokens);
    gguf::VectorOutput product;
    product.column_stride      = rows;
    product.epilogue           = gguf::Epilogue::GateProduct;
    product.gate               = buffers.plane;
    product.gate_column_stride = gate_up.n;
    product.activation         = activation;
    for (std::int32_t first = 0; first < tokens; first += orbit_columns(k)) {
        const std::int32_t columns = std::min(orbit_columns(k), tokens - first);
        quantize(static_cast<const std::uint16_t*>(x.data) + std::int64_t(first) * k, gate_up.rpbh,
                 k, columns, buffers, stream);
        for (std::int32_t own = 0; own < columns; own += kOrbitPlaneColumns) {
            const std::int32_t some = std::min(kOrbitPlaneColumns, columns - own);
            multiply(gate_up, own, some, buffers, buffers.plane, orbit::ValueType::kFloat32,
                     stream);
            product.bf16 = static_cast<__nv_bfloat16*>(out.data) + std::int64_t(first + own) * rows;
            gguf::store_plane(buffers.plane + rows, gate_up.n, rows, some, product, stream);
        }
    }
}

} // namespace ninfer::ops::detail
