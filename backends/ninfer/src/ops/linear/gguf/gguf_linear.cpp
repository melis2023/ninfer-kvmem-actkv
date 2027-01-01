#include "ops/linear/gguf/gguf_linear.h"

#include "core/graph_branch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/sm70/sm70_gemm.h"
#include "ops/linear/stq/orbit_linear.h"
#include "ops/linear/stq/orbit_rows.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail {

bool block_product_format(QType format) noexcept {
    return is_gguf(format) || format == QType::BF16 || is_stq(format);
}

std::int64_t row_bytes(const Weight& w) {
    if (w.qtype == QType::BF16) { return std::int64_t(w.k) * 2; }
    if (is_stq(w.qtype)) { return stq_row_bytes(w.qtype, w.k); }
    const auto block = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / block.elements) * block.bytes;
}

Weight matrix_rows(const Weight& w, std::int32_t first, std::int32_t n) {
    if (first < 0 || n <= 0 || first > w.n - n) {
        throw std::invalid_argument("matrix rows: a range outside the matrix");
    }
    Weight out = w;
    out.qdata  = static_cast<const std::byte*>(w.qdata) + std::int64_t(first) * row_bytes(w);
    out.n      = n;
    if (is_stq(w.qtype)) {
        if (first % kTrellisTileRows != 0 || n % kTrellisTileRows != 0) {
            throw std::invalid_argument("matrix rows: an STQ matrix divides at whole tiles");
        }
        out.scales = static_cast<const std::byte*>(w.scales) + std::int64_t(first) * 2;
    }
    return out;
}

namespace {

// Rows the dequantize-and-GEMM route converts per pass for a type with no integer kernel.
constexpr std::size_t kDequantizedScratchBytes = std::size_t{16} << 20;
// Up to this many columns such a type loops the vector kernel instead: those are decode and verify
// batches, captured in graphs, where a cuBLAS call is best avoided.
constexpr std::int32_t kDequantizedVectorColumns = 64;

// Whether a product of `rows` rows takes the integer matrix kernel. The kernel runs whole 128-row
// tiles; a matrix of fewer or other rows (Qwen4-35B-A3B's Gated DeltaNet a and b projections, 32
// value heads) takes the route of a type without the kernel, as does IQ1_M.
bool matrix_kernel(QType qtype, std::int32_t rows) {
    return gguf::has_matrix_kernel(gguf_type(qtype)) && rows % 128 == 0;
}

bool matrix_kernel(const Weight& w) { return matrix_kernel(w.qtype, w.n); }

void check_capture(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("gguf vector branches: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

// Whether the current device is sm_90 or newer. Graph branches of the vector products pay there
// (an RTX 5090: Qwen3.8-27B IQ3_S +1.5%, Inkling 2 +1.2% decode) and cost below it (an RTX 3090:
// Inkling 2 -2.6% and -4.0% in the two orders).
bool branches_pay() {
    int device = 0, major = 0;
    check_capture(cudaGetDevice(&device), "cudaGetDevice");
    check_capture(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device),
                  "cudaDeviceGetAttribute");
    return major >= 9;
}

// Launches on a capturing stream of an sm_90+ device as parallel branches of its graph: each
// branch starts from the nodes the stream's next node would have depended on, and after join() the
// stream's next node depends on the last nodes of every branch. Elsewhere the branches run in
// order.
class CaptureBranches {
public:
    explicit CaptureBranches(cudaStream_t stream) : stream_(stream) {
        active_ = capturing(stream) && branches_pay();
        if (active_) { base_ = capture_dependencies(stream); }
    }
    [[nodiscard]] bool active() const noexcept { return active_; }
    // Before each branch after the first.
    void next() {
        if (!active_) { return; }
        keep_leaves();
        set_capture_dependencies(stream_, base_);
    }
    void join() {
        if (!active_) { return; }
        keep_leaves();
        std::sort(leaves_.nodes.begin(), leaves_.nodes.end());
        leaves_.nodes.erase(std::unique(leaves_.nodes.begin(), leaves_.nodes.end()),
                            leaves_.nodes.end());
        set_capture_dependencies(stream_, leaves_);
    }

private:
    void keep_leaves() {
        const CaptureDependencies last = capture_dependencies(stream_);
        leaves_.nodes.insert(leaves_.nodes.end(), last.nodes.begin(), last.nodes.end());
    }

    cudaStream_t stream_;
    bool active_ = false;
    CaptureDependencies base_, leaves_;
};

// Columns up to which a call of these products takes the vector kernels: the narrowest type's.
std::int32_t vector_columns(std::span<const GgufProduct> products) {
    int columns = gguf::kMaxTypeVectorColumns;
    for (const auto& p : products) {
        columns = std::min(columns, gguf::vector_columns(gguf_type(p.weight->qtype)));
    }
    return columns;
}

// A matrix product refused for its geometry (rows not whole 128-row tiles, for instance) names
// the problem, so a report shows which projection it was.
[[noreturn]] void refuse_matrix(const std::invalid_argument& e, const Weight& w, std::int32_t t) {
    throw std::invalid_argument(std::string(e.what()) + ": [" + std::to_string(w.n) + ", " +
                                std::to_string(w.k) + "] at T=" + std::to_string(t));
}

gguf::Epilogue bridge_epilogue(GgufEpilogue epilogue) {
    switch (epilogue) {
    case GgufEpilogue::Store: return gguf::Epilogue::Store;
    case GgufEpilogue::Accumulate: return gguf::Epilogue::Accumulate;
    case GgufEpilogue::GateProduct: return gguf::Epilogue::GateProduct;
    }
    throw std::invalid_argument("gguf: invalid epilogue");
}

// The destination of columns [first, ...) of a product.
gguf::VectorOutput output(const GgufProduct& p, std::int32_t first) {
    gguf::VectorOutput out;
    out.epilogue = bridge_epilogue(p.epilogue);
    if (p.f32 != nullptr) {
        out.f32           = p.f32 + std::int64_t(first) * p.f32_rows + p.row;
        out.column_stride = p.f32_rows;
    } else {
        out.bf16 = static_cast<__nv_bfloat16*>(p.out->data) + std::int64_t(first) * p.out->ne[0] +
                   p.row;
        out.column_stride = p.out->ne[0];
    }
    if (p.epilogue == GgufEpilogue::GateProduct) {
        out.gate               = p.gate + std::int64_t(first) * p.weight->n;
        out.gate_column_stride = p.weight->n;
        out.activation         = p.activation;
    }
    return out;
}

void require_activation(const Tensor& x, const char* label) {
    if (x.dtype != DType::BF16 || x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument(std::string(label) + ": x must be contiguous BF16 [K,T]");
    }
}

// A GGUF matrix over whole blocks, a row-major BF16 one, or STQ tiles.
void require_matrix(const Weight& w, const char* label) {
    if (w.qtype != QType::BF16 && !is_stq(w.qtype)) {
        require_gguf(w, label);
        return;
    }
    if (w.qdata == nullptr || w.n <= 0 || w.k <= 0 || w.input_columns != nullptr ||
        w.output_rows != nullptr) {
        throw std::invalid_argument(std::string(label) +
                                    ": expected a resident BF16 or STQ matrix without a gather");
    }
    if (is_stq(w.qtype) &&
        (w.layout != QuantLayout::TrellisTiles || w.scales == nullptr || w.rpbh.permutation == nullptr ||
         w.n % kTrellisTileRows != 0 || w.k % kTrellisTileRows != 0)) {
        throw std::invalid_argument(std::string(label) +
                                    ": expected an STQ matrix with its RPBH input basis");
    }
}

void require_product(const Tensor& x, const GgufProduct& p) {
    require_matrix(*p.weight, "gguf product");
    if (p.weight->k != x.ne[0]) { throw std::invalid_argument("gguf product: K differs from x"); }
    if (p.f32 != nullptr) {
        if (p.row < 0 || p.row + p.weight->n > p.f32_rows) {
            throw std::invalid_argument("gguf product: rows exceed the FP32 plane");
        }
        return;
    }
    if (p.out == nullptr || p.out->dtype != DType::BF16 || !p.out->is_contiguous() ||
        p.out->ne[1] != x.ne[1] || p.row < 0 || p.row + p.weight->n > p.out->ne[0]) {
        throw std::invalid_argument("gguf product: rows exceed the BF16 destination");
    }
    if (p.epilogue == GgufEpilogue::GateProduct && p.gate == nullptr) {
        throw std::invalid_argument("gguf product: the gate product needs its gate plane");
    }
}

// The destination of rows [first, ...) of an output.
gguf::VectorOutput from_row(gguf::VectorOutput out, std::int32_t first) {
    if (out.bf16 != nullptr) { out.bf16 += first; }
    if (out.f32 != nullptr) { out.f32 += first; }
    if (out.gate != nullptr) { out.gate += first; }
    return out;
}

// Workspace of sm70_project for `products` products of up to `rows` rows over `t` columns.
std::size_t sm70_project_bytes(std::size_t products, std::int32_t rows, std::int32_t k,
                               std::int32_t t) {
    const std::size_t slab = static_cast<std::size_t>(detail::sm70::slab_rows(rows, k));
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(slab * t * sizeof(float));
    (void)layout.alloc_bytes(slab * k * sizeof(__half));
    for (std::size_t i = 0; i < products; ++i) {
        (void)layout.alloc_bytes(std::size_t(k) * t * 2);
        (void)layout.alloc_bytes(detail::sm70::activation_bytes(k, t));
    }
    return layout.peak_bytes(1);
}

// sm_70 (ops/linear/sm70): every product converts its activation to FP16 once per input gather,
// dequantizes its weight to FP16 a slab of rows at a time and multiplies each slab through cuBLAS
// into an FP32 plane of the slab's rows, which the product's epilogue then stores.
void sm70_project(const Tensor& x, std::span<const GgufProduct> products, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    const std::int32_t k    = x.ne[0];
    const std::int32_t t    = x.ne[1];
    const auto* xb          = static_cast<const __nv_bfloat16*>(x.data);
    std::int32_t widest = 0;
    for (const auto& p : products) { widest = std::max(widest, p.weight->n); }
    const std::size_t widest_slab = static_cast<std::size_t>(detail::sm70::slab_rows(widest, k));
    auto* plane =
        static_cast<float*>(workspace.alloc_bytes(widest_slab * t * sizeof(float)).data);
    auto* weights =
        static_cast<__half*>(workspace.alloc_bytes(widest_slab * k * sizeof(__half)).data);

    struct Activation {
        const std::int32_t* columns;
        const __half* data;
    };

    std::vector<Activation> activations;
    for (const auto& p : products) {
        const Weight& w = *p.weight;
        auto found = std::find_if(activations.begin(), activations.end(), [&](const Activation& a) {
            return a.columns == w.input_columns;
        });
        if (found == activations.end()) {
            const __nv_bfloat16* source = xb;
            if (w.input_columns != nullptr) {
                auto* gathered =
                    static_cast<__nv_bfloat16*>(workspace.alloc_bytes(std::size_t(k) * t * 2).data);
                gguf::gather_columns(xb, k, t, w.input_columns, gathered, stream);
                source = gathered;
            }
            auto* converted = static_cast<__half*>(
                workspace.alloc_bytes(detail::sm70::activation_bytes(k, t)).data);
            detail::sm70::convert_activation(source, k, t, converted, stream);
            activations.push_back({w.input_columns, converted});
            found = activations.end() - 1;
        }
        const auto type         = gguf_type(w.qtype);
        const bool direct       = p.f32 != nullptr && p.epilogue == GgufEpilogue::Store;
        const std::int32_t slab = detail::sm70::slab_rows(w.n, k);
        for (std::int32_t first = 0; first < w.n; first += slab) {
            const std::int32_t count = std::min(slab, w.n - first);
            gguf::dequantize_rows(type, static_cast<const char*>(w.qdata) + first * row_bytes(w),
                                  row_bytes(w), k, nullptr, count, weights, k, stream);
            if (direct) {
                detail::sm70::gemm(weights, count, k, found->data, t, p.f32 + p.row + first,
                                   p.f32_rows, stream);
            } else {
                detail::sm70::gemm(weights, count, k, found->data, t, plane, count, stream);
                gguf::store_plane(plane, count, count, t, from_row(output(p, 0), first), stream);
            }
        }
    }
}

// Workspace of bf16_project for a product of `rows` rows.
std::size_t bf16_project_bytes(std::int32_t rows, std::int32_t k, std::int32_t min_tokens,
                               std::int32_t max_tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(std::size_t(rows) * max_tokens * sizeof(float));
    (void)layout.alloc_bytes(linear_workspace_capacity_bytes(
        QType::BF16, rows, k, LinearPolicy::A16Only, min_tokens, max_tokens));
    return layout.peak_bytes(1);
}

// A BF16 matrix's product: straight into an output of its own rows, else through an FP32 plane that
// the epilogue stores.
void bf16_project(const Tensor& x, const GgufProduct& p, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    const Weight& w      = *p.weight;
    const std::int32_t t = x.ne[1];
    if (p.epilogue == GgufEpilogue::Store && p.row == 0) {
        if (p.f32 == nullptr && p.out->ne[0] == w.n) {
            linear(x, w, *p.out, LinearPolicy::A16Only, workspace, stream);
            return;
        }
        if (p.f32 != nullptr && p.f32_rows == w.n) {
            Tensor out(p.f32, DType::FP32, {w.n, t});
            linear(x, w, out, LinearPolicy::A16Only, workspace, stream);
            return;
        }
    }
    auto scope   = workspace.scope();
    Tensor plane = workspace.alloc(DType::FP32, {w.n, t});
    linear(x, w, plane, LinearPolicy::A16Only, workspace, stream);
    gguf::store_plane(static_cast<const float*>(plane.data), w.n, w.n, t, output(p, 0), stream);
}

// Workspace of stq_project for matrices of up to `rows` rows, 0 where every product is `whole`
// (GgufShape). One FP32 plane serves a product, stq_project's own or orbit_project's.
std::size_t stq_project_bytes(std::int32_t rows, std::int32_t k, std::int32_t max_tokens) {
    if (rows == 0) { return orbit_workspace_bytes(0, k, max_tokens); }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(std::size_t(rows) * std::min(max_tokens, kOrbitPlaneColumns) *
                             sizeof(float));
    (void)layout.alloc_bytes(orbit_workspace_bytes(0, k, max_tokens));
    return std::max(layout.peak_bytes(1), orbit_workspace_bytes(rows, k, max_tokens));
}

// Consecutive products of STQ matrices, whose activation is turned and quantized once a basis. A
// product with a gate goes through an FP32 plane that its epilogue stores.
void stq_project(const Tensor& x, std::span<const GgufProduct> products, WorkspaceArena& workspace,
                 cudaStream_t stream) {
    const auto plain = [](const GgufProduct& p) { return p.epilogue != GgufEpilogue::GateProduct; };
    for (std::size_t at = 0; at < products.size();) {
        std::vector<OrbitProduct> together;
        for (; at < products.size() && plain(products[at]); ++at) {
            together.push_back({products[at].weight, output(products[at], 0)});
        }
        if (!together.empty()) {
            orbit_project(x, together, workspace, stream);
            continue;
        }
        const GgufProduct& p = products[at++];
        const Weight& w      = *p.weight;
        auto scope           = workspace.scope();
        const auto columns   = std::min<std::int32_t>(x.ne[1], kOrbitPlaneColumns);
        auto* plane          = static_cast<float*>(
            workspace.alloc_bytes(std::size_t(w.n) * columns * sizeof(float)).data);
        for (std::int32_t first = 0; first < x.ne[1]; first += columns) {
            const auto n = std::min<std::int32_t>(x.ne[1] - first, columns);
            Tensor rows(plane, DType::FP32, {w.n, n});
            orbit_linear(x.slice(1, first, n), w, rows, workspace, stream);
            gguf::store_plane(plane, w.n, w.n, n, output(p, first), stream);
        }
    }
}

// Whether the product's vector kernel at t columns reads the transposed activation (PTQ1_0's lane
// kernel).
bool transposed(const Weight& w, std::int32_t t) {
    return gguf::vector_activation_transposed(gguf_type(w.qtype), t);
}

thread_local bool columns_alone = false;

// Whether a call of `t` columns of these types takes the vector kernel's wide form.
bool wide_vector(std::int32_t t, std::int32_t vector, auto&& types) {
    if (!columns_alone || t <= vector || t > gguf::kWideVectorColumns) { return false; }
    for (const QType q : types) {
        if (q == QType::GGUF_PTQ1_0) { return false; }
    }
    return true;
}

} // namespace

GgufColumnsAlone::GgufColumnsAlone(bool on) : previous_(columns_alone) { columns_alone = on; }
GgufColumnsAlone::~GgufColumnsAlone() { columns_alone = previous_; }
bool gguf_columns_alone() { return columns_alone; }

gguf::GgmlType gguf_type(QType format) {
    switch (format) {
    case QType::GGUF_Q8_0: return gguf::GgmlType::Q8_0;
    case QType::GGUF_Q2_K: return gguf::GgmlType::Q2_K;
    case QType::GGUF_Q3_K: return gguf::GgmlType::Q3_K;
    case QType::GGUF_Q4_K: return gguf::GgmlType::Q4_K;
    case QType::GGUF_Q5_K: return gguf::GgmlType::Q5_K;
    case QType::GGUF_Q6_K: return gguf::GgmlType::Q6_K;
    case QType::GGUF_IQ2_XXS: return gguf::GgmlType::IQ2_XXS;
    case QType::GGUF_IQ2_XS: return gguf::GgmlType::IQ2_XS;
    case QType::GGUF_IQ2_S: return gguf::GgmlType::IQ2_S;
    case QType::GGUF_IQ3_XXS: return gguf::GgmlType::IQ3_XXS;
    case QType::GGUF_IQ3_S: return gguf::GgmlType::IQ3_S;
    case QType::GGUF_IQ1_S: return gguf::GgmlType::IQ1_S;
    case QType::GGUF_IQ1_M: return gguf::GgmlType::IQ1_M;
    case QType::GGUF_IQ4_NL: return gguf::GgmlType::IQ4_NL;
    case QType::GGUF_IQ4_XS: return gguf::GgmlType::IQ4_XS;
    case QType::GGUF_Q4_0:
        return gguf::GgmlType::Q4_0;
    case QType::GGUF_Q5_0:
        return gguf::GgmlType::Q5_0;
    case QType::GGUF_Q2_0:
        return gguf::GgmlType::Q2_0;
    case QType::GGUF_MXFP4: return gguf::GgmlType::MXFP4;
    case QType::GGUF_NVFP4: return gguf::GgmlType::NVFP4;
    case QType::GGUF_PTQ1_0: return gguf::GgmlType::PTQ1_0;
    case QType::GGUF_Q1_0: return gguf::GgmlType::Q1_0;
    case QType::GGUF_Q4_1: return gguf::GgmlType::Q4_1;
    case QType::GGUF_Q5_1: return gguf::GgmlType::Q5_1;
    case QType::GGUF_TQ2_T: return gguf::GgmlType::TQ2_T;
    case QType::GGUF_TQK6: return gguf::GgmlType::TQK6;
    case QType::GGUF_TQK7: return gguf::GgmlType::TQK7;
    case QType::GGUF_TQP5: return gguf::GgmlType::TQP5;
    case QType::GGUF_TQP6: return gguf::GgmlType::TQP6;
    case QType::GGUF_TQP7: return gguf::GgmlType::TQP7;
    case QType::GGUF_T3_2:
        return gguf::GgmlType::T3_2;
    case QType::GGUF_TQ1_G: return gguf::GgmlType::TQ1_G;
    default: break;
    }
    throw std::invalid_argument("gguf: not a GGUF block format");
}

bool gguf_or_bf16(QType format) noexcept { return is_gguf(format) || format == QType::BF16; }

void require_gguf(const Weight& w, const char* label) {
    const auto block = gguf_block_shape(w.qtype);
    if (!is_gguf(w.qtype) || w.layout != QuantLayout::GgufBlocks || w.qdata == nullptr ||
        w.n <= 0 || w.k <= 0 || w.k % block.elements != 0 || w.k % 32 != 0) {
        throw std::invalid_argument(std::string(label) +
                                    ": expected a resident GGUF matrix over whole blocks");
    }
}

std::size_t gguf_project_workspace_bytes(std::span<const GgufShape> shapes,
                                         std::int32_t min_tokens, std::int32_t max_tokens) {
    if (shapes.empty() || min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("gguf workspace: invalid products or token interval");
    }
    const std::int32_t k = shapes.front().k;
    std::vector<GgufShape> blocks;
    std::size_t others = 0;
    for (const GgufShape& shape : shapes) {
        const bool stq = is_stq(shape.qtype);
        if (shape.qtype != QType::BF16 && !stq) {
            blocks.push_back(shape);
            continue;
        }
        if (shape.rows <= 0 || shape.k != k || k <= 0) {
            throw std::invalid_argument("gguf workspace: unsupported product geometry");
        }
        others = std::max(others, stq ? stq_project_bytes(shape.whole ? 0 : shape.rows, k, max_tokens)
                                      : bf16_project_bytes(shape.rows, k, min_tokens, max_tokens));
    }
    if (blocks.size() != shapes.size()) {
        return blocks.empty()
                   ? others
                   : std::max(others, gguf_project_workspace_bytes(blocks, min_tokens, max_tokens));
    }
    std::vector<int> layouts;
    std::size_t rows = 0;
    bool dequantized = false;
    for (const GgufShape& shape : shapes) {
        const auto block = gguf_block_shape(shape.qtype);
        if (!is_gguf(shape.qtype) || shape.rows <= 0 || shape.k != k || k <= 0 ||
            k % block.elements != 0 || k % 32 != 0) {
            throw std::invalid_argument("gguf workspace: unsupported product geometry");
        }
        const auto type = gguf_type(shape.qtype);
        if (matrix_kernel(shape.qtype, shape.rows)) {
            const int layout = gguf::matrix_activation_layout(type);
            if (std::find(layouts.begin(), layouts.end(), layout) == layouts.end()) {
                layouts.push_back(layout);
            }
        } else {
            dequantized = true;
        }
        rows = std::max<std::size_t>(rows, shape.rows);
    }
    // Every product may carry its own input gather, so each may quantize its own activation.
    const std::size_t activations = shapes.size();
    std::size_t widest            = 0;
    if (current_device_volta() && detail::sm70::takes(max_tokens)) {
        widest = sm70_project_bytes(activations, static_cast<std::int32_t>(rows), k, max_tokens);
    }
    std::int32_t vector = gguf::kMaxTypeVectorColumns;
    for (const GgufShape& shape : shapes) {
        vector = std::min(vector, gguf::vector_columns(gguf_type(shape.qtype)));
    }
    // A scope of GgufColumnsAlone takes up to gguf::kWideVectorColumns columns on the vector
    // kernel.
    if (min_tokens <= gguf::kWideVectorColumns) {
        const std::int32_t t = std::min(max_tokens, std::max(vector, gguf::kWideVectorColumns));
        WorkspaceLayoutBuilder layout;
        for (std::size_t i = 0; i < activations; ++i) {
            (void)layout.alloc_bytes(gguf::vector_activation_bytes(k, t));
        }
        widest = std::max(widest, layout.peak_bytes(1));
    }
    if (max_tokens > vector) {
        const std::int32_t t = max_tokens;
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(rows * t * sizeof(float));
        (void)layout.alloc_bytes(gguf::matrix_fixup_capacity_bytes());
        if (dequantized) {
            (void)layout.alloc_bytes(gguf::vector_activation_bytes(k, gguf::kMaxVectorColumns));
            (void)layout.alloc_bytes(kDequantizedScratchBytes);
        }
        for (std::size_t i = 0; i < std::max<std::size_t>(layouts.size(), 1) * activations; ++i) {
            (void)layout.alloc_bytes(gguf::matrix_activation_bytes(gguf::matrix_padded_k(k), t));
        }
        if (dequantized) { (void)layout.alloc_bytes(std::size_t(k) * t * 2); }
        widest = std::max(widest, layout.peak_bytes(1));
    }
    return widest;
}

void gguf_vector_project(std::span<const GgufVectorProduct> products, std::int32_t t,
                         cudaStream_t stream) {
    for (const auto& p : products) {
        require_gguf(*p.weight, "gguf vector product");
        if (p.branch != nullptr && p.out.epilogue != gguf::Epilogue::Store) {
            throw std::invalid_argument("gguf vector product: a branch takes Store products only");
        }
    }
    if (std::any_of(products.begin(), products.end(),
                    [](const GgufVectorProduct& p) { return p.branch != nullptr; })) {
        const CaptureDependencies from =
            capturing(stream) ? capture_dependencies(stream) : CaptureDependencies{};
        std::vector<GgufVectorProduct> line, forked;
        for (const auto& p : products) { (p.branch == nullptr ? line : forked).push_back(p); }
        gguf_vector_project(line, t, stream);
        while (!forked.empty()) {
            GraphBranch* branch = forked.front().branch;
            std::vector<GgufVectorProduct> mine, rest;
            for (const auto& p : forked) { (p.branch == branch ? mine : rest).push_back(p); }
            for (auto& p : mine) { p.branch = nullptr; }
            branch->fork(stream, from, [&] { gguf_vector_project(mine, t, stream); });
            forked.swap(rest);
        }
        return;
    }
    const auto same = [](const Weight& a, const Weight& b) {
        return a.qtype == b.qtype && a.k == b.k && row_bytes(a) == row_bytes(b);
    };
    const auto launch = [&](const Weight& w, std::span<const gguf::VectorJob> jobs) {
        for (std::size_t i = 0; i < jobs.size(); i += gguf::kMaxVectorJobs) {
            const std::size_t n = std::min<std::size_t>(gguf::kMaxVectorJobs, jobs.size() - i);
            gguf::vector_products(gguf_type(w.qtype), row_bytes(w), w.k, jobs.subspan(i, n), t,
                                  stream);
        }
    };
    struct Group {
        const Weight* weight;
        std::vector<gguf::VectorJob> jobs;
        std::int64_t rows = 0;
    };
    std::vector<bool> taken(products.size(), false);
    for (std::size_t begin = 0; begin < products.size();) {
        // A product whose epilogue reads an output launches alone, in its place.
        if (products[begin].out.epilogue != gguf::Epilogue::Store) {
            const Weight& w = *products[begin].weight;
            const gguf::VectorJob job{w.qdata, w.n, products[begin].activation, products[begin].out,
                                      w.output_rows};
            launch(w, {&job, 1});
            ++begin;
            continue;
        }
        // The Store products up to the next one write disjoint outputs and read only activations,
        // so their order is free: those of one block type, K and row size share launches, and in a
        // graph captured on an sm_90+ device the groups run as parallel branches, the fewest rows
        // first.
        std::size_t end = begin;
        while (end < products.size() && products[end].out.epilogue == gguf::Epilogue::Store) {
            ++end;
        }
        std::vector<Group> groups;
        for (std::size_t first = begin; first < end; ++first) {
            if (taken[first]) { continue; }
            Group& group = groups.emplace_back(Group{products[first].weight, {}});
            // An output-row gather takes a launch of its own (gguf::VectorJob::row_map).
            const bool alone = group.weight->output_rows != nullptr;
            for (std::size_t i = first; i < end; ++i) {
                const auto& p = products[i];
                if (taken[i] || (i != first && (alone || p.weight->output_rows != nullptr)) ||
                    !same(*group.weight, *p.weight)) {
                    continue;
                }
                taken[i] = true;
                group.jobs.push_back(
                    {p.weight->qdata, p.weight->n, p.activation, p.out, p.weight->output_rows});
                group.rows += p.weight->n;
            }
        }
        if (groups.size() == 1) {
            launch(*groups.front().weight, groups.front().jobs);
        } else {
            // Branches start with the fewest rows; elsewhere the groups keep their order.
            CaptureBranches branches(stream);
            if (branches.active()) {
                std::stable_sort(groups.begin(), groups.end(),
                                 [](const Group& a, const Group& b) { return a.rows < b.rows; });
            }
            for (std::size_t g = 0; g < groups.size(); ++g) {
                if (g > 0) { branches.next(); }
                launch(*groups[g].weight, groups[g].jobs);
            }
            branches.join();
        }
        begin = end;
    }
}

void gguf_project(const Tensor& x, std::span<const GgufProduct> products,
                  WorkspaceArena& workspace, cudaStream_t stream, const void* quantized_x) {
    require_activation(x, "gguf product");
    if (products.empty()) { return; }
    for (const auto& p : products) { require_product(x, p); }
    enum class Kind { Blocks, Bf16, Stq };
    const auto kind = [](const GgufProduct& p) {
        return p.weight->qtype == QType::BF16 ? Kind::Bf16
               : is_stq(p.weight->qtype)      ? Kind::Stq
                                              : Kind::Blocks;
    };
    if (std::any_of(products.begin(), products.end(),
                    [&](const GgufProduct& p) { return kind(p) != Kind::Blocks; })) {
        // In the caller's order, which a gate plane needs: each BF16 matrix alone, neighbours in
        // GGUF blocks together, and so STQ ones.
        for (std::size_t at = 0; at < products.size();) {
            const Kind mine = kind(products[at]);
            std::size_t end = at + 1;
            while (mine != Kind::Bf16 && end < products.size() && kind(products[end]) == mine) {
                ++end;
            }
            const auto run = products.subspan(at, end - at);
            switch (mine) {
            case Kind::Bf16: bf16_project(x, run.front(), workspace, stream); break;
            case Kind::Stq: stq_project(x, run, workspace, stream); break;
            case Kind::Blocks: gguf_project(x, run, workspace, stream, quantized_x); break;
            }
            at = end;
        }
        return;
    }
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    const auto* xb       = static_cast<const __nv_bfloat16*>(x.data);
    auto scope           = workspace.scope();
    std::vector<QType> types;
    for (const auto& p : products) { types.push_back(p.weight->qtype); }
    // An output-row gather (Weight::output_rows) reads its rows on the vector kernels only: such
    // a call takes their wide form past the type's own columns.
    const bool indexed = std::any_of(products.begin(), products.end(), [](const GgufProduct& p) {
        return p.weight->output_rows != nullptr;
    });
    if (indexed && std::find(types.begin(), types.end(), QType::GGUF_PTQ1_0) != types.end()) {
        throw std::invalid_argument("gguf product: PTQ1_0 takes no output-row gather");
    }
    if (indexed && t > gguf::kWideVectorColumns) {
        // Calls of at most gguf::kWideVectorColumns columns: the vector kernels give each column
        // the bits of a call of that column alone, so the split changes no value.
        for (const auto& p : products) {
            if (p.epilogue != GgufEpilogue::Store || p.branch != nullptr) {
                throw std::invalid_argument("gguf product: an output-row gather of more than " +
                                            std::to_string(gguf::kWideVectorColumns) +
                                            " columns takes Store products off a branch only");
            }
        }
        std::vector<GgufProduct> part(products.begin(), products.end());
        std::vector<Tensor> outs(products.size());
        for (std::int32_t c = 0; c < t; c += gguf::kWideVectorColumns) {
            const std::int32_t n = std::min(gguf::kWideVectorColumns, t - c);
            for (std::size_t i = 0; i < products.size(); ++i) {
                part[i] = products[i];
                if (part[i].f32 != nullptr) {
                    part[i].f32 += std::int64_t(c) * part[i].f32_rows;
                } else {
                    outs[i]     = products[i].out->slice(1, c, n);
                    part[i].out = &outs[i];
                }
            }
            gguf_project(x.slice(1, c, n), part, workspace, stream, nullptr);
        }
        return;
    }
    const bool wide = wide_vector(t, vector_columns(products), types) ||
                      (indexed && t > vector_columns(products));

    if (!wide && !indexed && current_device_volta() && detail::sm70::takes(t)) {
        sm70_project(x, products, workspace, stream);
        return;
    }

    if (t <= vector_columns(products) || wide) {
        struct Activation {
            const std::int32_t* columns;
            bool transposed;
            const void* data;
        };
        std::vector<Activation> activations;
        if (quantized_x != nullptr) {
            activations.push_back({nullptr, transposed(*products.front().weight, t), quantized_x});
        }
        std::vector<GgufVectorProduct> queued;
        queued.reserve(products.size());
        for (const auto& p : products) {
            const Weight& w  = *p.weight;
            const bool lanes = transposed(w, t);
            auto found       = std::find_if(activations.begin(), activations.end(),
                                            [&](const Activation& a) {
                                                return a.columns == w.input_columns &&
                                                       a.transposed == lanes;
                                            });
            if (found == activations.end()) {
                void* data = workspace.alloc_bytes(gguf::vector_activation_bytes(k, t)).data;
                gguf::quantize_vector_activation(xb, k, t, w.input_columns, data, stream, lanes);
                activations.push_back({w.input_columns, lanes, data});
                found = activations.end() - 1;
            }
            // Only the caller's activation outlives this call, as a branch needs it to.
            GraphBranch* branch = found->data == quantized_x && p.f32 == nullptr &&
                                          p.epilogue == GgufEpilogue::Store
                                      ? p.branch
                                      : nullptr;
            queued.push_back({&w, found->data, output(p, 0), branch});
        }
        gguf_vector_project(queued, t, stream);
        return;
    }

    struct Activation {
        int layout;
        const std::int32_t* columns;
        void* data;
    };
    std::vector<Activation> activations;
    std::int32_t plane_rows = 0;
    bool dequantized        = false;
    for (const auto& p : products) {
        plane_rows = std::max(plane_rows, p.weight->n);
        dequantized |= !matrix_kernel(*p.weight);
    }
    auto* plane = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(plane_rows) * t * sizeof(float)).data);
    void* fixup = workspace.alloc_bytes(gguf::matrix_fixup_capacity_bytes()).data;
    void* vector_activation = nullptr;
    void* scratch           = nullptr;
    if (dequantized) {
        vector_activation =
            workspace.alloc_bytes(gguf::vector_activation_bytes(k, gguf::kMaxVectorColumns)).data;
        scratch = workspace.alloc_bytes(kDequantizedScratchBytes).data;
    }

    for (const auto& p : products) {
        const Weight& w  = *p.weight;
        const auto type  = gguf_type(w.qtype);
        const bool direct = p.f32 != nullptr && p.epilogue == GgufEpilogue::Store;
        float* out        = direct ? p.f32 + p.row : plane;
        const std::int64_t stride = direct ? p.f32_rows : w.n;
        if (matrix_kernel(w)) {
            const int layout = gguf::matrix_activation_layout(type);
            auto found = std::find_if(activations.begin(), activations.end(), [&](const Activation& a) {
                return a.layout == layout && a.columns == w.input_columns;
            });
            // Rows that are not whole 256-value steps (Gemma 4's 2112- and 704-wide inputs) read
            // past their end into the next row and the zeros the loader places after the last
            // one, against an activation that is zero there.
            const bool padded = k % 512 != 0;
            if (found == activations.end()) {
                void* data = workspace.alloc_bytes(
                    gguf::matrix_activation_bytes(gguf::matrix_padded_k(k), t)).data;
                if (padded) {
                    gguf::quantize_matrix_activation_padded(type, xb, k, t, w.input_columns, data,
                                                            stream);
                } else {
                    gguf::quantize_matrix_activation(type, xb, k, t, w.input_columns, data, stream);
                }
                activations.push_back({layout, w.input_columns, data});
                found = activations.end() - 1;
            }
            try {
                if (p.f32 == nullptr &&
                    (p.epilogue == GgufEpilogue::Store || p.epilogue == GgufEpilogue::Accumulate)) {
                    const gguf::VectorOutput destination = output(p, 0);
                    gguf::matrix_product_bf16(type, w.qdata, row_bytes(w), w.n, k, found->data, t,
                                              destination.bf16, destination.column_stride, plane,
                                              fixup, stream,
                                              p.epilogue == GgufEpilogue::Accumulate,
                                              k % 256 != 0);
                    continue;
                }
                gguf::matrix_product(type, w.qdata, row_bytes(w), w.n, k, found->data, t, out,
                                     stride, fixup, stream, k % 256 != 0);
            } catch (const std::invalid_argument& e) { refuse_matrix(e, w, t); }
        } else if (t <= kDequantizedVectorColumns) {
            for (std::int32_t first = 0; first < t; first += gguf::kMaxVectorColumns) {
                const std::int32_t columns = std::min(gguf::kMaxVectorColumns, t - first);
                // A pass that PTQ1_0's lane kernel takes (one column on sm_80 and newer, up to
                // eight before) reads the transposed form.
                gguf::quantize_vector_activation(xb + std::int64_t(first) * k, k, columns,
                                                 w.input_columns, vector_activation, stream,
                                                 transposed(w, columns));
                gguf::vector_product(type, w.qdata, row_bytes(w), w.n, k, vector_activation,
                                     columns, output(p, first), stream);
            }
            continue;
        } else {
            const __nv_bfloat16* source = xb;
            if (w.input_columns != nullptr) {
                auto* gathered = static_cast<__nv_bfloat16*>(
                    workspace.alloc_bytes(std::size_t(k) * t * 2).data);
                gguf::gather_columns(xb, k, t, w.input_columns, gathered, stream);
                source = gathered;
            }
            gguf::dequantized_product(type, w.qdata, row_bytes(w), w.n, k, source, t, out, stride,
                                      scratch, kDequantizedScratchBytes, stream);
        }
        if (!direct) { gguf::store_plane(plane, w.n, w.n, t, output(p, 0), stream); }
    }
}

void gguf_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                 cudaStream_t stream, const void* quantized_x) {
    GgufProduct product{&w, &out, 0, GgufEpilogue::Store};
    if (out.dtype == DType::FP32) {
        if (!out.is_contiguous() || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
            throw std::invalid_argument("gguf linear: an FP32 out must be contiguous [N,T]");
        }
        product.f32      = static_cast<float*>(out.data);
        product.f32_rows = out.ne[0];
    }
    gguf_project(x, {&product, 1}, workspace, stream, quantized_x);
}

void gguf_linear_add(const Tensor& x, const Weight& w, Tensor& residual,
                     WorkspaceArena& workspace, cudaStream_t stream, const void* quantized_x) {
    const GgufProduct product{&w, &residual, 0, GgufEpilogue::Accumulate};
    gguf_project(x, {&product, 1}, workspace, stream, quantized_x);
}

std::size_t gguf_swiglu_workspace_bytes(const GgufShape& gate, const GgufShape* up,
                                        std::int32_t min_tokens, std::int32_t max_tokens) {
    if (up == nullptr) {
        const GgufShape halves[] = {{gate.qtype, gate.rows / 2, gate.k},
                                    {gate.qtype, gate.rows / 2, gate.k}};
        return gguf_project_workspace_bytes(halves, min_tokens, max_tokens) +
               std::size_t(gate.rows / 2) * max_tokens * sizeof(float) + 256;
    }
    const GgufShape parents[] = {gate, *up};
    return gguf_project_workspace_bytes(parents, min_tokens, max_tokens) +
           std::size_t(gate.rows) * max_tokens * sizeof(float) + 256;
}

void gguf_swiglu(const Tensor& x, const Weight& gate, const Weight* up, Tensor& out,
                 WorkspaceArena& workspace, cudaStream_t stream,
                 gguf::GateActivation activation, const void* quantized_x) {
    require_activation(x, "gguf swiglu");
    require_matrix(gate, "gguf swiglu gate");
    if (gate.output_rows != nullptr || (up != nullptr && up->output_rows != nullptr)) {
        throw std::invalid_argument("gguf swiglu: an output-row gather is not supported");
    }
    const std::int32_t t    = x.ne[1];
    const std::int32_t rows = out.ne[0];
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[1] != t) {
        throw std::invalid_argument("gguf swiglu: out must be contiguous BF16 [N,T]");
    }
    auto scope = workspace.scope();
    Weight gate_rows = gate;
    Weight up_rows;
    if (up == nullptr) {
        if (gate.n != 2 * rows) { throw std::invalid_argument("gguf swiglu: parent is not [gate; up]"); }
        if (is_stq(gate.qtype)) {
            orbit_swiglu(x, gate, out, workspace, stream, activation);
            return;
        }
        const QType type[] = {gate.qtype};
        if (gate.qtype != QType::BF16 &&
            (t <= gguf::vector_columns(gguf_type(gate.qtype)) ||
             wide_vector(t, gguf::vector_columns(gguf_type(gate.qtype)), type))) {
            const void* vector_input = quantized_x;
            if (vector_input == nullptr || gate.input_columns != nullptr) {
                void* own = workspace.alloc_bytes(gguf::vector_activation_bytes(gate.k, t)).data;
                gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.data), gate.k,
                                                 t, gate.input_columns, own, stream,
                                                 transposed(gate, t));
                vector_input = own;
            }
            gguf::vector_swiglu(gguf_type(gate.qtype), gate.qdata, row_bytes(gate), rows, gate.k,
                                vector_input, t, static_cast<__nv_bfloat16*>(out.data), rows,
                                stream, activation);
            return;
        }
        gate_rows.n = rows;
        up_rows     = gate;
        up_rows.n   = rows;
        up_rows.qdata = static_cast<const std::byte*>(gate.qdata) + std::int64_t(rows) * row_bytes(gate);
    } else {
        require_matrix(*up, "gguf swiglu up");
        if (gate.n != rows || up->n != rows || up->k != gate.k) {
            throw std::invalid_argument("gguf swiglu: gate and up must both be [N,K]");
        }
        up_rows = *up;
    }
    auto* gate_plane =
        static_cast<float*>(workspace.alloc_bytes(std::size_t(rows) * t * sizeof(float)).data);
    GgufProduct products[2];
    products[0].weight   = &gate_rows;
    products[0].f32      = gate_plane;
    products[0].f32_rows = rows;
    products[1].weight   = &up_rows;
    products[1].out      = &out;
    products[1].epilogue   = GgufEpilogue::GateProduct;
    products[1].gate       = gate_plane;
    products[1].activation = activation;
    gguf_project(x, products, workspace, stream, quantized_x);
}

void gguf_embedding(const Weight& table, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    require_matrix(table, "gguf embedding");
    if (ids.dtype != DType::I32 || !ids.is_contiguous() || out.dtype != DType::BF16 ||
        !out.is_contiguous() || out.ne[0] != table.k || out.numel() != std::int64_t(table.k) * ids.numel()) {
        throw std::invalid_argument("gguf embedding: expected I32 ids and BF16 [K, ids]");
    }
    table_rows(table, static_cast<const std::int32_t*>(ids.data),
               static_cast<std::int32_t>(ids.numel()), static_cast<__nv_bfloat16*>(out.data), table.k,
               stream);
}

void table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, float* out,
                std::int64_t stride, cudaStream_t stream) {
    require_matrix(table, "gguf table");
    if (is_stq(table.qtype)) {
        orbit_table_rows(table, ids, n, out, stride, stream);
        return;
    }
    if (table.qtype == QType::BF16) {
        gguf::bf16_rows(static_cast<const __nv_bfloat16*>(table.qdata), table.k, ids, n, out,
                        stride, stream);
        return;
    }
    gguf::dequantize_rows(gguf_type(table.qtype), table.qdata, row_bytes(table), table.k, ids, n,
                          out, stride, stream);
}

void table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, __nv_bfloat16* out,
                std::int64_t stride, cudaStream_t stream) {
    require_matrix(table, "gguf table");
    if (is_stq(table.qtype)) {
        orbit_table_rows(table, ids, n, out, stride, stream);
        return;
    }
    if (table.qtype == QType::BF16) {
        gguf::bf16_rows(static_cast<const __nv_bfloat16*>(table.qdata), table.k, ids, n, out,
                        stride, stream);
        return;
    }
    gguf::dequantize_rows(gguf_type(table.qtype), table.qdata, row_bytes(table), table.k, ids, n,
                          out, stride, stream);
}

} // namespace ninfer::ops::detail
