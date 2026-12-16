#include "models/dexter/library_products.h"

#include "ops/common/device_tier.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::dexter {
namespace {

// The row count each shape's algorithm is chosen at: a whole step's.
constexpr int kTextRows = 1152, kVisionRows = 3712, kVisionOutputs = 768;

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("dexter: cuBLASLt ") + what + ": " +
                                 cublasGetStatusString(status));
    }
}

} // namespace

struct LibraryProducts::Plan {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t weight = nullptr, x = nullptr, out = nullptr;
    cublasLtMatmulAlgo_t algorithm = {};
    bool valid                     = false;

    Plan(int outputs, int inputs, Result result, int rows) {
        check(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F), "descriptor");
        const auto set = [&](cublasLtMatmulDescAttributes_t attribute, auto value) {
            check(cublasLtMatmulDescSetAttribute(operation, attribute, &value, sizeof(value)),
                  "descriptor");
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        if (result == Result::BiasedSum) {
            set(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
        }
        check(cublasLtMatrixLayoutCreate(&weight, CUDA_R_16BF, inputs, outputs, inputs), "layout");
        check(cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, inputs, rows, inputs), "layout");
        check(cublasLtMatrixLayoutCreate(&out, result == Result::Plain ? CUDA_R_16BF : CUDA_R_32F,
                                         outputs, rows, outputs),
              "layout");
    }

    ~Plan() {
        if (out) { cublasLtMatrixLayoutDestroy(out); }
        if (x) { cublasLtMatrixLayoutDestroy(x); }
        if (weight) { cublasLtMatrixLayoutDestroy(weight); }
        if (operation) { cublasLtMatmulDescDestroy(operation); }
    }

    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;

    // The library's first choice without a workspace.
    void choose(cublasLtHandle_t handle) {
        cublasLtMatmulPreference_t preference = nullptr;
        check(cublasLtMatmulPreferenceCreate(&preference), "preference");
        const std::uint64_t workspace = 0;
        cublasLtMatmulHeuristicResult_t found{};
        int count = 0;
        valid     = cublasLtMatmulPreferenceSetAttribute(
                    preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
                    sizeof(workspace)) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulAlgoGetHeuristic(handle, operation, weight, x, out, out, preference,
                                               1, &found, &count) == CUBLAS_STATUS_SUCCESS &&
                count == 1 && found.state == CUBLAS_STATUS_SUCCESS && found.workspaceSize == 0;
        algorithm = found.algo;
        cublasLtMatmulPreferenceDestroy(preference);
    }

    // Another row count's choice, if the library accepts it here.
    void adopt(cublasLtHandle_t handle, const Plan& chosen) {
        algorithm = chosen.algorithm;
        cublasLtMatmulHeuristicResult_t found{};
        valid = chosen.valid &&
                cublasLtMatmulAlgoCheck(handle, operation, weight, x, out, out, &algorithm,
                                        &found) == CUBLAS_STATUS_SUCCESS &&
                found.workspaceSize == 0;
    }

    void run(cublasLtHandle_t handle, const void* inputs, const void* matrix, void* result,
             float keep, cudaStream_t stream) const {
        const float one = 1.0f;
        check(cublasLtMatmul(handle, operation, &one, matrix, weight, inputs, x, &keep, result, out,
                             result, out, &algorithm, nullptr, 0, stream),
              "product");
    }
};

LibraryProducts::LibraryProducts() {
    const auto tier = ops::current_device_tier();
    if (tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell) {
        check(cublasLtCreate(&handle_), "handle");
    }
}

LibraryProducts::~LibraryProducts() {
    plans_.clear();
    if (handle_) { cublasLtDestroy(handle_); }
}

LibraryProducts::Plan& LibraryProducts::plan(int outputs, int inputs, Result result, int rows) {
    auto& slot = plans_[{outputs, inputs, result, rows}];
    if (!slot) {
        slot                = std::make_unique<Plan>(outputs, inputs, result, rows);
        const int canonical = outputs == kVisionOutputs ? kVisionRows : kTextRows;
        if (rows == canonical) {
            slot->choose(handle_);
        } else {
            slot->adopt(handle_, plan(outputs, inputs, result, canonical));
        }
    }
    return *slot;
}

bool LibraryProducts::multiply(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                               __nv_bfloat16* out, int outputs, int inputs, int rows,
                               cudaStream_t stream) {
    if (!handle_) { return false; }
    const Plan& p = plan(outputs, inputs, Result::Plain, rows);
    if (!p.valid) { return false; }
    p.run(handle_, x, weight, out, 0.0f, stream);
    return true;
}

bool LibraryProducts::add(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias,
                          float* residual, int outputs, int inputs, int rows, cudaStream_t stream) {
    if (!handle_) { return false; }
    const Plan& p = plan(outputs, inputs, bias ? Result::BiasedSum : Result::Sum, rows);
    if (!p.valid) { return false; }
    if (bias) {
        check(cublasLtMatmulDescSetAttribute(p.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
                                             sizeof(bias)),
              "bias");
    }
    p.run(handle_, x, weight, residual, 1.0f, stream);
    return true;
}

} // namespace ninfer::models::dexter
