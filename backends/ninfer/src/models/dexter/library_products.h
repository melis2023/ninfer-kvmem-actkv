#pragma once

// Products through cuBLASLt, which beats the engine's own kernel where no epilogue follows or the
// epilogue is a sum, on the cards with BF16 tensor cores. An algorithm is chosen once for a shape
// and serves every row count, so a row's result does not depend on how many rows the pass has.

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <map>
#include <memory>
#include <tuple>

namespace ninfer::models::dexter {

class LibraryProducts {
public:
    LibraryProducts();
    ~LibraryProducts();
    LibraryProducts(const LibraryProducts&)            = delete;
    LibraryProducts& operator=(const LibraryProducts&) = delete;

    // Both return false when the device or the library has no route for the shape; nothing ran
    // then. `weight` is [outputs][inputs], `x` [rows][inputs].

    // out = x * weight
    [[nodiscard]] bool multiply(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                __nv_bfloat16* out, int outputs, int inputs, int rows,
                                cudaStream_t stream);
    // residual += x * weight + bias; `bias` may be null.
    [[nodiscard]] bool add(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias,
                           float* residual, int outputs, int inputs, int rows, cudaStream_t stream);

private:
    struct Plan;
    enum class Result { Plain, Sum, BiasedSum };
    [[nodiscard]] Plan& plan(int outputs, int inputs, Result result, int rows);

    cublasLtHandle_t handle_ = nullptr; // null where the device takes the engine's kernels
    std::map<std::tuple<int, int, Result, int>, std::unique_ptr<Plan>> plans_;
};

} // namespace ninfer::models::dexter
