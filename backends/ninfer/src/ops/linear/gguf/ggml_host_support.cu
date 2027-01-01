// The two host functions that third_party/ggml-quants/src/ggml-cuda/common.cuh declares and
// llama.cpp defines in ggml-cuda.cu, a file the vendored subset does not carry. The host side of a
// kernel unit refers to them from inline functions, so a build that keeps those (an unoptimized
// one, or another host compiler) does not link without these.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

int ggml_cuda_get_device() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 0; // the callers key a cache with it; the CUDA call that follows reports the failure
    }
    return device;
}

void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line,
                     const char* msg) {
    std::fprintf(stderr, "ggml-cuda error at %s:%d in %s\n  statement: %s\n  reason: %s\n", file,
                 line, func, stmt ? stmt : "?", msg ? msg : "?");
    std::fflush(stderr);
    std::abort();
}
