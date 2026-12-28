#pragma once

#include <cuda_runtime.h>

#include <vector>

namespace orbitquant::stq::cuda {

// What the kernels for a call are chosen by. The driver is asked once for all GPUs: its answers take
// a part of the time of a short call.
struct Gpu {
  int generation;  // compute capability times 10
  int processors;  // multiprocessors
  int shared;      // bytes of shared memory that a block can have
  int cache;       // bytes of the L2 cache
};

// The current GPU. Check: throws if a CUDA call failed.
template <typename Check>
const Gpu& current_gpu(Check check) {
  static const std::vector<Gpu> gpus = [&] {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    std::vector<Gpu> all;
    for (int device = 0; device < count; ++device) {
      cudaDeviceProp p;
      int shared = 0;
      check(cudaGetDeviceProperties(&p, device));
      check(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
      all.push_back({p.major * 10 + p.minor, p.multiProcessorCount, shared, p.l2CacheSize});
    }
    return all;
  }();
  int device = 0;
  check(cudaGetDevice(&device));
  return gpus.at(device);
}

}  // namespace orbitquant::stq::cuda
