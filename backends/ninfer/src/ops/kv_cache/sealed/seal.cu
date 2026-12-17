// ninfer::ops::sealed - sealing pages whose edge rows lie in the edge store: the Program calls it
// once a sequence's committed rows fill a page (docs/maintainer/sealed-kv.md).
#include "ops/kv_cache/sealed/seal.cuh"

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/common/load_kernel.h"
#include "ops/kv_cache/sealed/launch.h"

#include <stdexcept>

namespace ninfer::ops::sealed {

namespace {

struct Jobs {
    SealJob job[kSealJobs];
};

template <int D, int Bits, bool Values, ValueOrder Order>
__global__ void __launch_bounds__(D) seal_statistics_kernel(Jobs jobs, std::int64_t source_stride) {
    const int head    = static_cast<int>(blockIdx.x);
    const SealJob job = jobs.job[blockIdx.y];
    seal_statistics<D, Bits, Values, Order>(
        job.source + source_stride * head,
        job.destination + static_cast<std::int64_t>(SealedPage<Bits>::bytes(D)) * head);
}

template <int D, int Bits, bool Values, ValueOrder Order>
__global__ void __launch_bounds__(kLanes) seal_codes_kernel(Jobs jobs, std::int64_t source_stride) {
    const int head    = static_cast<int>(blockIdx.x);
    const SealJob job = jobs.job[blockIdx.y];
    seal_codes<D, Bits, Values, Order>(
        job.source + source_stride * head,
        job.destination + static_cast<std::int64_t>(SealedPage<Bits>::bytes(D)) * head,
        static_cast<int>(blockIdx.z) * kLanes);
}

} // namespace

void launch_seal(const SealJob* jobs, std::int32_t count, bool values, Format format,
                 std::int32_t head_dim, std::int32_t heads, std::int64_t source_stride,
                 cudaStream_t stream) {
    if (count <= 0) { return; }
    if (count > kSealJobs || heads <= 0) {
        throw std::invalid_argument("sealed KV: bad seal launch");
    }
    Jobs table{};
    for (std::int32_t i = 0; i < count; ++i) { table.job[i] = jobs[i]; }
    const bool known = with_seal_shape(
        head_dim, values ? format.value_bits : format.key_bits, values, format.order,
        [&]<int D, int Bits, bool Values, ValueOrder Order>() {
            seal_statistics_kernel<D, Bits, Values, Order>
                <<<dim3(heads, count), D, 0, stream>>>(table, source_stride);
            CUDA_CHECK(cudaGetLastError());
            seal_codes_kernel<D, Bits, Values, Order>
                <<<dim3(heads, count, D / kLanes), kLanes, 0, stream>>>(table, source_stride);
            CUDA_CHECK(cudaGetLastError());
        });
    if (!known) { throw std::invalid_argument("sealed KV: unsupported seal shape"); }
}

void load_seal(std::int32_t head_dim, Format format) {
    for (const bool values : {false, true}) {
        const bool known =
            with_seal_shape(head_dim, values ? format.value_bits : format.key_bits, values,
                            format.order, [&]<int D, int Bits, bool Values, ValueOrder Order>() {
                                load_kernel(seal_statistics_kernel<D, Bits, Values, Order>);
                                load_kernel(seal_codes_kernel<D, Bits, Values, Order>);
                            });
        if (!known) { throw std::invalid_argument("sealed KV: unsupported seal shape"); }
    }
}

} // namespace ninfer::ops::sealed
