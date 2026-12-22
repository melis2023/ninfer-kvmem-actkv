#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ops/linear/nvfp4/nvfp4_codec_unified.cuh"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

// All byte pairs at every finite, unsigned E4M3 scale, including the subnormal range.
__global__ void expand_pairs(unsigned* pairs) {
    const unsigned code = threadIdx.x;
    pairs[blockIdx.x * 256 + code] =
        ninfer::ops::detail::unified::nvfp4_scaled_pair_bf16<true>(code, blockIdx.x);
}

unsigned expected(unsigned nibble, unsigned scale) {
    constexpr float values[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const float factor = scale < 8 ? std::ldexp(float(scale), -9)
                                   : std::ldexp(1.0f + float(scale % 8) / 8, int(scale / 8) - 7);
    const float value = values[nibble & 7] * factor;
    return std::bit_cast<std::uint32_t>((nibble & 8) ? -value : value) >> 16;
}

} // namespace

int test_nvfp4_pairs() {
    constexpr unsigned scales = 127;
    std::vector<unsigned> pairs(scales * 256);
    ninfer::DeviceBuffer device(pairs.size() * sizeof(unsigned));
    expand_pairs<<<scales, 256>>>(static_cast<unsigned*>(device.p));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    device.copy_to_host(pairs.data(), device.bytes);
    for (unsigned scale = 0; scale < scales; ++scale) {
        for (unsigned code = 0; code < 256; ++code) {
            const unsigned ref = expected(code & 15, scale) | (expected(code >> 4, scale) << 16);
            if (pairs[scale * 256 + code] != ref) {
                std::cerr << "NVFP4 BF16 pair mismatch for code " << code << " and scale "
                          << scale << '\n';
                return 1;
            }
        }
    }
    return 0;
}
