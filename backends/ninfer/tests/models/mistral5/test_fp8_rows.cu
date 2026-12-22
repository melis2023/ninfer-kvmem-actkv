// Every E4M3 code of a target layer's cache row (kernels.h fp8_row) under every power of two of its
// 128, as the attention kernels widen sixteen of them at once (device_math.cuh widen16): the code's
// value times the power of two as an FP32 product, rounded to BF16, as the BF16 cache held it. The
// NaN codes 0x7f and 0xff and the exponent byte 255 (an infinite power) are left out: the cache's
// store writes neither.
#include "models/mistral5/device_math.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace k = ninfer::models::mistral5::kernels;

// Block e (the exponent byte), thread t: codes 16 t .. 16 t + 15.
__global__ void widen_all(unsigned short* out) {
    const unsigned e = blockIdx.x, t = threadIdx.x;
    unsigned w[4];
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned c = 16 * t + 4 * i;
        w[i]             = c | (c + 1) << 8 | (c + 2) << 16 | (c + 3) << 24;
    }
    uint4 lo, hi;
    k::widen16(make_uint4(w[0], w[1], w[2], w[3]), e, lo, hi);
    const unsigned o[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    for (int j = 0; j < 8; ++j) {
        out[e * 256 + 16 * t + 2 * j]     = static_cast<unsigned short>(o[j] & 0xffffU);
        out[e * 256 + 16 * t + 2 * j + 1] = static_cast<unsigned short>(o[j] >> 16);
    }
}

float e4m3_value(unsigned c) {
    const int e = int(c >> 3 & 15U), m = int(c & 7U);
    const float v = e ? std::ldexp(1.f + float(m) / 8.f, e - 7) : std::ldexp(float(m) / 8.f, -6);
    return c & 0x80U ? -v : v;
}

unsigned short bf16_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffU + (u >> 16 & 1U);
    return static_cast<unsigned short>(u >> 16);
}
} // namespace

// Empty when every widened code matches; else the first mismatch.
std::string fp8_rows_mismatch() {
    unsigned short* device = nullptr;
    if (cudaMalloc(&device, 256 * 256 * sizeof(unsigned short)) != cudaSuccess) {
        return "cudaMalloc of the widened codes failed";
    }
    widen_all<<<256, 16>>>(device);
    std::vector<unsigned short> got(256 * 256);
    const cudaError_t err = cudaMemcpy(got.data(), device, got.size() * sizeof(unsigned short),
                                       cudaMemcpyDeviceToHost);
    cudaFree(device);
    if (err != cudaSuccess) { return std::string("widening codes: ") + cudaGetErrorString(err); }
    for (unsigned e = 0; e < 255; ++e) {
        std::uint32_t bits = e << 23;
        float s;
        std::memcpy(&s, &bits, 4);
        for (unsigned c = 0; c < 256; ++c) {
            if ((c & 0x7fU) == 0x7fU) { continue; }
            const unsigned short want = bf16_rn(e4m3_value(c) * s);
            if (got[e * 256 + c] != want) {
                return "E4M3 code " + std::to_string(c) + " under exponent byte " +
                       std::to_string(e) + ": BF16 " + std::to_string(got[e * 256 + c]) +
                       ", expected " + std::to_string(want);
            }
        }
    }
    return {};
}
