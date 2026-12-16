#pragma once

// The integer arithmetic between a JPEG's coefficients and the model's pixels, as the release
// computes it: libjpeg-turbo's accurate inverse DCT, its triangle chroma upsampling and YCbCr
// conversion (what Pillow decodes with), then PyTorch's antialiased uint8 bilinear resize with its
// 16-bit weights. The same inline functions run in the device kernels and in the host tests, so the
// pixels the model reads are the release's, value for value.

#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#    define NINFER_DEXTER_HD __host__ __device__ __forceinline__
#else
#    define NINFER_DEXTER_HD inline
#endif

namespace ninfer::models::dexter {

NINFER_DEXTER_HD std::uint8_t clamp_u8(int value) {
    return static_cast<std::uint8_t>(value < 0 ? 0 : value > 255 ? 255 : value);
}

// One 8-point pass of jidctint.c: `shift` is 11 for columns and 18 for rows.
NINFER_DEXTER_HD void idct_pass(const int* in, int stride_in, int* out, int stride_out, int shift) {
    const int round = 1 << (shift - 1);
    int z2          = in[2 * stride_in];
    int z3          = in[6 * stride_in];
    int z1          = (z2 + z3) * 4433;
    int tmp2        = z1 - z3 * 15137;
    int tmp3        = z1 + z2 * 6270;
    z2              = in[0];
    z3              = in[4 * stride_in];
    int tmp0        = (z2 + z3) * 8192;
    int tmp1        = (z2 - z3) * 8192;
    const int even0 = tmp0 + tmp3, even3 = tmp0 - tmp3;
    const int even1 = tmp1 + tmp2, even2 = tmp1 - tmp2;
    tmp0         = in[7 * stride_in];
    tmp1         = in[5 * stride_in];
    tmp2         = in[3 * stride_in];
    tmp3         = in[1 * stride_in];
    z1           = tmp0 + tmp3;
    z2           = tmp1 + tmp2;
    z3           = tmp0 + tmp2;
    int z4       = tmp1 + tmp3;
    const int z5 = (z3 + z4) * 9633;
    tmp0 *= 2446;
    tmp1 *= 16819;
    tmp2 *= 25172;
    tmp3 *= 12299;
    z1 *= -7373;
    z2 *= -20995;
    z3 = z3 * -16069 + z5;
    z4 = z4 * -3196 + z5;
    tmp0 += z1 + z3;
    tmp1 += z2 + z4;
    tmp2 += z2 + z3;
    tmp3 += z1 + z4;
    out[0 * stride_out] = (even0 + tmp3 + round) >> shift;
    out[7 * stride_out] = (even0 - tmp3 + round) >> shift;
    out[1 * stride_out] = (even1 + tmp2 + round) >> shift;
    out[6 * stride_out] = (even1 - tmp2 + round) >> shift;
    out[2 * stride_out] = (even2 + tmp1 + round) >> shift;
    out[5 * stride_out] = (even2 - tmp1 + round) >> shift;
    out[3 * stride_out] = (even3 + tmp0 + round) >> shift;
    out[4 * stride_out] = (even3 - tmp0 + round) >> shift;
}

// Dequantized coefficients (row-major) to samples; `block` is also the workspace.
NINFER_DEXTER_HD void idct_block(int* block, std::uint8_t* out, int stride) {
    int work[8];
    for (int column = 0; column < 8; ++column) {
        idct_pass(block + column, 8, work, 1, 11);
        for (int row = 0; row < 8; ++row) { block[row * 8 + column] = work[row]; }
    }
    for (int row = 0; row < 8; ++row) {
        idct_pass(block + row * 8, 1, work, 1, 18);
        for (int column = 0; column < 8; ++column) {
            out[row * stride + column] = clamp_u8(work[column] + 128);
        }
    }
}

// One decoded component: `width` x `height` real samples in rows of `stride`; its sampling factors
// are `h` of `h_max` and `v` of `v_max`.
struct SamplePlane {
    const std::uint8_t* data = nullptr;
    int stride = 0, width = 0, height = 0;
    int h = 1, v = 1, h_max = 1, v_max = 1;
};

// The component at image pixel (x, y): libjpeg-turbo's "fancy" upsampling for 2:1 ratios, and
// replication for every other.
NINFER_DEXTER_HD int sample_at(const SamplePlane& p, int x, int y) {
    const bool half_w = p.h_max == 2 * p.h, half_h = p.v_max == 2 * p.v;
    const bool full_w = p.h_max == p.h, full_h = p.v_max == p.v;
    if (full_w && full_h) { return p.data[y * p.stride + x]; }
    if (half_w && p.width > 2 && (half_h || full_h)) {
        const int c     = x >> 1;
        const int other = (x & 1) ? c + 1 : c - 1;
        const bool edge = other < 0 || other >= p.width;
        if (full_h) {
            const std::uint8_t* row = p.data + y * p.stride;
            return edge ? row[c] : (row[c] * 3 + row[other] + ((x & 1) ? 2 : 1)) >> 2;
        }
        const int r            = y >> 1;
        int r2                 = (y & 1) ? r + 1 : r - 1;
        r2                     = r2 < 0 ? 0 : r2 >= p.height ? p.height - 1 : r2;
        const std::uint8_t* at = p.data + r * p.stride;
        const std::uint8_t* by = p.data + r2 * p.stride;
        const int near         = at[c] * 3 + by[c];
        const int bias         = (x & 1) ? 7 : 8;
        if (edge) { return (near * 4 + bias) >> 4; }
        return (near * 3 + at[other] * 3 + by[other] + bias) >> 4;
    }
    if (full_w && half_h) {
        const int r = y >> 1;
        int r2      = (y & 1) ? r + 1 : r - 1;
        r2          = r2 < 0 ? 0 : r2 >= p.height ? p.height - 1 : r2;
        return (p.data[r * p.stride + x] * 3 + p.data[r2 * p.stride + x] + ((y & 1) ? 2 : 1)) >> 2;
    }
    return p.data[(y * p.v / p.v_max) * p.stride + x * p.h / p.h_max];
}

struct Rgb {
    std::uint8_t r, g, b;
};

NINFER_DEXTER_HD Rgb ycc_to_rgb(int y, int cb, int cr) {
    cb -= 128;
    cr -= 128;
    return {clamp_u8(y + ((91881 * cr + 32768) >> 16)),
            clamp_u8(y + ((-22554 * cb - 46802 * cr + 32768) >> 16)),
            clamp_u8(y + ((116130 * cb + 32768) >> 16))};
}

// One axis of the antialiased resize: output i reads `taps` inputs from first[i], weighted by
// weights[i * taps ..] / 2^precision (padding taps weigh zero).
struct ResizeAxis {
    int inputs = 0, outputs = 0, taps = 0, precision = 0;
    std::vector<std::int32_t> first;
    std::vector<std::int16_t> weights;
};

[[nodiscard]] ResizeAxis resize_axis(int inputs, int outputs);

NINFER_DEXTER_HD std::uint8_t resize_round(int sum, int precision) {
    return clamp_u8((sum + (1 << (precision - 1))) >> precision);
}

} // namespace ninfer::models::dexter
