// Standalone numerical tests for Loyal Puli TQ1_G: slice/row dequantization bit-exactness
// (both the 16-byte slice decoder and the scalar fallback kernel) and linear products over T.

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "largest_error.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

const std::array<float, 256>& scale_table() {
    static const std::array<float, 256> tbl = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) { t[i] = float(std::exp2((double(i) - 128.0) / 24.0)); }
        return t;
    }();
    return tbl;
}

std::vector<float> host_decode(const std::uint8_t* b, int rows, int row_bytes, int k) {
    static const std::uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const float gains[4]              = {0.62f, 0.86f, 1.12f, 1.48f};
    const auto& tab                   = scale_table();
    std::vector<float> out(std::size_t(rows) * k);
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* row = b + std::int64_t(r) * row_bytes;
        for (int blk = 0; blk < k / 256; ++blk) {
            const std::uint8_t* p = row + blk * 58;
            float* y              = out.data() + std::size_t(r) * k + blk * 256;
            for (int e = 0; e < 256; ++e) {
                const int c = e >> 4, j = e & 15;
                int byte, d;
                if (c < 10) {
                    byte = p[16 * (c & 1) + j];
                    d    = c >> 1;
                } else if (c < 15) {
                    byte = p[32 + j];
                    d    = c - 10;
                } else {
                    byte = p[48 + (j & 3)];
                    d    = j >> 2;
                }
                const int trit = ((((byte * kPow3[d]) & 0xFF) * 3) >> 8) - 1;
                const float a  = gains[(p[52 + c / 4] >> (2 * (c % 4))) & 3] * tab[p[56 + c / 8]];
                y[e]           = trit * a;
            }
        }
    }
    return out;
}

Weight make_weight(QType qtype, const void* data, int n, int k) {
    Weight w;
    w.qtype   = qtype;
    w.layout  = QuantLayout::GgufBlocks;
    w.qdata   = data;
    w.payload = data;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim       = 2;
    w.group_size = 256;
    w.group      = 256;
    return w;
}

int run_geometry(int k, std::mt19937& rng) {
    const int rows      = 16;
    const int row_bytes = (k / 256) * 58;
    std::vector<std::uint8_t> host(std::size_t(rows) * row_bytes + 64);
    for (auto& b : host) { b = std::uint8_t(rng() & 0xFF); }
    // Force known scale bytes in row 0 block 0 (s=0, 104, 128, 152, 255).
    const int svals[5] = {0, 104, 128, 152, 255};
    for (int i = 0; i < 5; ++i) { host[i] = std::uint8_t(svals[i]); }

    DeviceBuffer dev(host.size());
    dev.copy_from_host(host.data(), host.size());
    const auto* dptr    = static_cast<const std::uint8_t*>(dev.p);
    const auto expected = host_decode(host.data(), rows, row_bytes, k);

    // 1) Main path: aligned stride, 16-byte aligned output -> slice_dequantize.
    std::vector<float> got(std::size_t(rows) * k, 0.0f);
    DeviceBuffer out_dev(got.size() * 4);
    ops::gguf::dequantize_rows(ops::detail::gguf_type(QType::GGUF_TQ1_G), dptr, row_bytes, k,
                               nullptr, rows, static_cast<float*>(out_dev.p), k, nullptr);
    check(cudaDeviceSynchronize(), "dequantize_rows main");
    out_dev.copy_to_host(got.data(), got.size() * 4);
    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&got[i], &expected[i], 4) != 0) { ++mismatches; }
    }
    if (mismatches != 0) {
        std::cerr << "FAIL k=" << k << " slice_dequantize bit mismatches=" << mismatches << '\n';
        return 1;
    }

    // 2) Scalar fallback: non-multiple-of-8 out_row_stride (stride = k + 3).
    const int stride = k + 3;
    std::vector<float> got2(std::size_t(rows) * stride, -999.0f);
    DeviceBuffer out_dev2(got2.size() * 4);
    ops::gguf::dequantize_rows(ops::detail::gguf_type(QType::GGUF_TQ1_G), dptr, row_bytes, k,
                               nullptr, rows, static_cast<float*>(out_dev2.p), stride, nullptr);
    check(cudaDeviceSynchronize(), "dequantize_rows scalar");
    out_dev2.copy_to_host(got2.data(), got2.size() * 4);
    size_t scalar_bad = 0;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k; ++j) {
            const float a = got2[std::size_t(r) * stride + j];
            const float b = expected[std::size_t(r) * k + j];
            if (std::memcmp(&a, &b, 4) != 0) { ++scalar_bad; }
        }
    }
    if (scalar_bad != 0) {
        std::cerr << "FAIL k=" << k << " scalar fallback bit mismatches=" << scalar_bad << '\n';
        return 1;
    }

    // 3) Linear products at decode T = 1..8 plus wider prefill widths.
    const int n = 256;
    std::vector<std::uint8_t> wbytes(std::size_t(n) * row_bytes);
    for (auto& b : wbytes) { b = std::uint8_t(rng() & 0xFF); }
    DeviceBuffer wdev(wbytes.size());
    wdev.copy_from_host(wbytes.data(), wbytes.size());
    const Weight w = make_weight(QType::GGUF_TQ1_G, wdev.p, n, k);
    const auto w_exact = host_decode(wbytes.data(), n, row_bytes, k);

    const int max_t = 129;
    std::vector<__nv_bfloat16> xh(std::size_t(k) * max_t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) { v = __float2bfloat16(nd(rng)); }
    DeviceBuffer xdev(xh.size() * 2);
    xdev.copy_from_host(xh.data(), xh.size() * 2);
    WorkspaceArena workspace(1U << 28);

    for (int t : {1, 2, 4, 8, 9, 16, 33, 64, 65, 129}) {
        Tensor x(xdev.p, DType::BF16, {k, t});
        DeviceBuffer ydev(std::size_t(n) * t * 4);
        Tensor y(ydev.p, DType::FP32, {n, t});
        ops::detail::GgufProduct product;
        product.weight   = &w;
        product.f32      = static_cast<float*>(ydev.p);
        product.f32_rows = n;
        ops::detail::gguf_project(x, std::span<const ops::detail::GgufProduct>(&product, 1),
                                  workspace, nullptr);
        check(cudaDeviceSynchronize(), "gguf_project");
        std::vector<float> yh(std::size_t(n) * t);
        ydev.copy_to_host(yh.data(), yh.size() * 4);
        double num = 0, den = 0;
        for (int c = 0; c < t; ++c) {
            for (int r = 0; r < n; ++r) {
                double acc = 0;
                for (int j = 0; j < k; ++j) {
                    acc += double(w_exact[std::size_t(r) * k + j]) *
                           double(__bfloat162float(xh[std::size_t(c) * k + j]));
                }
                const double d = double(yh[std::size_t(c) * n + r]) - acc;
                num += d * d;
                den += acc * acc;
            }
        }
        const double rms = std::sqrt(num / std::max(den, 1e-30));
        if (!(rms < 2e-2)) {
            std::cerr << "FAIL linear k=" << k << " T=" << t << " rel_rms=" << rms << '\n';
            return 1;
        }
        std::cout << "  linear k=" << k << " T=" << t << " rel_rms=" << rms << '\n';
    }

    std::cout << "PASS geometry k=" << k << " (slice + scalar dequantize bit-exact)\n";
    return 0;
}

// The integer matrix kernel (T > vector_columns) against the vector kernel column by column: both
// quantize the BF16 activation to q8_1 and decode the same blocks, so their sums differ only in
// rounding order (the matrix kernel scales each 16-value chunk, the vector kernel each 32 values'
// slice pair).
int run_matrix_vs_vector(int k, std::mt19937& rng, int n = 256) {
    namespace g = ops::gguf;
    const int row_bytes = (k / 256) * 58;
    std::vector<std::uint8_t> wbytes(std::size_t(n) * row_bytes);
    for (auto& b : wbytes) { b = std::uint8_t(rng() & 0xFF); }
    DeviceBuffer wdev(wbytes.size());
    wdev.copy_from_host(wbytes.data(), wbytes.size());
    const std::int64_t n_rows = n;

    const int max_t = 256;
    std::vector<__nv_bfloat16> xh(std::size_t(k) * max_t);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) { v = __float2bfloat16(nd(rng)); }
    DeviceBuffer xdev(xh.size() * 2);
    xdev.copy_from_host(xh.data(), xh.size() * 2);

    const auto type = g::GgmlType::TQ1_G;
    DeviceBuffer vact(g::vector_activation_bytes(k, 1));
    DeviceBuffer mact(g::matrix_activation_bytes(g::matrix_padded_k(k), max_t));
    DeviceBuffer fixup(g::matrix_fixup_capacity_bytes());
    DeviceBuffer vout(std::size_t(n) * 4), mout(std::size_t(n) * max_t * 4);
    int failures = 0;
    for (const int t : {9, 16, 33, 169, 256}) {
        g::quantize_matrix_activation(type, static_cast<const __nv_bfloat16*>(xdev.p), k, t, nullptr,
                                      mact.p, nullptr);
        g::matrix_product(type, wdev.p, row_bytes, n, k, mact.p, t,
                          static_cast<float*>(mout.p), n_rows, fixup.p, nullptr, false, nullptr);
        check(cudaDeviceSynchronize(), "matrix product");
        std::vector<float> mh(std::size_t(n) * t);
        mout.copy_to_host(mh.data(), mh.size() * 4);

        double num = 0, den = 0, worst = 0;
        const int columns[] = {0, 1, t / 2, t - 1, t / 3, (2 * t) / 3};
        for (const int c : columns) {
            if (c < 0 || c >= t) { continue; }
            const auto* xc = static_cast<const __nv_bfloat16*>(xdev.p) + std::size_t(c) * k;
            g::quantize_vector_activation(xc, k, 1, nullptr, vact.p, nullptr, false);
            g::VectorOutput o;
            o.f32           = static_cast<float*>(vout.p);
            o.column_stride = n;
            g::vector_product(type, wdev.p, row_bytes, n, k, vact.p, 1, o, nullptr);
            check(cudaDeviceSynchronize(), "vector product");
            std::vector<float> vh(n);
            vout.copy_to_host(vh.data(), vh.size() * 4);
            for (int r = 0; r < n; ++r) {
                const double a = mh[std::size_t(c) * n + r], b = vh[r];
                const double d = a - b;
                num += d * d;
                den += b * b;
                ninfer::test::keep_largest(worst, std::abs(d));
            }
        }
        const double rms = std::sqrt(num / std::max(den, 1e-30));
        if (!(rms < 2e-3)) {
            std::cerr << "FAIL matrix vs vector k=" << k << " T=" << t << " rel_rms=" << rms
                      << " worst=" << worst << '\n';
            ++failures;
        }
        std::cout << "  matrix vs vector k=" << k << " T=" << t << " rel_rms=" << rms
                  << " worst=" << worst << '\n';
    }
    return failures;
}

// Both products against an independent FP32 reference (a CPU double-precision sum of the
// scalar-decoded weights times the BF16 input). The input is built from integers in [-127, 127]
// with one 127 in every 32-value group, so every q8_1 group has d = 1 and quantizes exactly:
// the only error left is the kernel's own accumulation/scaling, not activation quantization.
int run_fp32_reference(int k, std::mt19937& rng, int n = 256) {
    namespace g = ops::gguf;
    const int row_bytes = (k / 256) * 58;
    std::vector<std::uint8_t> wbytes(std::size_t(n) * row_bytes);
    for (auto& b : wbytes) { b = std::uint8_t(rng() & 0xFF); }
    DeviceBuffer wdev(wbytes.size());
    wdev.copy_from_host(wbytes.data(), wbytes.size());
    const auto w_exact = host_decode(wbytes.data(), n, row_bytes, k);

    const int max_t = 64;
    std::vector<__nv_bfloat16> xh(std::size_t(k) * max_t);
    std::uniform_int_distribution<int> id(-127, 127);
    for (int c = 0; c < max_t; ++c) {
        // Each 32-value q8_1 group: exact integers with amax = 127 (and its sum any integer).
        for (int base = 0; base < k; base += 32) {
            for (int j = 0; j < 32; ++j) {
                const int v = (j == 0) ? 127 : id(rng);
                xh[std::size_t(c) * k + base + j] = __float2bfloat16(float(v));
            }
        }
    }
    DeviceBuffer xdev(xh.size() * 2);
    xdev.copy_from_host(xh.data(), xh.size() * 2);

    const auto type = g::GgmlType::TQ1_G;
    DeviceBuffer vact(g::vector_activation_bytes(k, 8));
    DeviceBuffer mact(g::matrix_activation_bytes(g::matrix_padded_k(k), max_t));
    DeviceBuffer fixup(g::matrix_fixup_capacity_bytes());
    DeviceBuffer vout(std::size_t(n) * 8 * 4), mout(std::size_t(n) * max_t * 4);
    int failures = 0;

    auto check_against = [&](const char* kernel, int t, const std::vector<float>& got,
                             std::size_t col_stride) {
        double num = 0, den = 0, worst = 0;
        for (int c = 0; c < t; ++c) {
            for (int r = 0; r < n; ++r) {
                double ref = 0;
                for (int j = 0; j < k; ++j) {
                    ref += double(w_exact[std::size_t(r) * k + j]) *
                           double(__bfloat162float(xh[std::size_t(c) * k + j]));
                }
                const double got_val = got[std::size_t(c) * col_stride + r];
                const double d       = got_val - ref;
                num += d * d;
                den += ref * ref;
                ninfer::test::keep_largest(worst, std::abs(d));
            }
        }
        const double rms = std::sqrt(num / std::max(den, 1e-30));
        std::cout << "  fp32 ref " << kernel << " k=" << k << " T=" << t << " rel_rms=" << rms
                  << " worst=" << worst << '\n';
        // Exact-activation products: only FP32 accumulation / scale rounding remains.
        if (!(rms < 1e-6)) {
            std::cerr << "FAIL fp32 ref " << kernel << " k=" << k << " T=" << t
                      << " rel_rms=" << rms << '\n';
            ++failures;
        }
    };

    // Vector kernel (up to vector_columns(TQ1_G) = 8 columns).
    for (const int t : {1, 2, 4, 8}) {
        std::vector<float> got;
        for (int c = 0; c < t; ++c) {
            const auto* xc = static_cast<const __nv_bfloat16*>(xdev.p) + std::size_t(c) * k;
            g::quantize_vector_activation(xc, k, 1, nullptr, vact.p, nullptr, false);
            g::VectorOutput o;
            o.f32           = static_cast<float*>(vout.p);
            o.column_stride = 1;
            g::vector_product(type, wdev.p, row_bytes, n, k, vact.p, 1, o, nullptr);
            check(cudaDeviceSynchronize(), "vector product ref");
            std::vector<float> col(n);
            vout.copy_to_host(col.data(), col.size() * 4);
            got.insert(got.end(), col.begin(), col.end());
        }
        check_against("vector", t, got, n);
    }

    // Matrix kernel (used above vector_columns).
    for (const int t : {9, 16, 33, 64}) {
        g::quantize_matrix_activation(type, static_cast<const __nv_bfloat16*>(xdev.p), k, t, nullptr,
                                      mact.p, nullptr);
        g::matrix_product(type, wdev.p, row_bytes, n, k, mact.p, t,
                          static_cast<float*>(mout.p), n, fixup.p, nullptr, false, nullptr);
        check(cudaDeviceSynchronize(), "matrix product ref");
        std::vector<float> mh(std::size_t(n) * t);
        mout.copy_to_host(mh.data(), mh.size() * 4);
        check_against("matrix", t, mh, n);
    }
    return failures;
}

// Times the vector kernel and the integer matrix kernel at several widths for a Puli projection
// shape. Informational: prints microseconds per call.
void run_timing(std::mt19937& rng) {
    namespace g = ops::gguf;
    const int k = 6656, n = 4096;
    const int row_bytes = (k / 256) * 58;
    std::vector<std::uint8_t> wbytes(std::size_t(n) * row_bytes);
    for (auto& b : wbytes) { b = std::uint8_t(rng() & 0xFF); }
    DeviceBuffer wdev(wbytes.size());
    wdev.copy_from_host(wbytes.data(), wbytes.size());
    const auto type = g::GgmlType::TQ1_G;
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    constexpr int iters = 50;
    for (const int t : {8, 16, 32, 64}) {
        std::vector<__nv_bfloat16> xh(std::size_t(k) * t);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : xh) { v = __float2bfloat16(nd(rng)); }
        DeviceBuffer xdev(xh.size() * 2);
        xdev.copy_from_host(xh.data(), xh.size() * 2);
        DeviceBuffer vact(g::vector_activation_bytes(k, t));
        DeviceBuffer mact(g::matrix_activation_bytes(g::matrix_padded_k(k), t));
        DeviceBuffer out(std::size_t(n) * t * 4);
        DeviceBuffer fixup(g::matrix_fixup_capacity_bytes());
        g::quantize_vector_activation(static_cast<const __nv_bfloat16*>(xdev.p), k, t, nullptr,
                                      vact.p, nullptr, false);
        g::quantize_matrix_activation(type, static_cast<const __nv_bfloat16*>(xdev.p), k, t, nullptr,
                                      mact.p, nullptr);
        g::VectorOutput o;
        o.f32           = static_cast<float*>(out.p);
        o.column_stride = n;
        g::vector_product(type, wdev.p, row_bytes, n, k, vact.p, t, o, nullptr);
        g::matrix_product(type, wdev.p, row_bytes, n, k, mact.p, t, static_cast<float*>(out.p), n,
                          fixup.p, nullptr, false, nullptr);
        check(cudaDeviceSynchronize(), "warm");
        float vec_ms = 0, mat_ms = 0;
        check(cudaEventRecord(a), "rec");
        for (int i = 0; i < iters; ++i) {
            g::vector_product(type, wdev.p, row_bytes, n, k, vact.p, t, o, nullptr);
        }
        check(cudaEventRecord(b), "rec");
        check(cudaEventSynchronize(b), "sync");
        check(cudaEventElapsedTime(&vec_ms, a, b), "elapsed");
        check(cudaEventRecord(a), "rec");
        for (int i = 0; i < iters; ++i) {
            g::matrix_product(type, wdev.p, row_bytes, n, k, mact.p, t,
                              static_cast<float*>(out.p), n, fixup.p, nullptr, false, nullptr);
        }
        check(cudaEventRecord(b), "rec");
        check(cudaEventSynchronize(b), "sync");
        check(cudaEventElapsedTime(&mat_ms, a, b), "elapsed");
        std::cout << "  timing [4096,6656] T=" << t << ": vector "
                  << (vec_ms / iters * 1000.0f) << " us, matrix "
                  << (mat_ms / iters * 1000.0f) << " us\n";
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    int failures = 0;
    std::mt19937 rng(12345);
    for (int k : {1536, 6656, 4096, 19968}) { failures += run_geometry(k, rng); }
    for (int k : {1536, 6656}) { failures += run_matrix_vs_vector(k, rng); }
    for (int k : {1536, 6656}) { failures += run_fp32_reference(k, rng); }
    // The Puli projection shapes at prefill widths: q [4096, 6656], k [256, 6656], down
    // [6656, 19968], gate [19968, 6656].
    for (const auto [k, rows] : {std::pair{6656, 4096}, std::pair{6656, 256}, std::pair{19968, 6656},
                                 std::pair{6656, 19968}}) {
        failures += run_matrix_vs_vector(k, rng, rows);
    }
    run_timing(rng);
    if (failures != 0) {
        std::cerr << "FAILED: " << failures << " geometry groups\n";
        return 1;
    }
    std::cout << "ALL TQ1_G tests passed\n";
    return 0;
}
