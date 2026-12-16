// The last 2048 positions of one lane and the full layer of another. Explicit softmax
// over the represented inputs checks the inclusive left edge and the noncausal right edge.
#include "ninfer/ops/dmtp.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int slots() {
    // Second request in a three-row batch. Columns one through six score tokens two to seven.
    auto ids = to_device(std::vector<int>{7, 11, 12, 14, 17, 18});
    DeviceBuffer tokens(8 * sizeof(int));
    Tensor t(tokens.p, DType::I32, {8});
    ops::dmtp::tokens(static_cast<int*>(ids.p) + 1, 3, t, nullptr);
    auto result = to_device(std::vector<int>(12, -1));
    ops::dmtp::store(t, static_cast<int*>(result.p) + 1, 3, 3, nullptr);
    cuda_synchronize();
    return from_device_i32(tokens, 8) !=
               std::vector<int>{11, 17, 248281, 248282, 248283, 248284, 248285, 248286} ||
           from_device_i32(result, 12) !=
               std::vector<int>{-1, 11, -1, -1, 17, -1, -1, 248281, -1, -1, -1, -1};
}

int branches() {
    constexpr int h = 2048, n = 8 * h;
    auto values = [](int count, int period) {
        std::vector<float> v(count);
        for (int i = 0; i < count; ++i) v[i] = float(i % period - period / 2) / 8;
        return v;
    };
    auto sig     = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto rounded = [](double x) { return double(bf16_to_f32(f32_to_bf16(float(x)))); };
    auto x = values(n, 19), res = values(h, 5), gain = values(4 * h, 7), gates = values(4 * n, 13);
    auto input = to_device_bf16(x), conditioner = to_device_bf16(res), gamma = to_device_bf16(gain),
         gates_d = to_device_bf16(gates);
    DeviceBuffer streams(4 * n * 2), norm(4 * n * 2), mixed(n * 2);
    Tensor state(streams.p, DType::BF16, {4 * h, 8}), normalized(norm.p, DType::BF16, {4 * h, 8}),
        y(mixed.p, DType::BF16, {h, 8});
    ops::dmtp::expand(Tensor(input.p, DType::BF16, {h, 8}), Tensor(conditioner.p, DType::BF16, {h}),
                      state, nullptr);
    ops::dmtp::normalize_streams(state, Tensor(gamma.p, DType::BF16, {4 * h}), normalized, nullptr);
    ops::dmtp::mix(normalized, Tensor(gates_d.p, DType::BF16, {4 * h, 8}), y, nullptr);
    cuda_synchronize();
    std::vector<double> initial(4 * n), expected(4 * n), total(n);
    for (int t = 0; t < 8; ++t) {
        double ss = 0;
        for (int i = 0; i < h; ++i) {
            double a = x[t * h + i] + (t == 1 ? res[i] : 0);
            ss += a * a;
        }
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < h; ++i) {
                int p       = (t * 4 + c) * h + i;
                initial[p]  = x[t * h + i] + (t == 1 ? res[i] : 0);
                expected[p] = initial[p] * (1 + gain[c * h + i]) / std::sqrt(ss / h + 1e-6);
                total[t * h + i] += rounded(rounded(expected[p]) * rounded(sig(gates[p]))) / 4;
            }
    }
    int errors = verify_pointwise("DMTP conditioner", from_device_bf16(streams, 4 * n), initial,
                                  {.absolute = 0, .relative = 0});
    errors += verify_pointwise("DMTP streams", from_device_bf16(norm, 4 * n), expected,
                               {.absolute = 1.e-6, .relative = .005});
    errors += verify_pointwise("DMTP mix", from_device_bf16(mixed, n), total,
                               {.absolute = 1.e-6, .relative = .005});

    auto kernel = values(4 * h, 11), coeff = values(8 * 512, 17);
    auto base = to_device_bf16(kernel), delta = to_device_bf16(coeff);
    for (int phase = 0; phase < 2; ++phase) {
        ops::dmtp::convolve(Tensor(input.p, DType::BF16, {h, 8}),
                            Tensor(base.p, DType::BF16, {4 * h}),
                            Tensor(delta.p, DType::BF16, {512, 8}), phase, y, nullptr);
        cuda_synchronize();
        for (int t = 0; t < 8; ++t)
            for (int i = 0; i < h; ++i) {
                double sum = 0;
                for (int j = 0; j <= 1 && j <= t; ++j)
                    sum += rounded(x[(t - j) * h + i] *
                                   (kernel[(2 * phase + j) * h + i] +
                                    coeff[t * 512 + (2 * phase + j) * 128 + i / 16]));
                total[t * h + i] = rounded(sum);
            }
        errors += verify_pointwise("DMTP convolution", from_device_bf16(mixed, n), total,
                                   {.absolute = 0, .relative = 0});
    }
    auto scales = values(32, 9);
    auto scale  = to_device_bf16(scales);
    x[0]        = 2048;
    x[n - 1]    = -2048;
    auto branch = to_device_bf16(x);
    ops::dmtp::inject(state, Tensor(branch.p, DType::BF16, {h, 8}),
                      Tensor(scale.p, DType::BF16, {4, 8}), true, nullptr);
    cuda_synchronize();
    for (int j = 0; j < 4 * n; ++j) {
        double a    = std::clamp(x[j / (4 * h) * h + j % h], -1000.f, 1000.f);
        expected[j] = initial[j] + rounded(a * rounded(2 * sig(scales[j / h] / 4)));
    }
    errors += verify_pointwise("DMTP injection", from_device_bf16(streams, 4 * n), expected,
                               {.absolute = 1.e-6, .relative = .005});
    auto a = values(4096, 23), b = values(4096, 31);
    auto gate = to_device_bf16(a), up = to_device_bf16(b),
         low = to_device_bf16(std::vector<float>(a.begin(), a.begin() + 2048));
    Tensor g(gate.p, DType::BF16, {512, 8}), l(low.p, DType::BF16, {256, 8});
    ops::dmtp::activate(l, nullptr);
    ops::dmtp::swiglu(g, Tensor(up.p, DType::BF16, {512, 8}), nullptr);
    cuda_synchronize();
    expected.resize(2048);
    for (int i = 0; i < 2048; ++i) expected[i] = a[i] / 4 * sig(a[i] / 4);
    errors += verify_pointwise("DMTP low rank", from_device_bf16(low, 2048), expected,
                               {.absolute = 1.e-6, .relative = .005});
    expected.resize(4096);
    for (int i = 0; i < 4096; ++i) expected[i] = a[i] * sig(a[i]) * b[i];
    return errors + verify_pointwise("DMTP SwiGLU", from_device_bf16(gate, 4096), expected,
                                     {.absolute = 1.e-6, .relative = .005});
}

int attention(bool window) {
    constexpr int n = 2049, d = 256, heads = 16, columns = 8;
    const int capacity = window ? 2048 : 4096;
    LayoutBuilder builder;
    const auto layout = plan_cyclic_kv_cache(builder, 1, capacity, 2, d, 2);
    DeviceBuffer storage(builder.finish(256, "DMTP test cache"));
    storage.fill(0);
    CyclicKVCache ring(DeviceSpan{storage.p, storage.bytes}, layout);
    const auto history = ring.layer_view(0);

    // Nonzero score and value on the two oldest tokens. In the sliding layer the oldest
    // slot is overwritten. Key rotation at position one uses the first RoPE frequency.
    std::vector<int> positions(n + 1);
    std::vector<float> keys((n + 1) * 2 * d), values(keys.size());
    for (int p = 0; p <= n; ++p) {
        positions[p] = p;
        for (int h = 0; h < 2; ++h) {
            const int base = (p * 2 + h) * d;
            if (p <= 1 || p == n) {
                keys[base]       = 2;
                keys[base + 64]  = 8;
                values[base + 3] = float((p + 2) * (h + 1));
            }
        }
    }
    auto pos = to_device(positions), lane = to_device(std::vector<int>{1}),
         count = to_device(std::vector<int>{n});
    auto k = to_device_bf16(keys), v = to_device_bf16(values);
    // The final column is padding. It must not replace the first live cyclic slot.
    ops::dmtp::append(Tensor(k.p, DType::BF16, {512, n + 1}),
                      Tensor(v.p, DType::BF16, {512, n + 1}), Tensor(pos.p, DType::I32, {n + 1, 1}),
                      Tensor(count.p, DType::I32, {1}), Tensor(lane.p, DType::I32, {1}), history,
                      nullptr);
    std::vector<float> query(columns * heads * d), block(columns * 2 * d), gate(query.size());
    for (int i = 0; i < columns * heads; ++i) {
        query[i * d]      = 1;
        query[i * d + 64] = 16;
    }
    block[14 * d + 3] = 64;
    block[15 * d + 3] = 128;
    auto q = to_device_bf16(query), g = to_device_bf16(gate), bv = to_device_bf16(block);
    DeviceBuffer bk(block.size() * 2), out(query.size() * 2);
    bk.fill(0);
    Tensor qv(q.p, DType::BF16, {heads * d, columns}), kv(bk.p, DType::BF16, {512, columns});
    Tensor y(out.p, DType::BF16, {heads * d, columns});
    ops::dmtp::attention(qv, kv, Tensor(bv.p, DType::BF16, {512, columns}),
                         Tensor(g.p, DType::BF16, {heads * d, columns}), history,
                         static_cast<int*>(count.p), static_cast<int*>(lane.p), window, y, nullptr);
    cuda_synchronize();
    std::vector<double> expected(query.size());
    for (int t = 0; t < columns; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int group = h / 8;
            double sum = 0, den = 0;
            for (int p = window ? n + t - 2048 : 0; p < n + columns; ++p) {
                const double score = p < 2 ? 8.0 + std::cos(double(n + t - p)) / 8 : 0.0;
                const double val =
                    p < n ? values[(p * 2 + group) * d + 3] : block[((p - n) * 2 + group) * d + 3];
                sum += std::exp(score) * val;
                den += std::exp(score);
            }
            expected[(t * heads + h) * d + 3] = sum / den * 0.5;
        }
    }
    return verify_pointwise(window ? "DMTP sliding" : "DMTP full",
                            from_device_bf16(out, query.size()), expected,
                            {.absolute = 1e-6, .relative = 0.005});
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    const int failures = slots() + branches() + attention(true) + attention(false);
    if (failures) std::cerr << "DMTP failures=" << failures << '\n';
    return failures ? 1 : 0;
}
