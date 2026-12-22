#include "models/direction.h"
#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace ninfer;

namespace {
// Non-orthogonal adapters share an output. Compute each dot independently in FP64 on
// the represented input, then check every element and the unedited lane.
template <class T>
void check(int width) {
    models::DirectionPlan plan;
    plan.width    = width;
    plan.adapters = 2;
    plan.layers.resize(1);
    plan.layers[0][0] = {0, 4};
    plan.factors      = {1.5F, 1.5F, 0.75F, 0.75F};
    plan.owners       = {0, 0, 1, 1};
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < width; ++i) {
            plan.basis.push_back(
                float(std::sin(i * (.015 + .002 * j) + j) / std::sqrt(width / 2.0)));
        }
    }
    models::DirectionState state;
    state.init(&plan, 3);
    const std::array<std::array<float, 2>, 3> scales{{{0, 0}, {1, 0}, {-.5F, 1.25F}}};
    for (unsigned s = 0; s < 3; ++s) { state.set(s, scales[s], nullptr); }
    const int slots[] = {1, 0, 2, 1};
    DeviceBuffer lanes(sizeof(slots));
    lanes.copy_from_host(slots, sizeof(slots));
    for (bool single : {false, true}) {
        std::vector<T> input(4 * width);
        for (int i = 0; i < 4 * width; ++i) {
            input[i] = T(float(.7 * std::sin(.015 * i) + .1 * std::cos(.019 * i)));
        }
        DeviceBuffer data(input.size() * sizeof(T));
        data.copy_from_host(input.data(), data.bytes);
        state.project(0, models::DirectionSite::Attention, data.p, !std::is_same_v<T, float>, 4,
                      single ? nullptr : static_cast<int*>(lanes.p), 2, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            throw std::runtime_error("projection launch failed");
        }
        auto out = input;
        data.copy_to_host(out.data(), data.bytes);
        for (int row = 0; row < 4; ++row) {
            int slot = single ? 2 : slots[row];
            std::vector<double> expected(width);
            for (int i = 0; i < width; ++i) { expected[i] = float(input[row * width + i]); }
            for (int d = 0; d < 4; ++d) {
                double dot = 0;
                for (int i = 0; i < width; ++i) {
                    dot += double(plan.basis[d * width + i]) * float(input[row * width + i]);
                }
                dot *= double(scales[slot][plan.owners[d]]) * plan.factors[d];
                for (int i = 0; i < width; ++i) { expected[i] -= dot * plan.basis[d * width + i]; }
            }
            for (int i = 0; i < width; ++i) {
                const double err = std::abs(float(out[row * width + i]) - expected[i]);
                const double bound =
                    slot == 0
                        ? 0
                        : 3e-6 + (!std::is_same_v<T, float> ? std::abs(expected[i]) / 256 : 0);
                if (!(err <= bound)) {
                    throw std::runtime_error("projection differs from FP64 reference");
                }
            }
        }
    }
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
    check<__nv_bfloat16>(2048);
    for (int width : {2048, 2304, 5120}) { check<float>(width); }
    std::cout << "ok\n";
    return 0;
}
