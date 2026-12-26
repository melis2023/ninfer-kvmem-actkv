// The two input rotations of the product follow one rule: hadamard_transform (Ternary Bonsai,
// Loyal) writes the bits that a round of OrbitQuant's RPBH writes with the identity permutation,
// the same signs and the same block. A stored matrix of either kind is then rotated the same way by
// both.
#include "core/device.h"
#include "ninfer/ops/hadamard_transform.h"
#include "ops/op_tester.h"
#include "orbitquant/rpbh_cuda.h"

#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
namespace stq = orbitquant::stq;

int run_case(std::int32_t k, std::int32_t columns, std::int32_t block, std::uint32_t seed) {
    const std::string label = "K=" + std::to_string(k) + " T=" + std::to_string(columns) +
                              " block=" + std::to_string(block);
    if (!stq::cuda::rotation_supported(k, block)) {
        std::cout << "skipped, no RPBH kernel here: " << label << "\n";
        return 0;
    }
    const std::size_t count = std::size_t(k) * std::size_t(columns);
    std::vector<float> values(count), drawn(static_cast<std::size_t>(k));
    fill_uniform(values, seed, -4.0F, 4.0F);
    fill_uniform(drawn, seed + 1U, -1.0F, 1.0F);
    std::vector<std::uint16_t> input(count), bf16_signs(drawn.size());
    std::vector<std::int8_t> int8_signs(drawn.size());
    std::vector<std::int32_t> identity(drawn.size());
    std::iota(identity.begin(), identity.end(), 0);
    for (std::size_t i = 0; i < count; ++i) { input[i] = f32_to_bf16(values[i]); }
    for (std::size_t i = 0; i < drawn.size(); ++i) {
        int8_signs[i] = drawn[i] < 0.0F ? -1 : 1;
        bf16_signs[i] = f32_to_bf16(float(int8_signs[i]));
    }

    const DeviceBuffer x           = to_device(input);
    const DeviceBuffer signs       = to_device(bf16_signs);
    const DeviceBuffer rpbh_signs  = to_device(int8_signs);
    const DeviceBuffer permutation = to_device(identity);
    DeviceBuffer ours(count * sizeof(std::uint16_t)), theirs(count * sizeof(std::uint16_t));
    DeviceContext device;
    Tensor out(ours.p, DType::BF16, {k, columns});
    ops::hadamard_transform(Tensor(x.p, DType::BF16, {k, columns}),
                            HadamardSigns{Tensor(signs.p, DType::BF16, {k}), block}, false, out,
                            device.stream);
    stq::cuda::rotate(x.p, stq::ValueType::kBfloat16, columns,
                      {.permutation = static_cast<const std::int32_t*>(permutation.p),
                       .signs       = static_cast<const std::int8_t*>(rpbh_signs.p),
                       .dim         = k,
                       .block       = block},
                      theirs.p, device.stream);
    cuda_synchronize(device.stream);
    return verify_exact(("RPBH and hadamard_transform " + label).c_str(),
                        from_device<std::uint16_t>(ours, count),
                        from_device<std::uint16_t>(theirs, count));
}

} // namespace

int main() {
    int failures       = 0;
    std::uint32_t seed = 4100;
    for (const std::int32_t columns : {1, 7, 130}) {
        failures += run_case(5120, columns, 1024, seed += 2);
        failures += run_case(17408, columns, 1024, seed += 2);
        failures += run_case(4096, columns, 4096, seed += 2);
        failures += run_case(12288, columns, 4096, seed += 2);
        failures += run_case(2560, columns, 512, seed += 2);
        failures += run_case(9216, columns, 512, seed += 2);
    }
    if (failures == 0) { std::cout << "OK hadamard_transform and RPBH\n"; }
    return failures == 0 ? 0 : 1;
}
