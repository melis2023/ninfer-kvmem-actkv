#pragma once

// A patterned GGUF Q8_0 matrix with its exact values, for the tests of Ops that take GGUF parents
// beside BF16 ones.

#include "core/qtype.h"
#include "core/weight.h"
#include "ops/quantized_weight.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::test::gguf_q8_0 {

struct HostWeight {
    static constexpr std::int32_t kValues     = 32;
    static constexpr std::size_t kBlock       = 34;     // the FP16 scale, then 32 INT8 codes
    static constexpr std::uint16_t kScaleBits = 0x1000; // 2^-11
    // Zeros behind the blocks, which a kernel's last step may read.
    static constexpr std::size_t kTail = 512;

    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::uint8_t> payload;
    std::vector<double> logical; // [n, k]

    HostWeight(std::int32_t rows, std::int32_t columns, std::uint32_t seed) : n(rows), k(columns) {
        const std::size_t blocks = static_cast<std::size_t>(n) * (k / kValues);
        payload.assign(blocks * kBlock + kTail, 0);
        logical.resize(blocks * kValues);
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint8_t* block = payload.data() + b * kBlock;
            block[0]            = static_cast<std::uint8_t>(kScaleBits & 0xffU);
            block[1]            = static_cast<std::uint8_t>(kScaleBits >> 8);
            for (std::int32_t i = 0; i < kValues; ++i) {
                const std::size_t value = b * kValues + i;
                const std::uint64_t mixed =
                    quantized_weight::detail::mix64((std::uint64_t{seed} << 32) | value);
                const int code = static_cast<int>(mixed % 255U) - 127;
                block[2 + i]   = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
                logical[value] = code / 2048.0;
            }
        }
    }

    [[nodiscard]] Weight device_weight(const void* data) const {
        Weight w{};
        w.qtype         = QType::GGUF_Q8_0;
        w.layout        = QuantLayout::GgufBlocks;
        w.payload       = data;
        w.payload_bytes = payload.size() - kTail;
        w.qdata         = data;
        w.n = w.shape[0] = w.padded_shape[0] = n;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim                               = 2;
        w.group_size                         = kValues;
        w.group                              = kValues;
        return w;
    }
};

} // namespace ninfer::test::gguf_q8_0
