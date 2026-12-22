#pragma once

#include "ops/linear/gguf/ggml_bridge.h"

#include <algorithm>
#include <cstddef>

namespace ninfer::models {

// The two projections run on one stream. Once gate/up has read the input activation,
// the middle operation can replace it with the down activation. Once that operation
// has read gate/up, down can replace the FP32 products with its own rows.
struct ExpertMatrixScratch {
    static std::size_t activation_bytes(int hidden, int width, int pairs) {
        return std::max(ops::gguf::moe_matrix_activation_bytes(hidden, pairs),
                        ops::gguf::moe_matrix_activation_bytes(width, pairs));
    }

    static std::size_t product_bytes(std::size_t hidden, std::size_t width, std::size_t pairs) {
        return pairs * std::max(hidden, 2 * width) * sizeof(float);
    }
};

} // namespace ninfer::models
