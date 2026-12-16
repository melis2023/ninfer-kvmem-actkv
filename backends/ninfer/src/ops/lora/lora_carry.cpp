// The carry of the next SoloSpec draft block: the verifier's top-k of the rows
// it predicted but did not commit, with their softmax weights.

#include "ninfer/ops/lora.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ninfer::ops {

CarryRows carry_rows(const float* verifier_logits, int width, int vocab, int count, int topk,
                     std::int32_t mask_id, std::int32_t pending_id) {
    if (verifier_logits == nullptr || width <= 0 || vocab <= 0 || topk <= 0) {
        throw std::invalid_argument("carry_rows: invalid geometry");
    }
    if (count < 1 || count > width) { throw std::invalid_argument("carry_rows: count out of range"); }
    if (mask_id < 0 || mask_id >= vocab) {
        throw std::invalid_argument("carry_rows: mask id outside the vocabulary");
    }
    const int carried = width - count - 1;
    CarryRows out;
    out.width = width;
    out.topk  = topk;
    out.ids.assign(static_cast<std::size_t>(width) * topk, -1);
    out.weights.assign(static_cast<std::size_t>(width) * topk, 0.0F);
    // Row 0 is the pending token, which the next draft reads as itself.
    out.ids[0]     = pending_id;
    out.weights[0] = 1.0F;
    if (carried <= 0) { return out; }

    std::vector<std::int32_t> order(static_cast<std::size_t>(vocab));
    std::vector<float> row(static_cast<std::size_t>(topk));
    for (int j = 0; j < carried; ++j) {
        const float* logits = verifier_logits + static_cast<std::size_t>(count + j) * vocab;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                          [logits, mask_id](int a, int b) {
                              if (a == mask_id) { return false; }
                              if (b == mask_id) { return true; }
                              if (logits[a] != logits[b]) { return logits[a] > logits[b]; }
                              return a < b;
                          });
        float largest = -INFINITY;
        for (int i = 0; i < topk; ++i) {
            row[i] = logits[order[i]];
            largest = std::max(largest, row[i]);
        }
        float total = 0.0F;
        for (int i = 0; i < topk; ++i) {
            row[i] = std::exp(row[i] - largest);
            total += row[i];
        }
        const std::size_t at = static_cast<std::size_t>(1 + j) * topk;
        for (int i = 0; i < topk; ++i) {
            out.ids[at + i]     = order[i];
            out.weights[at + i] = total > 0.0F ? row[i] / total : 0.0F;
        }
    }
    return out;
}

} // namespace ninfer::ops
