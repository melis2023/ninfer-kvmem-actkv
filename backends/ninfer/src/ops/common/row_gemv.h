#pragma once

#include "ops/common/device_multiprocessors.h"

#include <type_traits>

namespace ninfer::ops::detail {

// An FP32 product of N <= 8 tokens with a block of 256 threads per output row: a thread loads some
// float4 steps of the row and of every token before it multiplies them. Four steps hide the memory
// latency of a block that has a multiprocessor to itself. They take 160 registers at eight tokens,
// so one block fits a multiprocessor and the others wait. From six tokens up, two steps are faster
// with up to two blocks a multiprocessor and one step with more: 128 rows of 2,304 values over
// eight tokens took 5.7 us with four steps and 5.0 with two on an RTX 3090, 512 rows of 5,120
// values 50 and 19 with one. Up to five tokens two or more blocks fit with four steps. The order of
// the sums does not depend on the steps.
inline constexpr int kRowGemvSteps      = 4;
inline constexpr int kRowGemvQueuedFrom = 6; // tokens

// launch(std::integral_constant<int, steps>) for a product of `blocks` blocks on this device.
template <int N, class Launch>
void with_row_gemv_steps(int blocks, Launch&& launch) {
    if constexpr (N >= kRowGemvQueuedFrom) {
        const int multiprocessors = current_device_multiprocessors(80);
        if (blocks > 2 * multiprocessors) {
            launch(std::integral_constant<int, 1>{});
            return;
        }
        if (blocks > multiprocessors) {
            launch(std::integral_constant<int, 2>{});
            return;
        }
    }
    launch(std::integral_constant<int, kRowGemvSteps>{});
}

} // namespace ninfer::ops::detail
