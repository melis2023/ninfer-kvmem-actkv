// PromptScores (ExecutionOptions::prompt_logprobs) against an FP64 log-softmax: calls narrower than
// the step, tokens outside the domain, a target the model cannot reach, and logits rows past the
// domain that must not count.
#include "core/device_buffer.h"
#include "core/tensor.h"
#include "runtime/engine/prompt_scores.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

constexpr std::int32_t kPhysical = 1056;
constexpr std::int32_t kDomain   = 1000;
constexpr std::int32_t kColumns  = 7;
constexpr double kTolerance      = 1.0e-4;

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    // Distinct logits a column (a shuffled ladder of 1/64 steps), so the top set has no ties; the
    // rows past the domain hold larger ones than any token's.
    std::mt19937 random(1047);
    std::vector<float> logits(std::size_t(kPhysical) * kColumns, 64.0F);
    std::vector<std::int32_t> ladder(kDomain);
    for (std::int32_t c = 0; c < kColumns; ++c) {
        std::iota(ladder.begin(), ladder.end(), 0);
        std::shuffle(ladder.begin(), ladder.end(), random);
        for (std::int32_t r = 0; r < kDomain; ++r) {
            logits[std::size_t(c) * kPhysical + std::size_t(r)] =
                -12.0F + static_cast<float>(ladder[std::size_t(r)]) / 64.0F;
        }
    }
    // Column 0 predicts its own best token, 1 and 3 ordinary ones, 2 one past the domain, 4 one the
    // model cannot reach (-inf), 5 a negative id, 6 the domain's last token.
    std::vector<TokenId> predicted{0, 17, kDomain + 3, 404, 250, -1, kDomain - 1};
    predicted[0] = static_cast<TokenId>(
        std::max_element(logits.begin(), logits.begin() + kDomain) - logits.begin());
    logits[std::size_t(4) * kPhysical + 250] = -std::numeric_limits<float>::infinity();

    DeviceBuffer device(logits.size() * sizeof(float));
    device.copy_from_host(logits.data(), logits.size() * sizeof(float));
    const Tensor table(device.p, DType::FP32, {kPhysical, kColumns});
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "FAIL: no stream\n";
        return 1;
    }

    // Three columns a call: the seven columns take calls of 3, 3 and 1.
    runtime::PromptScores scores(3, kDomain);
    std::vector<runtime::RawTokenLogprob> records{runtime::PromptScores::first(5)};
    scores.read(table, predicted, stream, records);
    check(records.size() == predicted.size() + 1, "a record per predicted token after the first");

    const runtime::RawTokenLogprob& first = records.front();
    check(first.id == 5 && std::isnan(first.logprob) && first.top_ids[0] == -1 &&
              std::isinf(first.top_values[0]) && first.top_values[0] < 0,
          "the first token has no log probability and no alternatives");

    for (std::int32_t c = 0; c < kColumns && std::size_t(c) + 1 < records.size(); ++c) {
        const runtime::RawTokenLogprob& record = records[std::size_t(c) + 1];
        const float* column                    = logits.data() + std::size_t(c) * kPhysical;
        double sum                             = 0.0;
        for (std::int32_t r = 0; r < kDomain; ++r) {
            if (std::isfinite(column[r])) { sum += std::exp(double(column[r])); }
        }
        const double lse = std::log(sum);
        std::vector<std::int32_t> order(kDomain);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + std::ptrdiff_t(kMaximumTokenLogprobs),
                          order.end(), [&](std::int32_t a, std::int32_t b) {
                              return column[a] > column[b];
                          });
        const std::string at = "column " + std::to_string(c);
        bool ids = true, values = true;
        for (std::size_t j = 0; j < kMaximumTokenLogprobs; ++j) {
            ids = ids && record.top_ids[j] == order[j];
            values = values &&
                     std::abs(double(record.top_values[j]) - (double(column[order[j]]) - lse)) <=
                         kTolerance;
        }
        check(record.id == predicted[std::size_t(c)], at + ": the record names its token");
        check(ids, at + ": the top set is the column's most likely tokens, best first");
        check(values, at + ": the top set's log probabilities match FP64");
        const TokenId token = predicted[std::size_t(c)];
        const bool reachable =
            token >= 0 && token < kDomain && std::isfinite(column[std::size_t(token)]);
        if (reachable) {
            const double expected = double(column[std::size_t(token)]) - lse;
            check(std::abs(double(record.logprob) - expected) <= kTolerance,
                  at + ": the token's log probability matches FP64 (" +
                      std::to_string(record.logprob) + " against " + std::to_string(expected) +
                      ")");
        } else {
            check(record.logprob == kLogprobSentinel,
                  at + ": a token outside the domain or at -inf has the sentinel");
        }
    }

    (void)cudaStreamDestroy(stream);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "prompt scores: " << kColumns << " columns in calls of 3 match FP64\n";
    return 0;
}
