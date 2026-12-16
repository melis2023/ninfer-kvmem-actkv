#pragma once

// A call with stops against calls without: the states it publishes on the way, its last state and
// its output are theirs bit for bit. The calls without stops are qualified against the FP64
// recurrence by the tests that include this, each for one prefill route.

#include "core/device_buffer.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test {

class GdnStops {
public:
    GdnStops(int qk_heads, int value_heads, int tokens, bool normalize)
        : qk_(qk_heads), heads_(value_heads), tokens_(tokens), normalize_(normalize),
          label_("stops H=" + std::to_string(qk_heads) + "/" + std::to_string(value_heads) +
                 " T=" + std::to_string(tokens) + (normalize ? " normalized" : " raw")),
          // Keys longer than one make the raw recurrence grow without a bound.
          q_(random_bf16(qk_heads * kDim, normalize ? 1.0F : 0.1F)),
          k_(random_bf16(qk_heads * kDim, normalize ? 1.0F : 0.1F)),
          v_(random_bf16(value_heads * kDim, 0.5F)), g_(random(value_heads, -0.10F, -0.005F)),
          beta_(random(value_heads, 0.05F, 0.95F)),
          start_(to_device_f32(uniform(state_count(), -0.02F, 0.02F))),
          scratch_(std::max<std::size_t>(ops::gated_delta_net_workspace_capacity_bytes(
                                             qk_heads, value_heads, normalize, 1, tokens),
                                         256)),
          workspace_(DeviceSpan{scratch_.p, scratch_.bytes}) {}

    // Checks one call with `stops`; returns the failures.
    int check(const std::vector<int>& stops) {
        const bool through = ops::gated_delta_net_chunk(heads_, tokens_, tokens_) == 16;
        std::vector<std::vector<float>> states;
        std::vector<std::uint16_t> out;
        {
            std::vector<DeviceBuffer> held;
            std::vector<ops::GatedDeltaNetStop> at;
            for (const int stop : stops) {
                held.emplace_back(state_count() * sizeof(float));
                at.push_back({stop, state(held.back().p)});
            }
            DeviceBuffer last(state_count() * sizeof(float)), output(out_bytes());
            Tensor end = state(last.p), to = values(output.p, heads_, 0, tokens_);
            ops::gated_delta_net(values(q_.p, qk_, 0, tokens_), values(k_.p, qk_, 0, tokens_),
                                 values(v_.p, heads_, 0, tokens_), gates(g_.p, 0, tokens_),
                                 gates(beta_.p, 0, tokens_), kScale, normalize_, workspace_,
                                 state(start_.p), at, end, to, nullptr);
            cuda_synchronize();
            for (const auto& buffer : held) {
                states.push_back(from_device<float>(buffer, state_count()));
            }
            states.push_back(from_device<float>(last, state_count()));
            out = from_device<std::uint16_t>(output, out_bytes() / 2);
        }
        int failures = 0;
        if (through) { // one pass publishes them: each is the state of a call that ends there
            for (std::size_t i = 0; i <= stops.size(); ++i) {
                const auto want = split({i < stops.size() ? stops[i] : tokens_});
                failures += verify_exact((label_ + " state " + std::to_string(i)).c_str(),
                                         states[i], want.state);
                if (i == stops.size()) {
                    failures += verify_exact((label_ + " output").c_str(), out, want.out);
                }
            }
            return failures;
        }
        std::vector<int> ends = stops;
        ends.push_back(tokens_);
        for (std::size_t i = 0; i < ends.size(); ++i) {
            const auto want = split({ends.begin(), ends.begin() + std::ptrdiff_t(i) + 1});
            failures += verify_exact((label_ + " state " + std::to_string(i)).c_str(), states[i],
                                     want.state);
            if (i + 1 == ends.size()) {
                failures += verify_exact((label_ + " output").c_str(), out, want.out);
            }
        }
        return failures;
    }

    // A sequence split at a multiple of gated_delta_net_chunk gives the whole one's result.
    int check_chunk(int at) {
        const int chunk = ops::gated_delta_net_chunk(heads_, std::min(at, tokens_ - at), tokens_);
        if (at % chunk != 0) { throw std::logic_error("a split inside a chunk"); }
        const auto whole = split({tokens_}), parts = split({at, tokens_});
        const std::string label = label_ + " split at " + std::to_string(at);
        return verify_exact((label + " state").c_str(), parts.state, whole.state) +
               verify_exact((label + " output").c_str(), parts.out, whole.out);
    }

    // Stops out of order, off the chunks or past the end are refused.
    int check_refusals() {
        int failures = 0;
        DeviceBuffer held(state_count() * sizeof(float)), last(state_count() * sizeof(float)),
            output(out_bytes());
        for (const std::vector<int>& stops : {std::vector<int>{8},
                                              {0},
                                              {-16},
                                              {32, 16},
                                              {16, 16},
                                              {tokens_},
                                              {tokens_ / 16 * 16 + 16},
                                              {16, 32, 48, 64}}) {
            std::vector<ops::GatedDeltaNetStop> at;
            for (const int stop : stops) { at.push_back({stop, state(held.p)}); }
            Tensor end = state(last.p), to = values(output.p, heads_, 0, tokens_);
            try {
                ops::gated_delta_net(values(q_.p, qk_, 0, tokens_), values(k_.p, qk_, 0, tokens_),
                                     values(v_.p, heads_, 0, tokens_), gates(g_.p, 0, tokens_),
                                     gates(beta_.p, 0, tokens_), kScale, normalize_, workspace_,
                                     state(start_.p), at, end, to, nullptr);
            } catch (const std::invalid_argument&) { continue; }
            std::cerr << label_ << ": took a stop at " << stops.front() << " of " << stops.size()
                      << '\n';
            ++failures;
        }
        cuda_synchronize();
        return failures;
    }

private:
    static constexpr int kDim     = 128;
    static constexpr float kScale = 0.08838834764831845F; // 1 / sqrt(128)

    struct Result {
        std::vector<float> state;
        std::vector<std::uint16_t> out; // of the tokens up to the last end
    };

    std::size_t state_count() const { return std::size_t(kDim) * kDim * heads_; }

    std::size_t out_bytes() const { return std::size_t(kDim) * heads_ * tokens_ * 2; }

    std::vector<float> uniform(std::size_t count, float low, float high) {
        std::uniform_real_distribution<float> dist(low, high);
        std::vector<float> values(count);
        for (float& x : values) { x = dist(generator_); }
        return values;
    }

    DeviceBuffer random(int width, float low, float high) {
        return to_device_f32(uniform(std::size_t(width) * tokens_, low, high));
    }

    DeviceBuffer random_bf16(int width, float range) {
        return to_device_bf16(uniform(std::size_t(width) * tokens_, -range, range));
    }

    Tensor state(void* at) const { return {at, DType::FP32, {kDim, kDim, heads_}}; }

    Tensor values(void* at, int heads, int begin, int count) const {
        return Tensor(at, DType::BF16, {kDim, heads, tokens_}).slice(2, begin, count);
    }

    Tensor gates(void* at, int begin, int count) const {
        return Tensor(at, DType::FP32, {heads_, tokens_}).slice(1, begin, count);
    }

    // One call per stretch up to each of `ends`.
    Result split(const std::vector<int>& ends) {
        DeviceBuffer output(out_bytes());
        std::vector<DeviceBuffer> held;
        const void* from = start_.p;
        int begin        = 0;
        for (const int end : ends) {
            held.emplace_back(state_count() * sizeof(float));
            const int count = end - begin;
            Tensor next = state(held.back().p), to = values(output.p, heads_, begin, count);
            ops::gated_delta_net(values(q_.p, qk_, begin, count), values(k_.p, qk_, begin, count),
                                 values(v_.p, heads_, begin, count), gates(g_.p, begin, count),
                                 gates(beta_.p, begin, count), kScale, normalize_, workspace_,
                                 state(const_cast<void*>(from)), next, to, nullptr);
            from  = held.back().p;
            begin = end;
        }
        cuda_synchronize();
        return {from_device<float>(held.back(), state_count()),
                from_device<std::uint16_t>(output, std::size_t(kDim) * heads_ * begin)};
    }

    std::mt19937 generator_{161803U};
    int qk_, heads_, tokens_;
    bool normalize_;
    std::string label_;
    DeviceBuffer q_, k_, v_, g_, beta_, start_, scratch_;
    WorkspaceArena workspace_;
};

// Dexter-1's passes and a model with more value heads than Q/K ones.
inline int check_gdn_stops() {
    int failures = 0;
    for (const bool normalize : {false, true}) {
        GdnStops step(16, 16, 1114, normalize);
        failures += step.check({112, 496, 1040});
        failures += step.check({1104});
        failures += step.check_chunk(512);
        failures += step.check_refusals();
    }
    failures += GdnStops(16, 16, 170, true).check({16, 128});
    failures += GdnStops(16, 48, 1025, true).check({64, 512, 1024});
    failures += GdnStops(5, 15, 97, false).check({16, 32, 96});
    return failures;
}

} // namespace ninfer::test
