#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::dspine {

// Node zero is the target's anchor. Each of the next K nodes has a smaller parent index.
// The selector conditions each step on the previous candidate rank, not on all earlier ranks.
struct ProposalTree {
    static constexpr int limit = 31, ranks = 16;
    int budget = 0, count = 0;
    std::array<std::int32_t, limit + 1> token{}, parent{}, depth{}, mask{};

    void build(std::int32_t anchor, int k, const std::int32_t* ids, const float* edges) {
        count = 0;
        if (k < 1 || k > 15 || budget < 1 || budget > limit) {
            throw std::invalid_argument("invalid proposal tree width");
        }
        struct Choice {
            double probability;
            int parent, rank;
            bool operator<(const Choice& other) const {
                if (probability != other.probability) { return probability < other.probability; }
                if (parent != other.parent) { return parent > other.parent; }
                return rank > other.rank;
            }
        };
        std::array<Choice, ranks * limit> heap;
        int n = 0;
        token[0] = anchor;
        parent[0] = depth[0] = 0;
        mask[0] = 1;
        Choice previous{1.0, 0, 0};
        auto expand = [&](int node) {
            if (depth[node] >= k) { return; }
            const float* row = edges + (depth[node] * ranks + previous.rank) * ranks;
            const double peak = *std::max_element(row, row + ranks);
            double sum = 0;
            double weights[ranks];
            for (int c = 0; c < ranks; ++c) {
                weights[c] = std::exp(double(row[c]) - peak);
                sum += weights[c];
            }
            if (!std::isfinite(sum) || sum == 0) {
                throw std::runtime_error("invalid proposal tree scores");
            }
            for (int c = 0; c < ranks; ++c) {
                if (weights[c] == 0) { continue; }
                heap[n++] = {previous.probability * (weights[c] / sum), node, c};
                std::push_heap(heap.begin(), heap.begin() + n);
            }
        };
        for (int i = 1; i <= budget; ++i) {
            expand(i - 1);
            if (n == 0) { break; }
            count = i;
            std::pop_heap(heap.begin(), heap.begin() + n);
            previous  = heap[--n];
            parent[i] = previous.parent;
            depth[i]  = depth[parent[i]] + 1;
            mask[i]   = mask[parent[i]] | std::int32_t(1U << i);
            token[i]  = ids[(depth[i] - 1) * ranks + previous.rank];
        }
    }

    // Follow the target at each visited node. The last target token starts the next step.
    int follow(std::span<const std::int32_t> targets, std::int32_t* output,
               std::int32_t* path) const {
        int node = 0, count = 0;
        for (;;) {
            path[count] = node;
            output[count++] = targets[node];
            int i = node + 1;
            while (i < int(targets.size()) && (parent[i] != node || token[i] != targets[node])) {
                ++i;
            }
            if (i == int(targets.size())) { return count; }
            node = i;
        }
    }
};

} // namespace ninfer::models::dspine
