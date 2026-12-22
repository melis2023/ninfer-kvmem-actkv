#include "models/dspine/proposal_tree.h"

#include <iostream>
#include <limits>
#include <random>
#include <vector>

using ninfer::models::dspine::ProposalTree;

namespace {

// Enumerate the complete binary distribution independently of the best-first search.
struct Prefix {
    double mass;
    std::vector<int> tokens;
};

void expand(std::vector<Prefix>& all, const float* edges, Prefix prefix, int rank, int remaining) {
    if (!remaining) { return; }
    const int depth = int(prefix.tokens.size());
    const float* row = edges + (depth * 16 + rank) * 16;
    for (int c = 0; c < 2; ++c) {
        Prefix next = prefix;
        next.mass *= 1 / (1 + std::exp(double(row[1 - c]) - row[c]));
        next.tokens.push_back(depth * 16 + c);
        all.push_back(next);
        expand(all, edges, next, c, remaining - 1);
    }
}

bool check(int k, int budget, std::mt19937& rng) {
    std::vector<float> edges(256 * k, -std::numeric_limits<float>::infinity());
    std::vector<std::int32_t> ids(16 * k);
    std::uniform_real_distribution<float> score(-3, 3);
    for (int i = 0; i < 16 * k; ++i) {
        ids[i] = i;
        edges[16 * i] = score(rng);
        edges[16 * i + 1] = score(rng);
    }
    ProposalTree tree;
    tree.budget = budget;
    tree.build(501, k, ids.data(), edges.data());
    std::vector<Prefix> all;
    expand(all, edges.data(), {1, {}}, 0, k);
    const int nodes = std::min<int>(budget, int(all.size()));
    if (tree.count != nodes) { return false; }
    std::partial_sort(all.begin(), all.begin() + nodes, all.end(),
                      [](const Prefix& a, const Prefix& b) { return a.mass > b.mass; });
    for (int i = 1; i <= nodes; ++i) {
        const auto& expected = all[i - 1].tokens;
        int n = i, bits = 1;
        std::array<std::int32_t, 32> target{}, output{}, path{};
        target.fill(777);
        for (auto it = expected.rbegin(); it != expected.rend(); ++it) {
            if (n <= 0 || tree.token[n] != *it) { return false; }
            bits |= std::int32_t(1U << n);
            n = tree.parent[n];
            target[n] = *it;
        }
        if (n != 0 || bits != tree.mask[i] || tree.depth[i] != int(expected.size())) { return false; }
        for (int width : {i, nodes + 1}) {
            const int count = tree.follow({target.data(), std::size_t(width)}, output.data(), path.data());
            if (count != int(expected.size()) + (width > i) ||
                !std::equal(expected.begin(), expected.end(), output.begin())) { return false; }
            if (width > i && (path[count - 1] != i || output[count - 1] != 777)) { return false; }
        }
    }
    return true;
}

} // namespace

int main() {
    std::mt19937 rng(1933);
    for (int k = 1; k <= 15; ++k) {
        if (!check(k, k, rng) || !check(k, 31, rng)) {
            std::cerr << "FAIL proposal tree width " << k << '\n';
            return 1;
        }
    }
    std::cout << "PASS exhaustive binary proposal trees and clipped paths\n";
    return 0;
}
