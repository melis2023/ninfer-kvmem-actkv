#include "serve/decision_budget.h"

#include <atomic>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

using ninfer::serve::DecisionBudget;
using Indices = std::vector<std::size_t>;

int main() {
    // At most one escalation in every four consecutive questions, even inside a long batch.
    DecisionBudget rolling(0.25, 4);
    Indices first{1};
    rolling.reserve(2, first);
    Indices burst(11);
    std::iota(burst.begin(), burst.end(), 0);
    rolling.reserve(burst.size(), burst);
    if (first != Indices{1} || burst != Indices{3, 7}) {
        std::cerr << "A batch crossed a rolling limit.\n";
        return 1;
    }
    Indices none;
    rolling.reserve(10, none);
    Indices short_burst{0, 1, 2, 3};
    rolling.reserve(4, short_burst);
    if (short_burst != Indices{0}) { return 1; }

    DecisionBudget lifetime(0.25, 0);
    lifetime.reserve(8, none);
    Indices uncertain{0, 1, 2, 3};
    lifetime.reserve(4, uncertain);
    if (uncertain != Indices{0, 1, 2}) { return 1; }
    DecisionBudget unlimited(std::nullopt, 1), disabled(0.0, 0);
    unlimited.reserve(4, uncertain);
    if (uncertain != Indices{0, 1, 2}) { return 1; }
    disabled.reserve(4, uncertain);
    if (!uncertain.empty()) { return 1; }

    // One window spans every caller. All slots are reserved before any result is reported.
    DecisionBudget shared(0.07, 100);
    std::atomic<std::size_t> admitted{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 10; ++i) {
        threads.emplace_back([&] {
            Indices group(10);
            std::iota(group.begin(), group.end(), 0);
            shared.reserve(10, group);
            admitted += group.size();
        });
    }
    for (auto& thread : threads) { thread.join(); }
    if (admitted != 7) { return 1; }
    std::cout << "Decision budget tests passed.\n";
    return 0;
}
