#include "models/qwen4_exp/expert_budget.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

int main() {
    const auto check = [](bool ok, const char* message) {
        if (!ok) { throw std::runtime_error(message); }
    };
    constexpr std::uint64_t mib = 1ULL << 20;
    const ExpertMemoryRoom initial{6280 * mib, {}};
    const ExpertMemoryRoom warm{4780 * mib, LocalVideoMemory{7600 * mib, 11200 * mib}};
    for (const auto cap : {5200, 5800, 16384}) {
        ExpertBudget budget{cap * mib};
        // Initial headroom and the staging buffers prevent an exact early fit.
        check(budget.growth(initial, (1536 + 128) * mib) == 4616 * mib, "startup reserve");
        budget.fixed = 2308 * mib;
        check(budget.reserve_loan(512 * mib) == 512 * mib, "reuse workspace before mapping");
        const auto mapped = budget.growth(warm, 384 * mib);
        check(mapped == std::min(cap - 2820, 3216) * mib, "post-capture limit and OS room");
        check(budget.fixed + mapped <= budget.limit, "loans count towards the cap");
        const auto kept  = mapped - 512 * mib;
        const auto extra = budget.growth(initial, 384 * mib, kept);
        check(budget.fixed + kept + extra <= budget.limit, "regrowth after a reset");
        if (cap == 5200) { check(extra == 512 * mib, "restore only what the context took"); }
    }
    const ExpertBudget automatic{std::numeric_limits<std::uint64_t>::max()};
    check(automatic.growth(initial, 384 * mib) == 5896 * mib, "no OS sample");
    check(automatic.growth({300 * mib, warm.local}, 384 * mib) == 0, "CUDA tighter");
    const ExpertMemoryRoom over{4096 * mib, LocalVideoMemory{11300 * mib, 11200 * mib}};
    check(automatic.growth(over, 384 * mib) == 0 && over.deficit(384 * mib) == 484 * mib,
          "return both the overage and the margin");
    check(ExpertBudget{0}.remaining() == 0 && ExpertBudget{1, 1}.remaining(2) == 0,
          "a full cache cannot wrap around");
    std::cout << "PASS expert cache budget\n";
    return 0;
}
