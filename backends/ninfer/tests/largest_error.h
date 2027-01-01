#pragma once

#include <cmath>
#include <concepts>
#include <limits>

namespace ninfer::test {

// Keeps the largest of the errors a test compares with its bound. std::max(largest, NaN) is
// `largest`, so a kernel that returned NaN would pass; here an error that is not a number counts as
// infinite, for checks written either way (largest <= bound, largest > bound). A check whose bound
// is itself measured, or that compares two such errors, also requires them to be finite.
template <std::floating_point Largest, typename... Errors>
void keep_largest(Largest& largest, Errors... errors) {
    const auto keep = [&](double error) {
        if (std::isnan(error) || std::isnan(largest)) {
            largest = std::numeric_limits<Largest>::infinity();
        } else if (error > static_cast<double>(largest)) {
            largest = static_cast<Largest>(error);
        }
    };
    (keep(static_cast<double>(errors)), ...);
}

} // namespace ninfer::test
