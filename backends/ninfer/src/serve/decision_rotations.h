#pragma once

#include "serve/systemone.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::serve {

// Every active choice contributes one listing per step. Only branch records for that step
// need to be live. A stop check is local to the choice and happens on a wave boundary.
class ChoiceRotations {
public:
    ChoiceRotations(std::size_t count, const RotationOptions& options)
        : options_(options), scores_(count) {
        shifts_.reserve(count);
        if (!options.adaptive) {
            shifts_.resize(count);
            std::iota(shifts_.begin(), shifts_.end(), 0);
        } else {
            // Visit opposite positions before adjacent ones. Skip repeats for odd widths.
            std::vector<bool> seen(count);
            for (std::size_t d = 1; shifts_.size() < count; d *= 2) {
                for (std::size_t n = d == 1 ? 0 : 1; n < d; n += 2) {
                    const auto shift = n * count / d;
                    if (seen[shift]) { continue; }
                    seen[shift] = true;
                    shifts_.push_back(shift);
                }
            }
        }
        shifts_.resize(std::min(count, options.limit));
    }

    [[nodiscard]] std::size_t used() const { return used_; }
    [[nodiscard]] std::size_t next() const { return shifts_.at(used_); }

    // Undo the left rotation and average log probabilities. A log normalizer contributes
    // equally to every option, so a full cycle cancels additive position bias.
    bool record(const DecisionAnswer& read) {
        const auto n = scores_.size();
        if (read.probabilities.size() != n) { throw std::logic_error("wrong L0 label count"); }
        const auto shift = next();
        for (std::size_t i = 0; i < n; ++i) {
            const double p = read.probabilities[i];
            if (!(p >= 0 && p <= 1)) { throw std::runtime_error("invalid L0 probability"); }
            scores_[(i + shift) % n] += std::log(std::max(p, 1e-300));
        }
        mass_ += read.label_mass;
        exact_ = exact_ && read.exact;
        matched_ = matched_ && read.argmax_is_label;
        ++used_;
        if (used_ == shifts_.size()) { return true; }
        if (!options_.adaptive || used_ < options_.minimum || used_ % options_.wave) {
            return false;
        }
        const auto [first, second] = leaders();
        return first - second >= options_.margin * static_cast<double>(used_);
    }

    [[nodiscard]] DecisionAnswer answer() const {
        DecisionAnswer out;
        const auto [first, second] = leaders();
        const double count = static_cast<double>(used_);
        double total = 0;
        for (const double score : scores_) {
            const auto weight = std::exp((score - first) / count);
            out.probabilities.push_back(weight);
            total += weight;
        }
        for (double& p : out.probabilities) { p /= total; }
        out.margin = (1 - std::exp((second - first) / count)) / total;
        out.label_mass = mass_ / count;
        out.exact = exact_;
        out.argmax_is_label = matched_;
        out.shifts_used = used_;
        return out;
    }

private:
    std::pair<double, double> leaders() const {
        double first = -INFINITY, second = -INFINITY;
        for (const auto score : scores_) {
            if (score > first) {
                second = first;
                first = score;
            } else if (score > second) {
                second = score;
            }
        }
        return {first, second};
    }

    RotationOptions options_;
    std::vector<double> scores_;
    std::vector<std::size_t> shifts_;
    std::size_t used_ = 0;
    double mass_ = 0;
    bool exact_ = true, matched_ = true;
};

} // namespace ninfer::serve
