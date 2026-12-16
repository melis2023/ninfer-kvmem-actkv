#include "models/dexter/readout.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::dexter {
namespace {

constexpr float kNeighbourhood = 1.5f; // patches around the best one that set the position
constexpr int kSecondPressRow  = 2;    // of a double click

bool near(const ImagePatch& patch, const ImagePatch& centre) {
    return std::abs(patch.x - centre.x) <= kNeighbourhood * centre.width &&
           std::abs(patch.y - centre.y) <= kNeighbourhood * centre.height;
}

bool while_held(Gesture gesture) { // gestures a held left button rules out
    return gesture != Gesture::RightClick && gesture != Gesture::ScrollUp &&
           gesture != Gesture::ScrollDown;
}

// The best screen token says where to look; the fovea's tokens around it, when the crop covers it,
// say where exactly. The position is the mean of the patches next to the best one, weighted by the
// softmax of their scores.
void point(const HeadOutputs& heads, std::span<const ImagePatch> patches, StepReadout& out) {
    constexpr float inf      = std::numeric_limits<float>::infinity();
    const ImagePatch* centre = nullptr;
    float best               = -inf;
    float low_x = inf, low_y = inf, high_x = -inf, high_y = -inf;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        if (patch.fovea) {
            low_x  = std::min(low_x, patch.x - patch.width / 2);
            low_y  = std::min(low_y, patch.y - patch.height / 2);
            high_x = std::max(high_x, patch.x + patch.width / 2);
            high_y = std::max(high_y, patch.y + patch.height / 2);
        } else if (!centre || heads.scores[i] > best) {
            centre = &patch;
            best   = heads.scores[i];
        }
    }
    if (!centre) { throw std::logic_error("a step needs screen tokens"); }
    const bool covered =
        centre->x >= low_x && centre->x < high_x && centre->y >= low_y && centre->y < high_y;
    const bool any_near =
        covered && std::any_of(patches.begin(), patches.end(), [&](const ImagePatch& patch) {
            return patch.fovea && near(patch, *centre);
        });
    out.from_fovea      = any_near;
    const auto selected = [&](const ImagePatch& patch) {
        return any_near ? patch.fovea && near(patch, *centre) : !patch.fovea;
    };
    const ImagePatch* peak = nullptr;
    best                   = -inf;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        if (selected(patches[i]) && (!peak || heads.scores[i] > best)) {
            peak = &patches[i];
            best = heads.scores[i];
        }
    }
    float total = 0, x = 0, y = 0;
    for (std::size_t i = 0; i < patches.size(); ++i) {
        const auto& patch = patches[i];
        if (!selected(patch) || patch.width != peak->width || patch.height != peak->height ||
            !near(patch, *peak)) {
            continue;
        }
        const float weight = std::exp(heads.scores[i] - best);
        total += weight;
        x += weight * patch.x;
        y += weight * patch.y;
    }
    out.pointer = {x / total, y / total};
}

} // namespace

StepReadout read_step(const HeadOutputs& heads, std::span<const ImagePatch> patches, bool left_held,
                      int width, int height, const PolicyConfig& policy) {
    if (heads.scores.size() != patches.size()) {
        throw std::invalid_argument("one score per patch");
    }
    StepReadout out;
    point(heads, patches, out);

    float best = -std::numeric_limits<float>::infinity();
    for (int g = 0; g < geometry::kGestures; ++g) {
        if (left_held && !while_held(Gesture(g))) { continue; }
        if (heads.gesture[g] > best) {
            best        = heads.gesture[g];
            out.gesture = Gesture(g);
        }
    }

    const float top = *std::max_element(heads.status.begin(), heads.status.end());
    float total     = 0;
    for (int s = 0; s < geometry::kStatuses; ++s) {
        total += out.status[s] = std::exp(heads.status[s] - top);
    }
    for (float& value : out.status) { value /= total; }
    const double complete = out.status[1], impossible = out.status[2];
    const bool is_complete   = complete >= policy.complete_threshold;
    const bool is_impossible = impossible >= policy.impossible_threshold;
    if (is_complete && (!is_impossible || complete >= impossible)) {
        out.crossed = TaskStatus::Complete;
    } else if (is_impossible) {
        out.crossed = TaskStatus::Impossible;
    }

    // Positions pass through the pixel units the actions were trained in and back.
    const std::array<float, 2> size = {float(width), float(height)};
    std::array<float, 2> at{};
    for (int axis = 0; axis < 2; ++axis) {
        const float unit  = std::clamp(out.pointer[axis], 0.0f, 1.0f);
        const float pixel = (unit * size[axis] - policy.pixel_mean[axis]) / policy.pixel_scale;
        at[axis] = std::clamp((pixel * policy.pixel_scale + policy.pixel_mean[axis]) / size[axis],
                              0.0f, 1.0f);
    }
    const Gesture g  = out.gesture;
    const float turn = g == Gesture::ScrollUp ? 1.0f : g == Gesture::ScrollDown ? -1.0f : 0.0f;
    for (int row = 0; row < int(policy.chunk_size); ++row) {
        const bool first = row == 0;
        const bool left =
            while_held(g) && (g == Gesture::Hold || (first && (g != Gesture::Up || left_held)) ||
                              (g == Gesture::DoubleClick && row == kSecondPressRow));
        out.rows.push_back({at[0], at[1], left ? 1.0f : 0.0f,
                            g == Gesture::RightClick && first ? 1.0f : 0.0f, first ? turn : 0.0f});
    }
    return out;
}

} // namespace ninfer::models::dexter
