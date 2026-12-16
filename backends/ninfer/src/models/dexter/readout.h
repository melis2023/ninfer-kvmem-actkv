#pragma once

// From the heads' numbers to one step's answer, on the host: the pointer's position from the
// scores of the image tokens, the gesture, and the rows of actions they mean.

#include "models/dexter/config.h"
#include "models/dexter/layout.h"

#include <array>
#include <span>
#include <vector>

namespace ninfer::models::dexter {

enum class Gesture { Up, Hold, Click, DoubleClick, RightClick, ScrollUp, ScrollDown };
enum class TaskStatus { InProgress, Complete, Impossible };

struct HeadOutputs {
    std::span<const float> scores; // one per image token, in Layout::patches order
    std::array<float, geometry::kGestures> gesture{};
    std::array<float, geometry::kStatuses> status{};
};

struct StepReadout {
    std::array<float, 2> pointer{}; // unit coordinates
    bool from_fovea = false;
    Gesture gesture = Gesture::Up;
    std::array<float, geometry::kStatuses> status{}; // probabilities
    TaskStatus crossed = TaskStatus::InProgress;     // the status that passed its threshold
    std::vector<std::array<float, geometry::kStateDim>> rows; // x, y, left, right, scroll
};

[[nodiscard]] StepReadout read_step(const HeadOutputs& heads, std::span<const ImagePatch> patches,
                                    bool left_held, int width, int height,
                                    const PolicyConfig& policy);

} // namespace ninfer::models::dexter
