#pragma once

// The observations of one session and the window a step reads from them: the newest rows of the
// cursor history with every click placed on the control grid, and the two frames the model sees.

#include "models/dexter/config.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::dexter {

using CursorState = std::array<float, geometry::kStateDim>; // x, y, left, right, scroll

class FrameImage;

struct HistoryWindow {
    std::shared_ptr<const FrameImage> earlier, newest;
    std::int64_t newest_frame_id = 0;
    std::vector<CursorState> states;
    std::vector<double> times;
};

class ObservationHistory {
public:
    explicit ObservationHistory(const PolicyConfig& policy);

    void clear();

    [[nodiscard]] bool empty() const noexcept { return states_.empty(); }

    [[nodiscard]] std::int64_t newest_frame_id() const { return frame_ids_.back(); }

    [[nodiscard]] double newest_time() const { return times_.back(); }

    // Appends an observation. Frame ids grow and times do not go backward. An observation that
    // repeats the newest one with a button held takes its place, so a held button does not push
    // the motion before it out of the window.
    void append(std::shared_ptr<const FrameImage> frame, const CursorState& state,
                std::int64_t frame_id, double time);

    // The instruction in force from `frame_id` on. The first one holds from the session's start.
    void switch_task(std::string instruction, std::int64_t frame_id);

    [[nodiscard]] bool has_task() const noexcept { return !tasks_.empty(); }

    [[nodiscard]] const std::string& task_at(std::int64_t frame_id) const;

    // What a step at the newest observation reads.
    [[nodiscard]] HistoryWindow window() const;

private:
    [[nodiscard]] std::size_t placement_start(std::size_t first_read) const;

    std::size_t rows_, frames_kept_;
    int control_hz_;
    double click_hold_s_, frame_stride_s_;
    std::vector<std::shared_ptr<const FrameImage>> frames_;
    std::vector<CursorState> states_;
    std::vector<std::int64_t> frame_ids_;
    std::vector<double> times_;
    std::vector<std::size_t> press_rows_; // rows where some button went down
    std::vector<std::pair<std::int64_t, std::string>> tasks_;
};

// `states` with each click moved to the control grid that starts at `origin`: a press shorter than
// `hold` seconds lasts `hold`, and two presses keep a released step between them.
[[nodiscard]] std::vector<CursorState> place_clicks(std::span<const CursorState> states,
                                                    std::span<const double> times, int control_hz,
                                                    double hold, double origin);

} // namespace ninfer::models::dexter
