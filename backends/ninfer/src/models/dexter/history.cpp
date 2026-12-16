#include "models/dexter/history.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models::dexter {
namespace {

constexpr double kTimeEps             = 1e-3;
constexpr std::array<int, 2> kButtons = {2, 3}; // left, right

bool down(const CursorState& state, int button) { return state[button] != 0; }

bool any_down(const CursorState& state) {
    return std::any_of(kButtons.begin(), kButtons.end(),
                       [&](int button) { return down(state, button); });
}

// The last index whose time is at most `time`, plus one.
std::size_t upper(std::span<const double> times, double time) {
    return std::size_t(std::upper_bound(times.begin(), times.end(), time) - times.begin());
}

// The control steps a click covers on the grid `start + i * period`, i < count.
class ClickPlacer {
public:
    ClickPlacer(std::span<const double> times, double start, double period, long long count,
                double hold)
        : times_(times), start_(start), period_(period), count_(count), hold_(hold),
          hold_steps_(static_cast<long long>(std::floor((hold + kTimeEps) / period))) {
        if (hold_steps_ < 1) {
            throw std::invalid_argument("a click is shorter than a control step");
        }
    }

    struct Span {
        long long first, stop;
    };

    [[nodiscard]] std::vector<Span> place(std::span<const CursorState> states, int button) const {
        std::vector<std::size_t> presses;
        for (std::size_t row = 0; row < states.size(); ++row) {
            if (down(states[row], button) && (row == 0 || !down(states[row - 1], button))) {
                presses.push_back(row);
            }
        }
        std::vector<long long> firsts;
        for (const std::size_t row : presses) { firsts.push_back(nearest(row)); }
        for (std::size_t i = firsts.size(); i-- > 1;) {
            firsts[i - 1] = std::min(firsts[i - 1], firsts[i] - 2);
        }
        std::vector<Span> out;
        for (std::size_t i = 0; i < presses.size(); ++i) {
            std::optional<std::size_t> release;
            for (std::size_t row = presses[i]; row < states.size(); ++row) {
                if (!down(states[row], button)) {
                    release = row;
                    break;
                }
            }
            const double up = release ? times_[*release] : times_.back() + period_;
            long long stop  = up - times_[presses[i]] < hold_ - kTimeEps ? firsts[i] + hold_steps_
                              : release                                  ? nearest(*release)
                                                                         : count_;
            if (i + 1 < presses.size()) { stop = std::min(stop, firsts[i + 1] - 1); }
            out.push_back({firsts[i], std::max(stop, firsts[i] + 1)});
        }
        return out;
    }

private:
    [[nodiscard]] long long nearest(std::size_t row) const {
        auto step =
            static_cast<long long>(std::floor((times_[row] - start_ + kTimeEps) / period_ + 0.5));
        if (start_ + double(step) * period_ >= times_.back() + period_ - kTimeEps) { --step; }
        if (start_ + double(step) * period_ < times_.front() - kTimeEps) { ++step; }
        return std::max(step, 0LL);
    }

    std::span<const double> times_;
    double start_, period_;
    long long count_;
    double hold_;
    long long hold_steps_;
};

} // namespace

std::vector<CursorState> place_clicks(std::span<const CursorState> states,
                                      std::span<const double> times, int control_hz, double hold,
                                      double origin) {
    std::vector<CursorState> out(states.begin(), states.end());
    for (auto& state : out) {
        for (const int button : kButtons) { state[button] = 0; }
    }
    if (states.empty()) { return out; }
    std::vector<long long> steps;
    for (const double time : times) {
        // numpy.rint: half to even, the default rounding mode.
        steps.push_back(static_cast<long long>(std::nearbyint((time - origin) * control_hz)));
        if (steps.size() > 1 && steps.back() < steps[steps.size() - 2]) {
            throw std::invalid_argument("history times must not go backward");
        }
    }
    const ClickPlacer placer(times, origin, 1.0 / control_hz, steps.back() + 1, hold);
    for (const int button : kButtons) {
        for (const auto span : placer.place(states, button)) {
            const auto first = std::lower_bound(steps.begin(), steps.end(), span.first);
            const auto stop  = std::lower_bound(steps.begin(), steps.end(), span.stop);
            for (auto at = first; at < stop; ++at) {
                out[std::size_t(at - steps.begin())][button] = 1;
            }
        }
    }
    return out;
}

ObservationHistory::ObservationHistory(const PolicyConfig& policy)
    : rows_(policy.history),
      frames_kept_(
          2 * ((std::size_t(policy.input_frame_stride_ms) * policy.control_hz + 999) / 1000 + 2)),
      control_hz_(int(policy.control_hz)), click_hold_s_(policy.click_hold_ms / 1000.0),
      frame_stride_s_(policy.input_frame_stride_ms / 1000.0) {}

void ObservationHistory::clear() {
    frames_.clear();
    states_.clear();
    frame_ids_.clear();
    times_.clear();
    press_rows_.clear();
    tasks_.clear();
}

void ObservationHistory::append(std::shared_ptr<const FrameImage> frame, const CursorState& state,
                                std::int64_t frame_id, double time) {
    if (!states_.empty()) {
        if (frame_id <= frame_ids_.back()) {
            throw std::invalid_argument("observation " + std::to_string(frame_id) +
                                        " does not follow observation " +
                                        std::to_string(frame_ids_.back()));
        }
        if (time < times_.back()) {
            throw std::invalid_argument("observation " + std::to_string(frame_id) +
                                        " is older than the one before it");
        }
        const auto& newest = states_.back();
        const bool held    = std::any_of(kButtons.begin(), kButtons.end(), [&](int button) {
            return down(newest, button) && down(state, button);
        });
        if (held && newest[0] == state[0] && newest[1] == state[1]) {
            if (!frame) { frame = frames_.back(); }
            frames_.pop_back();
            states_.pop_back();
            frame_ids_.pop_back();
            times_.pop_back();
            if (!press_rows_.empty() && press_rows_.back() == states_.size()) {
                press_rows_.pop_back();
            }
        }
    }
    const bool pressed = std::any_of(kButtons.begin(), kButtons.end(), [&](int button) {
        return down(state, button) && (states_.empty() || !down(states_.back(), button));
    });
    if (pressed) { press_rows_.push_back(states_.size()); }
    frames_.push_back(std::move(frame));
    if (frames_.size() > frames_kept_) { frames_[frames_.size() - frames_kept_ - 1] = nullptr; }
    states_.push_back(state);
    frame_ids_.push_back(frame_id);
    times_.push_back(time);
}

void ObservationHistory::switch_task(std::string instruction, std::int64_t frame_id) {
    if (!tasks_.empty() && frame_id < tasks_.back().first) {
        throw std::invalid_argument("an instruction at frame " + std::to_string(frame_id) +
                                    " precedes the one at frame " +
                                    std::to_string(tasks_.back().first));
    }
    if (tasks_.empty()) { frame_id = std::numeric_limits<std::int64_t>::min(); }
    tasks_.emplace_back(frame_id, std::move(instruction));
}

const std::string& ObservationHistory::task_at(std::int64_t frame_id) const {
    if (tasks_.empty()) { throw std::logic_error("the session has no instruction"); }
    const std::string* task = &tasks_.front().second;
    for (const auto& [from, text] : tasks_) {
        if (frame_id >= from) { task = &text; }
    }
    return *task;
}

// The first row the click placement must see so that every row from `first_read` on gets what the
// whole history would give it: far enough back for a click to reach in, and outside any press.
std::size_t ObservationHistory::placement_start(std::size_t first_read) const {
    const double period     = 1.0 / control_hz_;
    double reach            = times_[first_read] - (click_hold_s_ + 3.0 / control_hz_);
    const auto press_before = [&](std::size_t row) {
        return std::size_t(std::upper_bound(press_rows_.begin(), press_rows_.end(), row) -
                           press_rows_.begin());
    };
    if (const std::size_t count = press_before(first_read)) {
        reach = std::min(reach, times_[press_rows_[count - 1]] - period);
    }
    auto start = std::ptrdiff_t(upper(times_, reach)) - 1;
    while (start > 0 && any_down(states_[std::size_t(start)])) {
        const std::size_t count = press_before(std::size_t(start));
        if (count == 0) { break; }
        start = std::ptrdiff_t(press_rows_[count - 1]) - 1;
    }
    return std::size_t(std::max<std::ptrdiff_t>(start, 0));
}

HistoryWindow ObservationHistory::window() const {
    if (states_.empty()) { throw std::logic_error("a step needs an observation"); }
    const std::size_t end   = states_.size() - 1;
    const std::size_t first = end + 1 >= rows_ ? end + 1 - rows_ : 0;
    const std::size_t start = placement_start(first);
    const auto placed =
        place_clicks(std::span(states_).subspan(start), std::span(times_).subspan(start),
                     control_hz_, click_hold_s_, times_.front());
    HistoryWindow out;
    out.newest_frame_id = frame_ids_.back();
    // A session shorter than the window repeats its first row.
    for (std::size_t i = 0; i < rows_; ++i) {
        const std::size_t from_end = rows_ - 1 - i;
        const std::size_t row      = end >= from_end ? end - from_end : 0;
        out.states.push_back(placed[row - start]);
        out.times.push_back(times_[row]);
    }
    const std::size_t found    = upper(out.times, times_.back() - frame_stride_s_ + kTimeEps);
    const std::size_t slot     = found ? found - 1 : rows_ - 1;
    const std::size_t from_end = rows_ - 1 - slot;
    out.earlier                = frames_[end >= from_end ? end - from_end : 0];
    out.newest                 = frames_[end];
    if (!out.earlier || !out.newest) {
        throw std::invalid_argument("a step reads an observation that has no frame");
    }
    return out;
}

} // namespace ninfer::models::dexter
