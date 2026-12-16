#pragma once

// The Engine of an action model (DexterPolicy): it reads a screen, a cursor's history and an
// instruction, and answers each observation with the next cursor rows instead of tokens.
//
// A session belongs to one task on one capture size. observe() and instruct() belong to the thread
// that receives observations; step() may run on another thread at the same time and reads the
// newest observation there is when it starts. Steps of several sessions run one after another.

#include "ninfer/engine_options.h"
#include "ninfer/observability/snapshot.h"
#include "ninfer/startup.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer {

// x and y as fractions of the capture, the left and right buttons (0 or 1), and the scroll.
using CursorRow = std::array<float, 5>;

struct ActionRect {
    int x = 0, y = 0, width = 0, height = 0;
    friend bool operator==(const ActionRect&, const ActionRect&) = default;
};

struct ActionEngineOptions {
    std::filesystem::path artifact_path;
    int device = 0;
    // EngineOptions::gpu_clock_floor_mhz: held while a session is open.
    std::uint32_t gpu_clock_floor_mhz = 0;
    StartupObserver startup_observer;
    DiagnosticObserver diagnostic_observer;
};

struct ActionModelInfo {
    std::string name;
    std::uint32_t control_hz = 0;
    std::uint32_t rows       = 0; // the cursor rows a step answers with
    std::uint32_t action_offset =
        0; // control steps from the observation a step reads to its first row
    double button_threshold = 0, cursor_deadzone = 0, scroll_threshold = 0, scroll_gain = 0;
};

struct ActionObservation {
    // A baseline JPEG of the capture's size. An observation without one has a cursor only: a step
    // that would read its image throws std::invalid_argument.
    std::span<const std::uint8_t> frame;
    CursorRow cursor{};
    std::int64_t frame_id = 0; // grows
    double time           = 0; // seconds; does not go backward
};

enum class ActionGesture : std::uint8_t {
    Up,
    Hold,
    Click,
    DoubleClick,
    RightClick,
    ScrollUp,
    ScrollDown
};
enum class ActionTaskStatus : std::uint8_t { InProgress, Complete, Impossible };

struct ActionStep {
    std::int64_t frame_id = 0; // the observation the step read
    std::vector<CursorRow> rows;
    std::array<float, 2> pointer{}; // the position read from the image tokens, as fractions
    bool pointer_from_fovea = false;
    ActionGesture gesture   = ActionGesture::Up;
    std::array<float, 3> status_probabilities{};            // in ActionTaskStatus order
    ActionTaskStatus status = ActionTaskStatus::InProgress; // past its threshold
    // What the step ran of its prefix; the rest came from the session's last step.
    std::uint32_t prefix_tokens = 0, computed_tokens = 0, computed_patches = 0;
    double seconds = 0;
};

class ActionSession {
public:
    ActionSession() noexcept;
    ~ActionSession();
    ActionSession(ActionSession&&) noexcept;
    ActionSession& operator=(ActionSession&&) noexcept;

    // The task from `frame_id` on; the first one holds from the session's start. Throws
    // std::invalid_argument for blank text.
    void instruct(std::string_view text, std::int64_t frame_id = 0);
    // Throws std::invalid_argument for an observation that is not valid; the session goes on.
    void observe(const ActionObservation& observation);
    // Answers the newest observation. `reuse` off computes the whole prefix again. Throws
    // std::logic_error without an instruction or an observation.
    [[nodiscard]] ActionStep step(bool reuse = true);

private:
    friend class ActionEngine;
    class Impl;
    explicit ActionSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

class ActionEngine {
public:
    // Loads the model and runs one step, so the kernels are on the device.
    explicit ActionEngine(ActionEngineOptions options);
    ~ActionEngine();
    ActionEngine(ActionEngine&&) noexcept;
    ActionEngine& operator=(ActionEngine&&) noexcept;

    // Whether the file is an artifact this Engine runs.
    [[nodiscard]] static bool accepts(const std::filesystem::path& artifact);

    [[nodiscard]] const ActionModelInfo& model() const;
    [[nodiscard]] const LoadSummary& load_summary() const;

    // The capture to use for the wanted area of a display, or why there is none.
    [[nodiscard]] std::variant<ActionRect, std::string> fit_view(const ActionRect& display,
                                                                 const ActionRect& wanted) const;
    // A session over captures of one size. It may outlive the Engine object.
    [[nodiscard]] ActionSession begin(int width, int height);
    // The size of a baseline JPEG, at (0, 0). Throws std::invalid_argument for anything else.
    [[nodiscard]] static ActionRect frame_area(std::span<const std::uint8_t> frame);

private:
    friend class ActionSession;
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer
