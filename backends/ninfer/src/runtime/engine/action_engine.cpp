#include "ninfer/action.h"

#include "artifact/reader.h"
#include "core/device_wait.h"
#include "core/gpu_clock_floor.h"
#include "core/startup.h"
#include "models/dexter/executor.h"
#include "models/dexter/jpeg.h"
#include "models/dexter/view.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer {
namespace {

namespace dexter = models::dexter;
using Clock      = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Frames a session keeps on the device: the history holds 16, a step two more, and one decodes.
constexpr std::size_t kSessionFrames = 20;

std::string trimmed(std::string_view text) {
    constexpr std::string_view kSpace = " \t\n\r\f\v";
    const auto first                  = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos) { return {}; }
    return std::string(text.substr(first, text.find_last_not_of(kSpace) - first + 1));
}

// A black screen: every block holds an equal DC term and nothing else, so each takes the two
// one-bit codes of the tables it carries.
std::vector<std::uint8_t> blank_jpeg(int width, int height) {
    const auto high               = [](int value) { return std::uint8_t(value >> 8); };
    const auto low                = [](int value) { return std::uint8_t(value & 0xFF); };
    std::vector<std::uint8_t> out = {0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00};
    out.insert(out.end(), 64, 1);
    out.insert(out.end(), {0xFF, 0xC0, 0x00, 0x0B, 0x08, high(height), low(height), high(width),
                           low(width), 0x01, 0x01, 0x11, 0x00});
    for (const std::uint8_t table : {0x00, 0x10}) {
        out.insert(out.end(), {0xFF, 0xC4, 0x00, 0x14, table, 0x01});
        out.insert(out.end(), 15 + 1, 0);
    }
    out.insert(out.end(), {0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00});
    const std::size_t bits = 2 * std::size_t((width + 7) / 8) * std::size_t((height + 7) / 8);
    out.insert(out.end(), bits / 8, 0);
    if (bits % 8 != 0) { out.push_back(std::uint8_t(0xFF >> (bits % 8))); }
    out.insert(out.end(), {0xFF, 0xD9});
    return out;
}

} // namespace

class ActionEngine::Impl {
public:
    explicit Impl(const ActionEngineOptions& options)
        : device_(open_device(options)),
          clock_floor_(device_.device_ids(), options.gpu_clock_floor_mhz) {
        for (const std::string& line : clock_floor_.report()) {
            runtime::publish_diagnostic(options.diagnostic_observer,
                                        clock_floor_.complete() ? DiagnosticLevel::Info
                                                                : DiagnosticLevel::Warning,
                                        "gpu clock floor: %s", line.c_str());
        }
        const auto start = Clock::now();
        StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
        const artifact::Reader reader(options.artifact_path);
        inspect.complete();
        EngineOptions profile;
        profile.artifact_path       = options.artifact_path;
        profile.device              = options.device;
        profile.diagnostic_observer = options.diagnostic_observer;
        runtime::install_device_route_profile_for(profile, device_);
        StartupPhaseScope plan(options.startup_observer, StartupPhase::TargetPlan);
        model_ = dexter::load_model(reader, device_, &options.startup_observer);
        device_.synchronize();
        plan.complete();
        StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
        executor_ = std::make_unique<dexter::Executor>(*model_, device_);

        const auto& policy      = model_->config().policy;
        info_                   = {.name             = policy.name,
                                   .control_hz       = policy.control_hz,
                                   .rows             = policy.chunk_size,
                                   .action_offset    = policy.action_offset,
                                   .button_threshold = policy.button_threshold,
                                   .cursor_deadzone  = policy.cursor_deadzone,
                                   .scroll_threshold = policy.scroll_threshold,
                                   .scroll_gain      = policy.scroll_gain};
        const auto& stats       = model_->storage_stats();
        load_.architecture      = "DexterPolicy";
        load_.model_name        = policy.name;
        load_.cuda_sync_mode    = device_.sync_mode();
        load_.driver_model      = driver_model_description();
        load_.prefill_signature = "dexter";
        load_.weight_formats    = {"BF16", "FP32"};
        if (model_->weights().int8) {
            load_.weight_formats.insert(load_.weight_formats.begin(), "INT8");
        }
        load_.upload_seconds       = stats.upload_seconds;
        load_.artifact_bytes_read  = stats.read_bytes;
        load_.host_to_device_bytes = stats.h2d_bytes;
        load_.peak_staging_bytes   = stats.peak_staging_bytes;
        load_.device_object_count  = stats.device_object_count;
        load_.host_object_count    = stats.host_object_count;
        warm_up();
        program.complete();
        load_.load_seconds = seconds_since(start);
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                    "%s: weights %.0f MiB, workspace %.0f MiB", info_.name.c_str(),
                                    double(stats.device_capacity_bytes) / 1048576.0,
                                    double(executor_->workspace_bytes()) / 1048576.0);
    }

    ~Impl() { device_.bind_to_current_thread_noexcept(); }

    DeviceContext device_;
    GpuClockFloor clock_floor_;
    std::unique_ptr<dexter::Model> model_;
    // Held by the thread that runs a step or sizes the workspace.
    std::mutex execution_;
    std::unique_ptr<dexter::Executor> executor_;
    ActionModelInfo info_;
    LoadSummary load_;

private:
    static DeviceContext open_device(const ActionEngineOptions& options) {
        StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
        runtime::run_beside_gpus(options.diagnostic_observer, {&options.device, 1});
        DeviceContext device(options.device);
        phase.complete();
        return device;
    }

    // One step of a blank screen loads every kernel a session's steps run, the second one those of
    // a step that resumes.
    void warm_up() {
        constexpr int kWidth = 1280, kHeight = 800;
        const auto& policy = model_->config().policy;
        dexter::FrameDecoder decoder(executor_->capture(kWidth, kHeight), device_, 1);
        dexter::SessionCache cache(executor_->capture(kWidth, kHeight));
        dexter::ObservationHistory history(policy);
        const auto prompt = executor_->encode_instruction("Click", kWidth, kHeight);
        const auto frame  = decoder.decode(blank_jpeg(kWidth, kHeight));
        for (int i = 0; i < 3; ++i) {
            history.append(frame, {0.5F, 0.5F, 0, 0, 0}, i, double(i) / policy.control_hz);
            (void)executor_->step(cache, history.window(), prompt);
        }
    }
};

class ActionSession::Impl {
public:
    Impl(std::shared_ptr<ActionEngine::Impl> engine, std::shared_ptr<const dexter::Capture> capture)
        : engine_(std::move(engine)), clock_(engine_->clock_floor_.hold()), cache_(capture),
          decoder_(std::move(capture), engine_->device_, kSessionFrames),
          history_(engine_->model_->config().policy) {}

    ~Impl() { engine_->device_.bind_to_current_thread_noexcept(); }

    void instruct(std::string_view text, std::int64_t frame_id) {
        std::string task = trimmed(text);
        if (task.empty()) { throw std::invalid_argument("the instruction is blank"); }
        const std::lock_guard lock(mutex_);
        history_.switch_task(std::move(task), frame_id);
    }

    void observe(const ActionObservation& seen) {
        if (!std::ranges::all_of(seen.cursor, [](float x) { return std::isfinite(x); }) ||
            !std::isfinite(seen.time)) {
            throw std::invalid_argument("observation " + std::to_string(seen.frame_id) +
                                        " has a value that is not finite");
        }
        engine_->device_.bind_to_current_thread();
        std::shared_ptr<const dexter::FrameImage> frame;
        try {
            if (!seen.frame.empty()) { frame = decoder_.decode(seen.frame); }
        } catch (const dexter::JpegError& error) {
            throw std::invalid_argument("observation " + std::to_string(seen.frame_id) + ": " +
                                        error.what());
        }
        const std::lock_guard lock(mutex_);
        history_.append(std::move(frame), seen.cursor, seen.frame_id, seen.time);
    }

    ActionStep step(bool reuse) {
        const auto start = Clock::now();
        dexter::HistoryWindow window;
        std::string task;
        {
            const std::lock_guard lock(mutex_);
            if (!history_.has_task()) { throw std::logic_error("the session has no instruction"); }
            window = history_.window();
            task   = history_.task_at(window.newest_frame_id);
        }
        const std::lock_guard execution(engine_->execution_);
        engine_->device_.bind_to_current_thread();
        note_device_use(engine_->device_.device);
        auto& executor = *engine_->executor_;
        if (task != task_) {
            prompt_ = executor.encode_instruction(task, cache_.capture().width(),
                                                  cache_.capture().height());
            task_   = std::move(task);
        }
        dexter::StepStats stats;
        const auto read = executor.step(cache_, window, prompt_, reuse, &stats);
        return {.frame_id             = window.newest_frame_id,
                .rows                 = read.rows,
                .pointer              = read.pointer,
                .pointer_from_fovea   = read.from_fovea,
                .gesture              = ActionGesture(int(read.gesture)),
                .status_probabilities = read.status,
                .status               = ActionTaskStatus(int(read.crossed)),
                .prefix_tokens        = std::uint32_t(stats.tokens),
                .computed_tokens      = std::uint32_t(stats.computed),
                .computed_patches     = std::uint32_t(stats.patches),
                .seconds              = seconds_since(start)};
    }

private:
    std::shared_ptr<ActionEngine::Impl> engine_;
    std::shared_ptr<void> clock_;
    dexter::SessionCache cache_;
    dexter::FrameDecoder decoder_;
    std::mutex mutex_; // guards the history
    dexter::ObservationHistory history_;
    std::string task_; // what prompt_ encodes
    std::vector<int> prompt_;
};

ActionSession::ActionSession() noexcept                           = default;
ActionSession::~ActionSession()                                   = default;
ActionSession::ActionSession(ActionSession&&) noexcept            = default;
ActionSession& ActionSession::operator=(ActionSession&&) noexcept = default;

ActionSession::ActionSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

void ActionSession::instruct(std::string_view text, std::int64_t frame_id) {
    if (!impl_) { throw std::logic_error("ActionSession is empty"); }
    impl_->instruct(text, frame_id);
}

void ActionSession::observe(const ActionObservation& observation) {
    if (!impl_) { throw std::logic_error("ActionSession is empty"); }
    impl_->observe(observation);
}

ActionStep ActionSession::step(bool reuse) {
    if (!impl_) { throw std::logic_error("ActionSession is empty"); }
    return impl_->step(reuse);
}

ActionEngine::ActionEngine(ActionEngineOptions options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(options);
    phase.complete();
}

ActionEngine::~ActionEngine()                                  = default;
ActionEngine::ActionEngine(ActionEngine&&) noexcept            = default;
ActionEngine& ActionEngine::operator=(ActionEngine&&) noexcept = default;

bool ActionEngine::accepts(const std::filesystem::path& path) {
    std::error_code error;
    if (path.extension() != ".ninfer" || !std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    try {
        return dexter::is_dexter(artifact::Reader(path));
    } catch (const std::exception&) { return false; }
}

const ActionModelInfo& ActionEngine::model() const { return impl_->info_; }

const LoadSummary& ActionEngine::load_summary() const { return impl_->load_; }

std::variant<ActionRect, std::string> ActionEngine::fit_view(const ActionRect& display,
                                                             const ActionRect& wanted) const {
    const auto& config = impl_->model_->config();
    const auto fitted  = dexter::fit_view({display.x, display.y, display.width, display.height},
                                          {wanted.x, wanted.y, wanted.width, wanted.height},
                                          config.vision.min_pixels, config.policy.max_image_pixels);
    if (const auto* reason = std::get_if<std::string>(&fitted)) { return *reason; }
    const auto& capture = std::get<dexter::ScreenRect>(fitted);
    return ActionRect{capture.x, capture.y, capture.width, capture.height};
}

ActionSession ActionEngine::begin(int width, int height) {
    impl_->device_.bind_to_current_thread();
    std::shared_ptr<const dexter::Capture> capture;
    {
        const std::lock_guard execution(impl_->execution_);
        capture = impl_->executor_->capture(width, height);
    }
    return ActionSession(std::make_unique<ActionSession::Impl>(impl_, std::move(capture)));
}

ActionRect ActionEngine::frame_area(std::span<const std::uint8_t> frame) {
    try {
        const auto header = dexter::read_jpeg_header(frame);
        return {0, 0, int(header.width), int(header.height)};
    } catch (const dexter::JpegError& error) { throw std::invalid_argument(error.what()); }
}

} // namespace ninfer
