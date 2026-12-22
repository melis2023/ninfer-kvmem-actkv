#include "ninfer_build_id.h"
#include "product/module_identity.h"
#include "product/hub/hub.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/logging.h"
#include "product/logging/startup_log.h"
#include "serve/dexter_server.h"
#include "serve/model_catalog.h"
#include "serve/model_registry.h"
#include "serve/operational_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"
#include "serve/stop_control.h"

#include <spdlog/logger.h>

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <typeinfo>
#include <utility>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <pthread.h>
#endif

namespace {

using ninfer::serve::StopControl;
using ninfer::serve::StopEvent;

// Routes console and signal events to the StopControl and withdraws an unconfirmed Ctrl+C once
// its window passes. Events arrive on a thread of their own (the Windows console-control thread or
// the POSIX signal thread), never inside a signal handler, so handling may lock and log.
class StopEvents {
public:
    explicit StopEvents(StopControl& control) : control_(control) {
        timer_ = std::thread([this] { run_timer(); });
        std::lock_guard lock(target_mutex());
        target() = this;
    }

    ~StopEvents() {
        {
            std::lock_guard lock(target_mutex());
            target() = nullptr;
        }
        {
            std::lock_guard lock(mutex_);
            done_ = true;
        }
        wake_.notify_all();
        timer_.join();
        control_.finish();
    }

    StopEvents(const StopEvents&)            = delete;
    StopEvents& operator=(const StopEvents&) = delete;

    // Returns false when nothing handles `event`: the caller then applies its default action.
    static bool dispatch(StopEvent event) {
        std::lock_guard lock(target_mutex());
        StopEvents* const events = target();
        if (events == nullptr) { return false; }
        const bool handled = events->control_.handle(event, StopControl::Clock::now());
        {
            std::lock_guard timer_lock(events->mutex_);
            events->changed_ = true;
        }
        events->wake_.notify_all();
        return handled;
    }

private:
    // Never destroyed: an event may still arrive while the process exits.
    static std::mutex& target_mutex() {
        static auto* const mutex = new std::mutex();
        return *mutex;
    }

    static StopEvents*& target() {
        static StopEvents* events = nullptr;
        return events;
    }

    void run_timer() {
        std::unique_lock lock(mutex_);
        while (!done_) {
            changed_ = false;
            lock.unlock();
            const std::optional<StopControl::Clock::time_point> deadline =
                control_.expire(StopControl::Clock::now());
            lock.lock();
            const auto woken = [this] { return done_ || changed_; };
            if (deadline) {
                // expire() withdraws only after the deadline, so wake just past it.
                wake_.wait_until(lock, *deadline + std::chrono::milliseconds(1), woken);
            } else {
                wake_.wait(lock, woken);
            }
        }
    }

    StopControl& control_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool done_    = false;
    bool changed_ = false;
    std::thread timer_;
};

class ServingScope {
public:
    template <class Server>
    ServingScope(StopControl& control, Server& server) : control_(control) {
        control_.serve([&server] { server.stop(); });
    }
    ~ServingScope() { control_.end_serving(); }
    ServingScope(const ServingScope&)            = delete;
    ServingScope& operator=(const ServingScope&) = delete;

private:
    StopControl& control_;
};

// An exception that escapes a request boundary ends the process through std::terminate, and the
// default handler's message is the only record of which exception it was. Under a container this
// process is pid 1: the kernel discards the SIGABRT that abort() raises against itself, glibc falls
// through to its abort instruction, and all the kernel reports is a protection fault inside libc.
[[noreturn]] void log_terminate() {
    std::string detail = "terminate called with no active exception";
    if (std::current_exception() != nullptr) {
        try {
            std::rethrow_exception(std::current_exception());
        } catch (const std::exception& error) {
            detail = std::string("terminate called after throwing ") + typeid(error).name() + ": " +
                     error.what();
        } catch (...) { detail = "terminate called after throwing a non-std exception"; }
    }
    std::fprintf(stderr, "ninfer-serve: %s\n", detail.c_str());
    std::fflush(stderr);
    std::abort();
}

#ifdef _WIN32
// A Ctrl+C with console text selected copies it and never reaches the process. Ctrl+Break is also
// the one graceful stop a parent process can request (GenerateConsoleCtrlEvent), since Windows
// cannot deliver SIGTERM. Closing the console window terminates the process as soon as this
// handler returns, so the close blocks here while the stop runs; Windows ends the process anyway
// about 5 seconds after the close, and an unfinished prefix-cache save leaves the previous file in
// place.
BOOL WINAPI handle_console_event(DWORD event) {
    switch (event) {
    case CTRL_C_EVENT:
        return StopEvents::dispatch(StopEvent::Interrupt) ? TRUE : FALSE;
    case CTRL_BREAK_EVENT:
        return StopEvents::dispatch(StopEvent::Terminate) ? TRUE : FALSE;
    case CTRL_CLOSE_EVENT:
        if (!StopEvents::dispatch(StopEvent::Terminate)) { return FALSE; }
        Sleep(INFINITE);
        return TRUE;
    default:
        return FALSE;
    }
}

void install_stop_handlers() { SetConsoleCtrlHandler(handle_console_event, TRUE); }
#else
// SIGINT and SIGTERM are blocked before any other thread starts, so every thread inherits the
// mask and only this thread receives them, outside signal-handler context.
void install_stop_handlers() {
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);
    std::thread([signals] {
        for (;;) {
            int signal = 0;
            if (sigwait(&signals, &signal) != 0) { continue; }
            const StopEvent event =
                signal == SIGINT ? StopEvent::Interrupt : StopEvent::Terminate;
            if (StopEvents::dispatch(event)) { continue; }
            // Nothing is served yet or any more: the default action ends the process.
            std::signal(signal, SIG_DFL);
            sigset_t only;
            sigemptyset(&only);
            sigaddset(&only, signal);
            pthread_sigmask(SIG_UNBLOCK, &only, nullptr);
            std::raise(signal);
        }
    }).detach();
}
#endif

// The runtime owns inference code. The portable launcher contains no kernels.
std::string binary_identity() {
    return ninfer::product::module_identity(reinterpret_cast<const void*>(&binary_identity),
                                            NINFER_BUILD_ID);
}

// An action model (DexterPolicy) answers observations, not prompts: it has an Engine and a server
// of its own.
int serve_actions(const ninfer::serve::ServeOptions& options,
                  const std::shared_ptr<spdlog::logger>& logger,
                  ninfer::product::StartupLogRenderer& startup_log,
                  const ninfer::serve::OperationalLog& operational_log, StopControl& stop_control) {
    bool serving = false;
    try {
        ninfer::serve::require_action_options(options);
        ninfer::serve::DexterServer server(options, logger);
        if (!server.bind()) {
            operational_log.bind_failure(options.host, options.port);
            return 1;
        }
        logger->info("build {} ({})", options.build_version, options.build_toolchain);
        std::optional<ninfer::ActionEngine> engine;
        try {
            engine.emplace(ninfer::ActionEngineOptions{
                .artifact_path       = options.artifact_path,
                .device              = options.device,
                .gpu_clock_floor_mhz = options.gpu_clock_floor_mhz,
                .startup_observer    = startup_log.observer(),
                .diagnostic_observer = ninfer::product::engine_diagnostic_observer(logger)});
        } catch (const std::exception& exception) {
            startup_log.report_error(exception.what(), "--max-concurrency");
            return 1;
        }
        startup_log.engine_ready(engine->load_summary());
        const std::string model_id =
            ninfer::serve::resolve_public_model_id(options, engine->load_summary().model_name);
        const ServingScope serving_scope(stop_control, server);
        serving = true;
        operational_log.server_ready(options.host, options.port, model_id,
                                     !options.api_key.empty());
        logger->info("Dexter clients connect to ws://{}:{}/ws",
                     options.host == "0.0.0.0" ? "127.0.0.1" : options.host, options.port);
        if (!server.listen(*engine, model_id)) {
            operational_log.listen_failure(options.host, options.port);
            return 1;
        }
        operational_log.server_stopped();
        return 0;
    } catch (const std::exception& exception) {
        operational_log.server_failure(serving, exception.what());
        return 1;
    }
}

} // namespace

int main(int argc, char** argv) {
    std::set_terminate(log_terminate);
    ninfer::serve::ServeOptions options;
    try {
        options = ninfer::serve::parse_serve_options(argc, argv);
    } catch (const std::invalid_argument& exception) {
        std::cerr << "ninfer-serve: " << exception.what() << '\n';
        std::cerr << ninfer::serve::serve_usage_text(argv[0]);
        return 1;
    } catch (const std::exception& exception) {
        std::cerr << "ninfer-serve: " << exception.what() << '\n';
        return 1;
    }
    if (options.help_requested) {
        std::cout << ninfer::serve::serve_usage_text(argv[0]);
        return 0;
    }
    options.build_version   = std::string(NINFER_VERSION) + "+" + NINFER_BUILD_ID;
    options.build_toolchain = NINFER_TOOLCHAIN;
    if (options.version_requested) {
        std::cout << "ninfer-serve " << options.build_version << " (" << options.build_toolchain
                  << ")\n";
        return 0;
    }
    // --log-colours on colours the statistics tokens as well as the levels; off keeps the log plain.
    ninfer::serve::set_operational_log_colours(options.log_colours.value_or(false));
    if (!options.context_cache.hybrid.persistent_file.empty()) {
        options.context_cache.hybrid.persistent_identity = binary_identity();
    }
    install_stop_handlers();

    ninfer::product::LoggingOptions logging_options;
    logging_options.logger_name  = "ninfer-serve";
    logging_options.level        = options.log_level;
    logging_options.presentation = ninfer::product::LogPresentation::Service;
    if (options.log_colours) {
        logging_options.color = *options.log_colours ? ninfer::product::LogColorMode::Always
                                                     : ninfer::product::LogColorMode::Never;
    }
    ninfer::product::LoggingRuntime logging(logging_options);
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    ninfer::product::StartupLogRenderer startup_log(logging);
    ninfer::serve::OperationalLog operational_log(logger);
    if (!options.router()) {
        // OWNER/REPO[:FILE] names an artifact on the Hugging Face Hub, fetched into its cache.
        try {
            options.artifact_path = ninfer::product::hub::resolve_artifact(
                options.artifact_path, [&](const std::string& line) { logger->info("{}", line); });
            if (!options.loop_depth.adapter.empty()) {
                options.loop_depth.adapter = ninfer::product::hub::resolve_artifact(
                    options.loop_depth.adapter.string(),
                    [&](const std::string& line) { logger->info("{}", line); });
            }
        } catch (const std::exception& exception) {
            logger->error("{}", exception.what());
            return 1;
        }
    }
    // Stop prompts use the transient bottom line beneath the statistics panel; output without one
    // (redirected, or not a terminal) logs them instead.
    const std::shared_ptr<ninfer::product::TerminalProgress> console_line =
        logging.terminal_progress();
    // Shares its state with the Engine's copy of the options, and outlives the Engine.
    const ninfer::PrefixCacheSaveControl save_control =
        options.context_cache.hybrid.persistent_save;
    StopControl stop_control(
        !options.context_cache.hybrid.persistent_file.empty(),
        {.show =
             [&](const ninfer::serve::StopConsoleLine& line) {
                 if (console_line->enabled()) {
                     if (line.text.empty()) {
                         console_line->clear();
                     } else {
                         console_line->update(line.text);
                     }
                 } else if (line.prompt) {
                     operational_log.write({.severity = ninfer::serve::OperationalSeverity::Warning,
                                            .message  = line.text});
                 }
             },
         .record = [&](const ninfer::serve::OperationalRecord& record) {
             operational_log.write(record);
         },
         // The writer checks between slabs of a few MiB, so it lets go within milliseconds unless
         // the disk stalls.
         .abandon_save = [save_control] { return save_control.abandon(std::chrono::seconds(2)); },
         .exit_now =
             [&] {
                 logging.flush();
                 std::_Exit(130);
             }});
    const StopEvents stop_events(stop_control);
    if (!options.router() && ninfer::ActionEngine::accepts(options.artifact_path)) {
        return serve_actions(options, logger, startup_log, operational_log, stop_control);
    }
    if (options.memory_plan) {
        logger->info("build {} ({})", options.build_version, options.build_toolchain);
        try {
            const auto started = std::chrono::steady_clock::now();
            const ninfer::serve::GenerationService service(
                options, startup_log.observer(),
                ninfer::product::engine_diagnostic_observer(logger), {});
            operational_log.memory_plan(
                service,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
            return 0;
        } catch (const std::exception& exception) {
            startup_log.report_error(exception.what(), "--max-concurrency or --max-context");
            return 1;
        }
    }
    bool serving = false;

    try {
        ninfer::serve::HttpServer server(options, logger, logging.terminal_panel());
        // POST /shutdown (opt-in via --admin-token) takes the exact Ctrl+Break path: the
        // Terminate dispatch is non-blocking, so the HTTP 202 is acknowledged first and the stop
        // (listener close, requests cancelled, prefix-cache save, exit) outlives the response.
        server.on_shutdown([] { (void)StopEvents::dispatch(StopEvent::Terminate); });
        if (!server.bind()) {
            operational_log.bind_failure(options.host, options.port);
            return 1;
        }

        // Answer 503 from here on rather than leaving the accepted connection silent. The socket
        // has been listenable since bind() either way; the difference is whether a caller arriving
        // during the ten seconds of weight loading gets a documented "still loading" or a hang.
        server.start_serving_during_startup();
        logger->info("build {} ({})", options.build_version, options.build_toolchain);

        if (!options.slot_save_path.empty()) {
            std::error_code directory_error;
            std::filesystem::create_directories(options.slot_save_path, directory_error);
            if (!std::filesystem::is_directory(options.slot_save_path)) {
                operational_log.server_failure(
                    false, "--slot-save-path is not a usable directory: " +
                               options.slot_save_path.string());
                return 1;
            }
        }
        // One model's service: its Engine loaded and warmed up. Single-model mode builds it before
        // the registry exists, to learn the model's public id; router mode builds each on demand.
        const auto make_service = [&](const ninfer::serve::ServeOptions& model_options) {
            auto service = std::make_unique<ninfer::serve::GenerationService>(
                model_options, startup_log.observer(),
                ninfer::product::engine_diagnostic_observer(logger),
                [&operational_log](const ninfer::SlotAutoSaveEvent& event) {
                    operational_log.slot_auto_save(event);
                });
            startup_log.engine_ready(service->load_summary());
            operational_log.engine_capacity(*service);
            using Clock                            = std::chrono::steady_clock;
            const Clock::time_point warmup_started = Clock::now();
            operational_log.warmup_started();
            try {
                service->warmup();
            } catch (const std::exception& exception) {
                const double seconds =
                    std::chrono::duration<double>(Clock::now() - warmup_started).count();
                operational_log.warmup_failure(seconds, exception.what());
                throw;
            }
            operational_log.warmup_complete(
                std::chrono::duration<double>(Clock::now() - warmup_started).count());
            return service;
        };

        std::vector<ninfer::serve::ModelDefinition> definitions;
        std::unique_ptr<ninfer::serve::GenerationService> first;
        if (!options.router()) {
            try {
                first = make_service(
                    options.copies.empty() ? options : ninfer::serve::copy_options(options, 0));
            } catch (const std::exception& exception) {
                // The startup log names the phase that failed; this is why.
                startup_log.report_error(exception.what(), "--max-concurrency or --max-context");
                return 1;
            }
            definitions.push_back(
                ninfer::serve::ModelDefinition{.id = ninfer::serve::resolve_public_model_id(
                                                   options, first->load_summary().model_name),
                                               .options         = options,
                                               .arguments       = options.effective_arguments,
                                               .load_on_startup = true});
            for (std::size_t copy = 1; copy < options.copies.size(); ++copy) {
                const std::string model            = definitions.front().id;
                ninfer::serve::ServeOptions copied = ninfer::serve::copy_options(options, copy);
                copied.model_id_override           = model;
                std::vector<std::string> arguments = copied.effective_arguments;
                definitions.push_back(
                    ninfer::serve::ModelDefinition{.id = model + "@" + std::to_string(copy + 1),
                                                   .options         = std::move(copied),
                                                   .arguments       = std::move(arguments),
                                                   .load_on_startup = true,
                                                   .copy_of         = model});
            }
        } else {
            std::optional<ninfer::product::ConfigFile> preset;
            if (options.models_preset) {
                try {
                    preset = ninfer::product::read_config_file(*options.models_preset);
                } catch (const std::exception& exception) {
                    operational_log.server_failure(false, std::string("--models-preset ") +
                                                              exception.what());
                    return 1;
                }
            }
            for (ninfer::serve::CatalogModel& model : ninfer::serve::build_catalog(
                     options.models_dir, preset, options.model_layers)) {
                ninfer::serve::ServeOptions model_options =
                    ninfer::serve::parse_serve_options(ninfer::product::CommandLine{
                        .program  = argv[0],
                        .artifact = model.artifact.string(),
                        .layers   = model.layers});
                // The router owns the address, the key and the logs; a model never binds its own.
                model_options.host              = options.host;
                model_options.port              = options.port;
                model_options.api_key           = options.api_key;
                model_options.model_id_override = model.id;
                std::vector<std::string> arguments = model_options.effective_arguments;
                definitions.push_back(
                    ninfer::serve::ModelDefinition{.id              = model.id,
                                                   .aliases         = model.aliases,
                                                   .options         = std::move(model_options),
                                                   .arguments       = std::move(arguments),
                                                   .load_on_startup = model.load_on_startup});
            }
        }
        ninfer::serve::ModelRegistry registry(
            std::move(definitions),
            ninfer::serve::RegistryPolicy{
                .models_max   = options.router() ? options.models_max : 0,
                .autoload     = options.models_autoload,
                .sleep_idle   = std::chrono::seconds(options.sleep_idle_seconds),
                .unload_idle  = std::chrono::seconds(options.unload_idle_seconds),
                .switch_after = std::chrono::seconds(options.models_switch_seconds),
                .hold_min     = std::chrono::seconds(options.models_hold_seconds)},
            [&](const ninfer::serve::ModelDefinition& definition)
                -> std::unique_ptr<ninfer::serve::ModelService> {
                if (first) {
                    return std::make_unique<ninfer::serve::EngineModelService>(std::move(first));
                }
                return std::make_unique<ninfer::serve::EngineModelService>(
                    make_service(definition.options));
            },
            options.router());
        try {
            registry.load_startup_models();
        } catch (const std::exception& exception) {
            operational_log.server_failure(false, exception.what());
            return 1;
        }
        server.attach(registry);
        const ServingScope serving_scope(stop_control, server);

        serving = true;
        operational_log.server_ready(options.host, options.port,
                                     options.router() ? std::string("router")
                                                      : server.public_model_id(),
                                     !options.api_key.empty());
        operational_log.server_urls(options.host, options.port, server.webui_enabled());

        const bool ok = server.listen();
        if (!ok) {
            operational_log.listen_failure(options.host, options.port);
            return 1;
        }
        // The Engine never recovers from an Engine-wide failure: exit with status 2, distinct
        // from the startup failures, so a supervisor reloads the model instead of keeping a dead
        // endpoint up. The engine watch already logged the failure.
        if (server.engine_failed()) { return 2; }
        operational_log.server_stopped();
        return 0;
    } catch (const std::exception& exception) {
        operational_log.server_failure(serving, exception.what());
        return 1;
    }
}
