#include "serve/dexter_server.h"

#include "serve/dexter_protocol.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kRoute            = "/ws";
constexpr const char* kProbeInstruction = "Move the cursor to the center of the screen.";
constexpr int kPingSeconds              = 20;

// The close codes of the protocol.
constexpr int kBusy        = 1008;
constexpr int kModelFailed = 1011;
constexpr int kRefused     = 4400;
constexpr int kWrongKey    = 4401;
constexpr int kNotFound    = 4404;
constexpr int kStopping    = 4410;

void close(httplib::ws::WebSocket& socket, int code, const std::string& reason) {
    socket.close(static_cast<httplib::ws::CloseStatus>(code), reason); // cuts a long reason
}

// `Authorization: Bearer KEY`, sent once, compared in time that does not depend on where the keys
// differ.
bool key_matches(const httplib::Request& request, const std::string& key) {
    if (key.empty()) { return true; }
    constexpr std::string_view kScheme = "Bearer ";
    if (request.get_header_value_count("Authorization") != 1) { return false; }
    const std::string offered = request.get_header_value("Authorization");
    if (!offered.starts_with(kScheme) || offered.size() != kScheme.size() + key.size()) {
        return false;
    }
    unsigned difference = 0;
    for (std::size_t i = 0; i < key.size(); ++i) {
        difference |= unsigned(offered[kScheme.size() + i] ^ key[i]);
    }
    return difference == 0;
}

// One client: its thread reads messages and decodes frames while a thread of its own runs the
// steps, each on the newest observation there is when it starts.
class Client {
public:
    struct Shared {
        ActionEngine& engine;
        spdlog::logger& log;
        std::atomic<bool> failed{false}; // the last model call
        std::mutex mutex{};
        std::set<std::pair<int, int>> checked_sizes{}; // captures a step has run on
    };

    Client(Shared& shared, httplib::ws::WebSocket& socket) : shared_(shared), socket_(socket) {}

    void serve() {
        std::thread steps([this] { run_steps(); });
        try {
            bool greeted = false;
            std::string bytes;
            for (;;) {
                const auto read = socket_.read(bytes);
                if (read == httplib::ws::Timeout) { continue; }
                if (read == httplib::ws::Fail) { break; }
                if (read == httplib::ws::Text) { refuse("expected a binary message"); }
                dexter::ClientMessage message;
                try {
                    message = dexter::decode(bytes);
                } catch (const std::invalid_argument& error) {
                    refuse(std::string(greeted ? "bad message: " : "bad config: ") + error.what());
                }
                if (const auto* hello = std::get_if<dexter::Hello>(&message)) {
                    if (greeted) { refuse("unexpected message config"); }
                    greeted = true;
                    shared_.log.info("client package {} on {}", hello->package_version,
                                     hello->platform);
                    send(dexter::server_config(shared_.engine.model()));
                    continue;
                }
                if (!greeted) { refuse("the first message must be config"); }
                std::visit([this](const auto& value) { handle(value); }, message);
            }
        } catch (const Refused& error) {
            shared_.log.warn("client refused: {}", error.what());
            close(socket_, kRefused, error.what());
        } catch (const std::exception& error) { fail(error); }
        {
            const std::lock_guard lock(mutex_);
            finished_ = true;
        }
        changed_.notify_all();
        steps.join();
        report();
    }

private:
    class Refused : public std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    [[noreturn]] static void refuse(const std::string& reason) { throw Refused(reason); }

    void send(const std::string& message) { (void)socket_.send(message.data(), message.size()); }

    void fail(const std::exception& error) {
        shared_.failed = true;
        shared_.log.error("the model call failed: {}", error.what());
        close(socket_, kModelFailed, std::string("the model call failed: ") + error.what());
    }

    const ActionRect& capture(const char* what) const {
        if (!capture_) { refuse(std::string(what) + " needs a view the server has set"); }
        return *capture_;
    }

    void require_session(const std::string& id) const {
        if (!session_ || id != session_id_) {
            refuse("bad message: session '" + id + "' is not the active session");
        }
    }

    void handle(const dexter::Hello&) {}

    void handle(const dexter::KeepAlive&) {}

    void handle(const dexter::View& view) {
        if (session_) {
            send(dexter::view_refused("the view cannot change while a session is active"));
            return;
        }
        capture_.reset();
        const auto fitted = shared_.engine.fit_view(view.display, view.wanted);
        if (const auto* reason = std::get_if<std::string>(&fitted)) {
            send(dexter::view_refused(*reason));
            return;
        }
        capture_ = std::get<ActionRect>(fitted);
        send(dexter::view_set(*capture_));
    }

    void handle(const dexter::Warmup& warmup) {
        if (session_) { refuse("warmup is only valid between sessions"); }
        const ActionRect& area = capture("warmup");
        ActionSession probe    = shared_.engine.begin(area.width, area.height);
        probe.instruct(kProbeInstruction);
        observe(probe, {.frame = warmup.frame, .cursor = {}, .frame_id = 0, .time = 0});
        const std::pair size(area.width, area.height);
        bool checked;
        {
            const std::lock_guard lock(shared_.mutex);
            checked = shared_.checked_sizes.contains(size);
        }
        if (!checked) {
            (void)probe.step();
            shared_.failed = false;
            const std::lock_guard lock(shared_.mutex);
            shared_.checked_sizes.insert(size);
        }
        send(dexter::warmup_done());
    }

    void handle(const dexter::SessionBegin& begin) {
        const ActionRect& area = capture("session_begin");
        {
            const std::lock_guard lock(shared_.mutex);
            if (!shared_.checked_sizes.contains({area.width, area.height})) {
                refuse("session_begin needs a warmup of the " + std::to_string(area.width) + "x" +
                       std::to_string(area.height) + " capture");
            }
        }
        if (session_) { refuse("bad message: session '" + session_id_ + "' is still active"); }
        session_    = shared_.engine.begin(area.width, area.height);
        session_id_ = begin.session_id;
        instructed_ = false;
        send(dexter::session_ready(session_id_));
    }

    void handle(const dexter::SessionEnd& end) {
        require_session(end.session_id);
        {
            std::unique_lock lock(mutex_);
            ending_ = true; // a step in flight answers nobody
            changed_.wait(lock, [this] { return !running_; });
            session_.reset();
            pending_ = ending_ = false;
        }
        send(dexter::session_ended(end.session_id));
    }

    void handle(const dexter::Instruction& instruction) {
        require_session(instruction.session_id);
        try {
            session_->instruct(instruction.text, instruction.frame_id);
        } catch (const std::invalid_argument& error) {
            refuse(std::string("bad message: ") + error.what());
        }
        instructed_ = true;
    }

    void handle(const dexter::Observation& seen) {
        require_session(seen.session_id);
        if (!instructed_) { refuse("an obs needs the first instruction of its session"); }
        if (seen.frame.empty()) {
            refuse("bad message: observation " + std::to_string(seen.frame_id) +
                   " has no image, and the model reads every capture");
        }
        observe(*session_, {.frame    = seen.frame,
                            .cursor   = seen.state,
                            .frame_id = seen.frame_id,
                            .time     = seen.time});
        if (seen.request) {
            {
                const std::lock_guard lock(mutex_);
                pending_ = true;
            }
            changed_.notify_all();
        }
        send(dexter::observation_ack(seen.session_id, seen.frame_id));
    }

    static void observe(ActionSession& session, const ActionObservation& seen) {
        try {
            session.observe(seen);
        } catch (const std::invalid_argument& error) {
            refuse(std::string("bad message: ") + error.what());
        }
    }

    void run_steps() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock, [this] { return finished_ || (pending_ && !ending_); });
            if (finished_) { return; }
            pending_ = false;
            running_ = true;
            lock.unlock();
            bool failed = false;
            try {
                const auto start      = Clock::now();
                const ActionStep step = session_->step();
                const double ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                times_ms_.push_back(ms);
                shared_.failed = false;
                lock.lock();
                const bool wanted = !ending_;
                lock.unlock();
                // The end of the session waits for running_, so it follows this answer.
                if (wanted) {
                    send(dexter::actions(session_id_, step, shared_.engine.model(), ms));
                }
            } catch (const std::exception& error) {
                fail(error);
                failed = true;
            }
            lock.lock();
            running_ = false;
            changed_.notify_all();
            if (failed) { return; }
        }
    }

    void report() {
        if (times_ms_.empty()) {
            shared_.log.info("connection ended, no model calls");
            return;
        }
        std::ranges::sort(times_ms_);
        const std::size_t count = times_ms_.size();
        shared_.log.info(
            "connection ended, {} model calls, ms: median {:.1f} p95 {:.1f} max {:.1f}", count,
            times_ms_[count / 2], times_ms_[std::min(count - 1, count * 95 / 100)],
            times_ms_.back());
    }

    Shared& shared_;
    httplib::ws::WebSocket& socket_;
    std::optional<ActionRect> capture_;
    // Changed by the reading thread while no step runs.
    std::optional<ActionSession> session_;
    std::string session_id_;
    bool instructed_ = false;
    std::vector<double> times_ms_; // the step thread's until it is joined

    std::mutex mutex_;
    std::condition_variable changed_;
    bool pending_ = false, running_ = false, ending_ = false, finished_ = false;
};

// POST /v1/step: one step per request, for clients that keep no socket. A client's session lives
// on the server between its requests, which run one after the other.
class StepRoute {
public:
    StepRoute(ActionEngine& engine, spdlog::logger& log, std::atomic<bool>& failed,
              std::size_t sessions)
        : engine_(engine), log_(log), failed_(failed), limit_(sessions) {}

    void step(const httplib::Request& request, httplib::Response& response) {
        const std::string type = request.get_header_value("Content-Type");
        const auto format = type.find("msgpack") != std::string::npos ? dexter::BodyFormat::Msgpack
                                                                      : dexter::BodyFormat::Json;
        try {
            const auto call = dexter::decode_step(request.body, format);
            response.set_content(answer(call, format), format == dexter::BodyFormat::Msgpack
                                                           ? "application/msgpack"
                                                           : "application/json");
        } catch (const std::invalid_argument& error) {
            refuse(response, 400, "invalid_request", error.what());
        } catch (const std::exception& error) {
            failed_ = true;
            log_.error("the model call failed: {}", error.what());
            refuse(response, 500, "model_failed", error.what());
        }
    }

    void end(const httplib::Request& request, httplib::Response& response) {
        const std::lock_guard lock(mutex_);
        if (sessions_.erase(request.matches[1]) == 0) {
            refuse(response, 404, "no_session", "no such session");
            return;
        }
        response.status = 204;
    }

    static void refuse(httplib::Response& response, int status, const char* code,
                       const std::string& message) {
        response.status           = status;
        const nlohmann::json body = {{"error", {{"message", message}, {"code", code}}}};
        response.set_content(body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
                             "application/json");
    }

private:
    struct Session {
        std::mutex mutex;
        ActionSession steps;
        std::int64_t frames = 0;
        std::string instruction;
        std::uint64_t used = 0; // guarded by the route's mutex
    };

    std::string answer(const dexter::StepCall& call, dexter::BodyFormat format) {
        const auto session = find(call);
        const std::lock_guard lock(session->mutex);
        if (!call.instruction.empty() && call.instruction != session->instruction) {
            session->steps.instruct(call.instruction, session->frames);
            session->instruction = call.instruction;
        }
        for (const auto& seen : call.observations) {
            session->steps.observe({.frame    = seen.frame,
                                    .cursor   = seen.state,
                                    .frame_id = session->frames,
                                    .time     = seen.time});
            ++session->frames;
        }
        const auto start      = Clock::now();
        const ActionStep step = session->steps.step();
        failed_               = false;
        const auto& model     = engine_.model();
        return dexter::step_answer(
            step, call.observations.back().time + double(model.action_offset) / model.control_hz,
            std::chrono::duration<double, std::milli>(Clock::now() - start).count(), format);
    }

    // The session of the call, a new one if there is none: the one unused for the longest makes
    // room for it.
    std::shared_ptr<Session> find(const dexter::StepCall& call) {
        const std::lock_guard lock(mutex_);
        auto& session = sessions_[call.session_id];
        if (!session) {
            try {
                session = begin(call);
            } catch (...) {
                sessions_.erase(call.session_id);
                throw;
            }
        }
        session->used  = ++calls_;
        const auto out = session;
        while (sessions_.size() > limit_) {
            sessions_.erase(std::ranges::min_element(
                sessions_, {}, [](const auto& entry) { return entry.second->used; }));
        }
        return out;
    }

    std::shared_ptr<Session> begin(const dexter::StepCall& call) const {
        if (call.instruction.empty()) {
            throw std::invalid_argument("session '" + call.session_id +
                                        "' is new here: its first call needs an instruction");
        }
        const ActionRect area = ActionEngine::frame_area(call.observations.back().frame);
        const auto fitted     = engine_.fit_view(area, area);
        if (const auto* reason = std::get_if<std::string>(&fitted)) {
            throw std::invalid_argument(*reason);
        }
        if (const auto& fit = std::get<ActionRect>(fitted); fit != area) {
            throw std::invalid_argument(
                "the model takes no frames of " + std::to_string(area.width) + "x" +
                std::to_string(area.height) + "; crop them to " + std::to_string(fit.width) + "x" +
                std::to_string(fit.height) + " at (" + std::to_string(fit.x) + ", " +
                std::to_string(fit.y) + ")");
        }
        auto session   = std::make_shared<Session>();
        session->steps = engine_.begin(area.width, area.height);
        return session;
    }

    ActionEngine& engine_;
    spdlog::logger& log_;
    std::atomic<bool>& failed_;
    std::size_t limit_;
    std::mutex mutex_;
    std::map<std::string, std::shared_ptr<Session>, std::less<>> sessions_;
    std::uint64_t calls_ = 0;
};

} // namespace

class DexterServer::Impl {
public:
    Impl(const ServeOptions& options, std::shared_ptr<spdlog::logger> logger)
        : host_(options.host), port_(options.port), key_(options.api_key),
          clients_(options.max_concurrency), log_(std::move(logger)) {
        // A connection holds its worker for its whole life.
        const std::size_t workers = clients_ + 8;
        server_.new_task_queue    = [workers] {
            return new httplib::ThreadPool(workers, workers + 64, workers + 64);
        };
        server_.set_tcp_nodelay(true);
        // A client that steps keeps its connection.
        server_.set_keep_alive_max_count(std::numeric_limits<std::size_t>::max());
        server_.set_websocket_ping_interval(kPingSeconds);
        server_.set_websocket_max_missed_pongs(1);
    }

    bool bind() { return server_.bind_to_port(host_, port_); }

    bool listen(ActionEngine& engine, std::string model_id) {
        Client::Shared shared{.engine = engine, .log = *log_};
        server_.WebSocket(".*", [&](const httplib::Request& request, httplib::ws::WebSocket& ws) {
            if (const auto refusal = admit(request, ws)) {
                close(ws, refusal->first, refusal->second);
                return;
            }
            Client(shared, ws).serve();
            const std::lock_guard lock(mutex_);
            std::erase(sockets_, &ws);
        });
        StepRoute steps(engine, *log_, shared.failed, clients_);
        const auto with_key = [&](auto&& serve) {
            return [&, serve](const httplib::Request& request, httplib::Response& response) {
                if (!key_matches(request, key_)) {
                    StepRoute::refuse(response, 401, "invalid_api_key",
                                      "missing or invalid API key");
                    return;
                }
                serve(request, response);
            };
        };
        server_.Post("/v1/step", with_key([&](const auto& request, auto& response) {
                         steps.step(request, response);
                     }));
        server_.Delete(
            R"(/v1/step/([A-Za-z0-9_-]{1,64}))",
            with_key([&](const auto& request, auto& response) { steps.end(request, response); }));
        server_.Get("/health", [&](const httplib::Request&, httplib::Response& response) {
            const bool failed = shared.failed;
            response.status   = failed ? 503 : 200;
            response.set_content(failed ? R"({"status":"error"})" : R"({"status":"ok"})",
                                 "application/json");
        });
        server_.Get("/v1/models", with_key([&](const auto&, auto& response) {
                        const nlohmann::json models = {
                            {"object", "list"},
                            {"data", nlohmann::json::array({{{"id", model_id},
                                                             {"object", "model"},
                                                             {"owned_by", "ninfer"}}})}};
                        response.set_content(models.dump(), "application/json");
                    }));
        return server_.listen_after_bind();
    }

    void stop() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
            for (auto* socket : sockets_) { close(*socket, kStopping, "the server is stopping"); }
        }
        server_.stop();
    }

private:
    std::optional<std::pair<int, std::string>> admit(const httplib::Request& request,
                                                     httplib::ws::WebSocket& ws) {
        const bool route = request.path == kRoute && request.params.empty();
        if (!key_.empty() && !(route && key_matches(request, key_))) {
            return std::pair(kWrongKey, std::string("wrong or missing key"));
        }
        if (!route) { return std::pair(kNotFound, std::string("the server speaks on /ws only")); }
        const std::lock_guard lock(mutex_);
        if (stopping_) { return std::pair(kStopping, std::string("the server is stopping")); }
        const auto open = std::ranges::count_if(
            sockets_, [](const httplib::ws::WebSocket* socket) { return socket->is_open(); });
        if (std::size_t(open) >= clients_) {
            return std::pair(kBusy, std::string("another client is connected to this server"));
        }
        sockets_.push_back(&ws);
        return std::nullopt;
    }

    std::string host_;
    int port_;
    std::string key_;
    std::size_t clients_;
    std::shared_ptr<spdlog::logger> log_;
    httplib::Server server_;
    std::mutex mutex_;
    std::vector<httplib::ws::WebSocket*> sockets_;
    bool stopping_ = false;
};

DexterServer::DexterServer(const ServeOptions& options, std::shared_ptr<spdlog::logger> logger)
    : impl_(std::make_unique<Impl>(options, std::move(logger))) {}

DexterServer::~DexterServer() = default;

bool DexterServer::bind() { return impl_->bind(); }

bool DexterServer::listen(ActionEngine& engine, std::string model_id) {
    return impl_->listen(engine, std::move(model_id));
}

void DexterServer::stop() { impl_->stop(); }

void require_action_options(const ServeOptions& options) {
    constexpr std::array<std::string_view, 9> kTaken = {
        "--host",      "--port",        "--api-key",
        "--model-id",  "--device",      "--max-concurrency",
        "--log-level", "--log-colours", "--gpu-clock-floor"};
    for (const std::string& argument : options.effective_arguments) {
        if (argument.starts_with("--") && std::ranges::find(kTaken, argument) == kTaken.end()) {
            throw std::invalid_argument(argument +
                                        " does not apply to an action model (DexterPolicy)");
        }
    }
    if (options.max_concurrency_auto || options.max_concurrency == 0) {
        throw std::invalid_argument("an action model takes a --max-concurrency of 1 to " +
                                    std::to_string(kMaximumConcurrency) + ", its clients at once");
    }
}

} // namespace ninfer::serve
