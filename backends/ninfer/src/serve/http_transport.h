#pragma once

#include "serve/generation_service.h"
#include "serve/request_json.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

[[nodiscard]] NgramSessionHints resolve_ngram_session(const httplib::Request& request,
                                                      const RequestJson& body,
                                                      const ServeOptions& options);
void set_lora_header(httplib::Response& response, const product::SteeringFlags& steering,
                     const GenerationRequest& request);
void set_ngram_generation_header(httplib::Response& response, const NgramArchiveStats& stats);
[[nodiscard]] std::string ngram_generation_comment(const NgramArchiveStats& stats);

class ClientDisconnected final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override { return "client disconnected"; }
};

class ResponseRenderFailure final : public std::runtime_error {
public:
    explicit ResponseRenderFailure(const std::string& message) : std::runtime_error(message) {}
};

struct HttpGenerationStream {
    explicit HttpGenerationStream(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

class SseTransport final {
public:
    using Clock = std::chrono::steady_clock;

    static constexpr std::chrono::seconds kHeartbeatInterval{5};
    static constexpr std::string_view kHeartbeatComment = ": keep-alive\n\n";
    // Anthropic defines a `ping` stream event that clients skip. Unlike a comment it is an event,
    // so it also satisfies a client that abandons a queued request after waiting for its first
    // event.
    static constexpr std::string_view kHeartbeatAnthropic =
        ": keep-alive\n\nevent: ping\ndata: {\"type\":\"ping\"}\n\n";

    // `heartbeat_enabled = false` keeps the liveness checks of poll() but never writes the
    // comment. A stream that declares tools is silent while a long tool call's arguments are
    // buffered until the call closes; a client that reads comment heartbeats as proof of a live but
    // stalled model (WorkBuddy cancels after 30 s of heartbeats without a visible delta) would
    // abort a healthy request.
    explicit SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled,
                          Clock::duration heartbeat_interval = kHeartbeatInterval,
                          Clock::time_point now              = Clock::now(),
                          std::string_view heartbeat         = kHeartbeatComment,
                          bool heartbeat_enabled             = true);

    void write(std::string_view item, Clock::time_point now = Clock::now());
    void write(const std::vector<std::string>& items, Clock::time_point now = Clock::now());

    // Called by the Engine wait loop. Besides observing an already-closed socket, a quiet stream
    // periodically writes an SSE comment so TCP_USER_TIMEOUT has traffic with which to detect an
    // unacknowledged peer. A failed probe marks the request for cancellation. A transport with
    // heartbeats disabled only observes the socket.
    [[nodiscard]] bool poll(Clock::time_point now = Clock::now());

private:
    bool mark_cancelled() noexcept;

    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    Clock::duration heartbeat_interval_;
    std::string_view heartbeat_;
    Clock::time_point last_write_;
    bool heartbeat_enabled_ = true;
};

template <class Render>
void render_and_write(SseTransport& transport, Render&& render) {
    try {
        auto payload = std::forward<Render>(render)();
        transport.write(payload);
    } catch (const ClientDisconnected&) { throw; } catch (const ResponseRenderFailure&) {
        throw;
    } catch (const std::exception& exception) { throw ResponseRenderFailure(exception.what()); }
}

RequestJson parse_json_body(const httplib::Request& request);
[[nodiscard]] bool client_disconnected(const httplib::Request& request);

// The charset keeps clients to UTF-8 that read a body without one as Latin-1: Python's requests for
// text/*, Invoke-RestMethod of Windows PowerShell 5.1 for JSON too.
inline constexpr const char* kEventStreamType = "text/event-stream; charset=utf-8";
inline constexpr const char* kJsonType        = "application/json; charset=utf-8";

void prepare_sse_response(httplib::Response& response);
void configure_http_server_socket(socket_t socket) noexcept;
void set_owned_json_content(httplib::Response& response, std::string body,
                            std::shared_ptr<RequestLifetime> lifetime);

} // namespace ninfer::serve
