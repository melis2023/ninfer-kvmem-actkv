#pragma once

// Serves an action model to Dexter's clients: the WebSocket at /ws that the release's own
// dexter-server offers, with GET /health and GET /v1/models beside it.

#include "ninfer/action.h"
#include "serve/serve_options.h"

#include <memory>
#include <string>

namespace spdlog {
class logger;
}

namespace ninfer::serve {

class DexterServer {
public:
    DexterServer(const ServeOptions& options, std::shared_ptr<spdlog::logger> logger);
    ~DexterServer();

    DexterServer(const DexterServer&)            = delete;
    DexterServer& operator=(const DexterServer&) = delete;

    // Reserves the address. False when it is taken.
    [[nodiscard]] bool bind();
    // Serves `engine` until stop(). False when the listener failed.
    [[nodiscard]] bool listen(ActionEngine& engine, std::string model_id);
    // Closes every connection and ends listen(). Does not block; callable from any thread.
    void stop();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// Throws std::invalid_argument naming the first option given that an action model does not take.
void require_action_options(const ServeOptions& options);

} // namespace ninfer::serve
