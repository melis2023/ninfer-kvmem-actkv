#pragma once

#include "ninfer/startup.h"
#include "ninfer/types_fwd.h"

#include <memory>
#include <string_view>

namespace ninfer::product {

class LoggingRuntime;

// Product-side renderer for the neutral Engine startup observer. Returned observers retain the
// rendering state, so the callback remains self-contained if copied with Engine options.
class StartupLogRenderer {
public:
    explicit StartupLogRenderer(LoggingRuntime& logging);
    ~StartupLogRenderer();

    StartupLogRenderer(const StartupLogRenderer&)            = delete;
    StartupLogRenderer& operator=(const StartupLogRenderer&) = delete;
    StartupLogRenderer(StartupLogRenderer&&)                 = delete;
    StartupLogRenderer& operator=(StartupLogRenderer&&)      = delete;

    [[nodiscard]] StartupObserver observer();
    void engine_ready(const LoadSummary& load);
    // The error that stopped the program. Where startup stopped in a phase that sizes the requests'
    // state, KV and workspace (initializing runtime, preparing CUDA graphs) and the device ran out
    // of memory, a second line names `options`, the ones that size them.
    void report_error(std::string_view error, std::string_view options);

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer::product
