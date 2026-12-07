#pragma once

#include "core/mapped_host_copy.h"
#include "ninfer/engine_options.h"
#include "runtime/engine/diagnostics.h"

namespace ninfer::runtime {

// Whether a model decodes in CUDA Graphs. CudaGraphMode::Auto keeps them unless the model's routed
// experts are in host memory or on disk (`host_experts`) where a device's copies queue behind one
// another (serialized_copy_queue: Windows, WSL2). A replayed graph there waits on the device for the
// expert delivery, and on Windows such graphs hung at the first replay whose delivery had device work
// to do, with the delivery copying by kernel as by the copy engine (#444, #357); eager passes wait for
// the delivery on the host. CudaGraphMode::On keeps the graphs there too. Says so when Auto turns
// them off.
[[nodiscard]] inline bool resolve_cuda_graphs(const EngineOptions& options, bool host_experts) {
    switch (options.cuda_graph_mode) {
    case CudaGraphMode::On:
        return true;
    case CudaGraphMode::Off:
        return false;
    case CudaGraphMode::Auto:
        break;
    }
    if (!host_experts || !serialized_copy_queue()) { return true; }
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                       "CUDA Graphs off: host or disk experts decode eagerly under WDDM "
                       "(--cuda-graph keeps the graphs)");
    return false;
}

[[nodiscard]] inline CudaGraphMode resolved_cuda_graph_mode(bool graphs) noexcept {
    return graphs ? CudaGraphMode::On : CudaGraphMode::Off;
}

} // namespace ninfer::runtime
