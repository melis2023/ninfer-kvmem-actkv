#include "core/graph_branch.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("graph branch: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}

} // namespace

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &status), "cudaStreamIsCapturing");
    return status == cudaStreamCaptureStatusActive;
}

CaptureDependencies capture_dependencies(cudaStream_t stream) {
    CaptureDependencies d;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* nodes   = nullptr;
    std::size_t count              = 0;
#if CUDART_VERSION >= 13000
    const cudaGraphEdgeData* edges = nullptr;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &edges, &count),
          "cudaStreamGetCaptureInfo");
    if (edges != nullptr) { d.edges.assign(edges, edges + count); }
#else
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &nodes, &count),
          "cudaStreamGetCaptureInfo");
#endif
    if (count != 0) { d.nodes.assign(nodes, nodes + count); }
    return d;
}

void set_capture_dependencies(cudaStream_t stream, const CaptureDependencies& dependencies) {
    // The call takes non-const arrays; it reads them.
    auto* nodes = const_cast<cudaGraphNode_t*>(dependencies.nodes.data());
#if CUDART_VERSION >= 13000
    check(cudaStreamUpdateCaptureDependencies(
              stream, nodes, dependencies.edges.empty() ? nullptr : dependencies.edges.data(),
              dependencies.nodes.size(), cudaStreamSetCaptureDependencies),
          "cudaStreamUpdateCaptureDependencies");
#else
    check(cudaStreamUpdateCaptureDependencies(stream, nodes, dependencies.nodes.size(),
                                              cudaStreamSetCaptureDependencies),
          "cudaStreamUpdateCaptureDependencies");
#endif
}

void add_capture_dependencies(cudaStream_t stream, const std::vector<cudaGraphNode_t>& nodes) {
    if (nodes.empty()) { return; }
    auto* list = const_cast<cudaGraphNode_t*>(nodes.data());
#if CUDART_VERSION >= 13000
    check(cudaStreamUpdateCaptureDependencies(stream, list, nullptr, nodes.size(),
                                              cudaStreamAddCaptureDependencies),
          "cudaStreamUpdateCaptureDependencies");
#else
    check(cudaStreamUpdateCaptureDependencies(stream, list, nodes.size(),
                                              cudaStreamAddCaptureDependencies),
          "cudaStreamUpdateCaptureDependencies");
#endif
}

void GraphBranch::keep_last(cudaStream_t stream) {
    const CaptureDependencies last = capture_dependencies(stream);
    last_.insert(last_.end(), last.nodes.begin(), last.nodes.end());
}

void GraphBranch::join(cudaStream_t stream) {
    if (last_.empty()) { return; }
    std::sort(last_.begin(), last_.end());
    last_.erase(std::unique(last_.begin(), last_.end()), last_.end());
    std::vector<cudaGraphNode_t> last;
    last.swap(last_);
    add_capture_dependencies(stream, last);
}

} // namespace ninfer
