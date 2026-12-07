#pragma once

// ninfer - branches of a capturing stream's CUDA graph: the dependencies a stream's next captured
// node takes, read and replaced, and work captured beside the stream's own line, which the stream
// joins later.

#include <cuda_runtime.h>

#include <utility>
#include <vector>

namespace ninfer {

// The nodes a capturing stream's next node depends on, with their edge data (CUDA 13; empty: the
// default edges, as CUDA 12 always has).
struct CaptureDependencies {
    std::vector<cudaGraphNode_t> nodes;
    std::vector<cudaGraphEdgeData> edges;
};

// Whether `stream` is capturing a graph now (cudaStreamCaptureStatusActive).
[[nodiscard]] bool capturing(cudaStream_t stream);
// A capturing stream's dependencies.
[[nodiscard]] CaptureDependencies capture_dependencies(cudaStream_t stream);
// Replaces a capturing stream's dependencies.
void set_capture_dependencies(cudaStream_t stream, const CaptureDependencies& dependencies);
// Adds nodes to a capturing stream's dependencies, with default edges.
void add_capture_dependencies(cudaStream_t stream, const std::vector<cudaGraphNode_t>& nodes);

// Work captured beside a stream's line. fork() captures `work` on the stream from dependencies the
// capture had earlier (`from`) and then returns the stream to the dependencies it had, so the
// stream's next nodes do not wait for the work; join() makes the stream's next node also depend on
// the work's last nodes. Whatever the work reads or writes stays valid until join(). On a stream
// that is not capturing, fork() runs the work in stream order and join() does nothing.
class GraphBranch {
public:
    template <class Work>
    void fork(cudaStream_t stream, const CaptureDependencies& from, Work&& work) {
        if (!capturing(stream)) {
            std::forward<Work>(work)();
            return;
        }
        const CaptureDependencies line = capture_dependencies(stream);
        set_capture_dependencies(stream, from);
        std::forward<Work>(work)();
        keep_last(stream);
        set_capture_dependencies(stream, line);
    }
    void join(cudaStream_t stream);

private:
    void keep_last(cudaStream_t stream);

    std::vector<cudaGraphNode_t> last_;
};

} // namespace ninfer
