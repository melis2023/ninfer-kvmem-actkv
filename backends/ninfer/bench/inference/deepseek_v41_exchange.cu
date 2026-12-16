#include "core/fast_decode_exchange.h"
#include "core/expert_parallel.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
using namespace ninfer;
using U              = unsigned long long;
using Clock          = std::chrono::steady_clock;
namespace gguf       = ninfer::ops::gguf;
constexpr int hidden = 5120, topk = 6, capacity = 65536;

struct Layout {
    int rows, n, act, scale, ids, weights, bytes;

    explicit Layout(int t)
        : rows(t), n(t * hidden), act(int(gguf::vector_activation_bytes(hidden, t))) {
        auto align = [](int v) { return (v + 255) / 256 * 256; };
        scale      = align(act);
        ids        = scale + align(4 * t);
        weights    = ids + align(4 * topk * t);
        bytes      = weights + 4 * topk * t;
    }
};

__host__ __device__ unsigned pattern(unsigned i, unsigned step) {
    return i * 3343u + step * 2654435761u;
}

__global__ void generate(unsigned* src, U* sums, Layout l, const unsigned* step) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < l.bytes / 4) src[i] = pattern(i, *step);
    if (i < l.n) sums[i] = U(i) - *step;
}

__device__ U mix(unsigned a, unsigned b, unsigned c, unsigned d, int rank) {
    return ((U(a) << 32) | b) * U(2 * rank + 1) + ((U(c) << 32) | d) * U(rank + 7);
}

__global__ void reply(const unsigned* x, U* out, Layout l, int r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= l.n) return;
    out[i] = mix(x[i % (l.act / 4)], x[l.scale / 4 + i % l.rows],
                 x[l.ids / 4 + i % (topk * l.rows)], x[l.weights / 4 + i % (topk * l.rows)], r);
}

__global__ void verify(const U* sums, Layout l, int ranks, const unsigned* step, unsigned* bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= l.n) return;
    unsigned s = *step;
    U expected = U(i) - s;
    for (int r = 1; r < ranks; ++r)
        expected += mix(pattern(i % (l.act / 4), s), pattern(l.scale / 4 + i % l.rows, s),
                        pattern(l.ids / 4 + i % (topk * l.rows), s),
                        pattern(l.weights / 4 + i % (topk * l.rows), s), r);
    if (sums[i] != expected) atomicAdd(bad, 1u);
}

__global__ void advance(unsigned* it) { ++*it; }

int main(int argc, char** argv) {
    int R = 0;
    CUDA_CHECK(cudaGetDeviceCount(&R));
    if (R != 2 && R != 4) {
        fprintf(stderr, "Expose exactly 2 or 4 idle physical devices\n");
        return 2;
    }
    std::vector<int> ids;
    for (int r = 0; r < R; ++r) ids.push_back(r);
    DeviceContext device(ids);
    auto root = device.rank(0).stream;
    std::vector<cudaStream_t> streams;
    for (auto& note : device.peer_notes()) printf("peer: %s\n", note.c_str());
    for (int r = 0; r < R; r++) {
        streams.push_back(device.rank(r).stream);
        if (!r) continue;
        printf("root-peer%d=%d peer%d-root=%d\n", r, device.peer_access(0, r), r,
               device.peer_access(r, 0));
        if (device.peer_access(0, r) || device.peer_access(r, 0) ||
            device.rank(0).device == device.rank(r).device) {
            fprintf(stderr, "not host-staged; skipping\n");
            return 3;
        }
    }
    CUDA_CHECK(cudaSetDevice(device.rank(0).device));
    const unsigned mask = (1u << R) - 2;
    printf("R=%d CTA=%d activation1=%d packed1=%d\n", R, FastDecodeExchange::kUpBlocks,
           Layout(1).act, Layout(1).bytes);
    constexpr int maxn = hidden * 8;
    FastDecodeExchange fast(device, capacity, maxn);
    ExpertParallelExchange stage(device, capacity, maxn * sizeof(U));
    DeviceBuffer src(capacity), pack(capacity), sums(maxn * sizeof(U)), state(8);
    auto* it         = static_cast<unsigned*>(state.p);
    auto* y          = static_cast<U*>(sums.p);
    auto* x          = static_cast<unsigned*>(src.p);
    const int passes = argc > 1 ? std::stoi(argv[1]) : 32;
    if (passes < 1 || passes > 1024) return 4;
    // Under instrumentation, run one transport and capture mode per process.
    const bool isolated = argc == 4;
    if (argc > 2 && !isolated) return 4;
    const int only_graph = isolated ? std::stoi(argv[2]) : -1;
    const int only_mode = isolated ? std::stoi(argv[3]) : -1;
    if (isolated && (unsigned(only_graph) > 1 || unsigned(only_mode) > 1)) return 4;
    constexpr int layers = 16;
    for (int graph = 0; graph <= 1; graph++)
        for (int T = 1; T <= 9; T++) {
            if (isolated && graph != only_graph) continue;
            state.fill();
            CUDA_CHECK(cudaDeviceSynchronize());
            auto pass = [&](bool mapped) {
                if (mapped) fast.begin_pass(root, streams, mask);
                for (int j = 0; j < layers; j++) {
                    Layout l(T <= 8 ? T : 1 + (j * 5) % 8);
                    const int t = l.rows, blocks = l.n / 256;
                    const size_t bytes = l.n * sizeof(U);
                    generate<<<blocks, 256, 0, root>>>(x, y, l, it);
                    std::array<FastDecodeExchange::DownPiece, 4> pieces{
                        {{x, 0, size_t(l.act)},
                         {x + l.scale / 4, size_t(l.scale), size_t(4 * t)},
                         {x + l.ids / 4, size_t(l.ids), size_t(4 * topk * t)},
                         {x + l.weights / 4, size_t(l.weights), size_t(4 * topk * t)}}};
                    size_t slot = 0;
                    if (mapped)
                        fast.send_down(pieces, mask, root);
                    else {
                        for (auto p : pieces)
                            CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(pack.p) + p.dst_offset,
                                                       p.src, p.bytes, cudaMemcpyDeviceToDevice,
                                                       root));
                        slot = stage.send(pack.p, l.bytes, root);
                    }
                    for (int r = 1; r < R; r++) {
                        RankBinding bind(device, r);
                        auto peer = streams[r];
                        auto* in =
                            static_cast<unsigned*>(mapped ? fast.recv_down(r, l.bytes, peer)
                                                          : stage.receive(r, l.bytes, slot, peer));
                        auto* part = static_cast<U*>(stage.part(r));
                        reply<<<blocks, 256, 0, peer>>>(in, part, l, r);
                        if (mapped)
                            fast.reply_fixed(r, part, l.n, peer);
                        else
                            stage.reply(r, bytes, slot, peer);
                    }
                    std::vector<const U*> parts;
                    if (mapped) {
                        FastDecodeExchange::Destinations dst;
                        for (int r = 1; r < R; r++) {
                            dst.parts[r] = static_cast<U*>(stage.received(r));
                            parts.push_back(dst.parts[r]);
                        }
                        fast.collect_fixed(dst, l.n, mask, root);
                    } else {
                        for (void* p : stage.collect(bytes, slot, root))
                            parts.push_back(static_cast<const U*>(p));
                    }
                    gguf::add_fixed_parts(y, parts.data(), int(parts.size()), l.n, root);
                    verify<<<blocks, 256, 0, root>>>(y, l, R, it, it + 1);
                    advance<<<1, 1, 0, root>>>(it);
                    CUDA_CHECK(cudaGetLastError());
                }
                if (mapped) fast.end_pass(root, streams, mask);
            };
            cudaGraphExec_t exec[2]{};
            if (graph)
                for (int m = 0; m < 2; m++) {
                    if (isolated && m != only_mode) continue;
                    CUDA_CHECK(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
                    pass(m);
                    cudaGraph_t g;
                    CUDA_CHECK(cudaStreamEndCapture(root, &g));
                    CUDA_CHECK(cudaGraphInstantiate(&exec[m], g, 0));
                    CUDA_CHECK(cudaGraphDestroy(g));
                }
            std::vector<double> us[2];
            const int rounds = isolated ? 2 : 8;
            for (int rep = 0; rep < rounds; rep++)
                for (int k = 0; k < 2; k++) {
                    int m      = (rep + k) % 2;
                    if (isolated && m != only_mode) continue;
                    auto start = Clock::now();
                    for (int i = 0; i < passes; i++) {
                        if (graph) {
                            CUDA_CHECK(cudaGraphLaunch(exec[m], root));
                        } else
                            pass(m);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(root));
                    fast.check();
                    if (rep)
                        us[m].push_back(
                            std::chrono::duration<double, std::micro>(Clock::now() - start)
                                .count() /
                            (passes * layers));
                }
            unsigned result[2]{};
            state.copy_to_host(result, 8);
            for (int m = 0; m < 2; m++) {
                std::sort(us[m].begin(), us[m].end());
                if (exec[m]) { CUDA_CHECK(cudaGraphExecDestroy(exec[m])); }
            }
            if (isolated) {
                printf("graph=%d mapped=%d T=%d steps=%u bad=%u\n", graph, only_mode, T,
                       result[0], result[1]);
                fflush(stdout);
                if (result[0] != rounds * passes * layers || result[1]) return 1;
                continue;
            }
            printf("graph=%d T=%s stage=%.3f mapped=%.3f delta=%+.2f%% steps=%u bad=%u\n", graph,
                   T == 9 ? "mixed" : std::to_string(T).c_str(), us[0][3], us[1][3],
                   100 * (us[1][3] / us[0][3] - 1), result[0], result[1]);
            fflush(stdout);
            if (result[0] != 16 * passes * layers || result[1]) return 1;
        }
    fast.cancel();
    try {
        fast.check();
    } catch (const std::runtime_error&) { return 0; }
    return 5;
}
