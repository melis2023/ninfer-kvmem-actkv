// Hy4-Flash: calls queued behind a busy GPU on an artifact (skipped without one; the synthetic
// release of tests/convert/test_hy4_flash.py serves):
//   NINFER_HY4_FLASH_ARTIFACT  a .ninfer of the family
// A call stages its tokens, positions, sequences and Engram rows in host buffers that the next one
// rewrites. Prompt pieces of three sequences in one pass, and a decode and a verification call
// after a prompt chunk that keeps no logits, leave the bits that the same calls leave one at a
// time, with the stream held at the start so that every copy out of the buffers waits.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/hy4_flash/engram.h"
#include "models/hy4_flash/executor.h"
#include "models/hy4_flash/model.h"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
namespace hy4 = ninfer::models::hy4_flash;

constexpr std::uint32_t kSequences = 3;

std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed, std::uint32_t domain) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525U + 1013904223U;
        token = std::int32_t((state >> 8) % domain);
    }
    return out;
}

struct Result {
    std::vector<std::byte> decoded, verified;
    std::array<std::vector<std::byte>, kSequences> images;
};

Result run(hy4::Executor& executor, std::uint32_t domain, bool queued) {
    const cudaStream_t stream = executor.head_stream();
    const auto hold           = [&] {
        if (!queued) { return; }
        CUDA_CHECK(cudaLaunchHostFunc(
            stream, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); },
            nullptr));
    };
    const auto settle = [&] {
        if (!queued) { CUDA_CHECK(cudaStreamSynchronize(stream)); }
    };
    const auto logits = [&](std::uint32_t rows) {
        const Tensor source = executor.logits(rows);
        std::vector<std::byte> out(std::size_t(source.ne[0]) * rows * 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(out.data(), source.data, out.size(), cudaMemcpyDeviceToHost));
        return out;
    };
    for (std::uint32_t s = 0; s < kSequences; ++s) { executor.reset(s); }
    const std::array<std::vector<std::int32_t>, 5> prompts{
        tokens(200, 1, domain), tokens(90, 2, domain), tokens(140, 3, domain),
        tokens(60, 4, domain), tokens(30, 5, domain)};
    const std::array<std::uint32_t, 5> owners{0, 1, 2, 0, 1};
    std::vector<hy4::PromptPiece> pieces;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        pieces.push_back({.sequence = owners[i], .tokens = prompts[i], .logits = false});
    }
    hold();
    if (queued) {
        executor.forward_pieces(pieces);
    } else {
        for (const hy4::PromptPiece& piece : pieces) {
            executor.forward(piece.sequence, piece.tokens, 0);
            settle();
        }
    }
    const auto chunk = tokens(150, 6, domain), next = tokens(6, 7, domain);
    const std::array<std::uint32_t, 2> rows{1, 2}, accepted{2, 2};
    Result result;
    hold();
    executor.forward(0, chunk, 0);
    settle();
    executor.decode(rows, std::span(next).first(2));
    result.decoded = logits(2);
    hold();
    executor.forward(0, chunk, 0);
    settle();
    executor.verify(rows, std::span(next).subspan(2, 4));
    result.verified = logits(4);
    executor.commit(rows, accepted);
    for (std::uint32_t s = 0; s < kSequences; ++s) {
        result.images[s].resize(executor.image_bytes(executor.position(s)));
        std::byte* page = result.images[s].data();
        (void)executor.save_image(s, nullptr, std::span(&page, 1), result.images[s].size());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return result;
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_HY4_FLASH_ARTIFACT");
    if (path == nullptr) {
        std::cout << "SKIP Hy4-Flash queued calls: NINFER_HY4_FLASH_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(path);
    auto model = hy4::load_model(reader, {.artifact = path}, device);
    hy4::ExecutorOptions options;
    options.max_context   = 1024;
    options.prefill_chunk = 256;
    options.sequences     = kSequences;
    options.draft_tokens  = 2;
    if (model->config().engram.enabled()) {
        const auto table      = hy4::engram_table_source(reader, path, model->config(), {}, false);
        options.engram_table  = table.layout;
        options.engram_format = table.row_format;
    }
    hy4::Executor executor(*model, device, options);
    executor.warm_up();
    const auto domain  = std::uint32_t(model->resources().public_token_count);
    const Result apart = run(executor, domain, false), queued = run(executor, domain, true);
    int failures      = 0;
    const auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::cerr << "FAIL " << what << '\n';
            ++failures;
        }
    };
    expect(queued.decoded == apart.decoded, "a decode call after a queued prompt chunk");
    expect(queued.verified == apart.verified, "a verification call after a queued prompt chunk");
    for (std::uint32_t s = 0; s < kSequences; ++s) {
        expect(queued.images[s] == apart.images[s],
               "sequence " + std::to_string(s) + " holds the state of its own calls");
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Hy4-Flash queued calls\n";
    return failures == 0 ? 0 : 1;
}
