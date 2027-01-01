// Mistral 5 Nano's branched passes and its second sequence on a real artifact (skipped without one):
//   NINFER_MISTRAL5_ARTIFACT  a .ninfer of the family
//   NINFER_MISTRAL5_EXPERTS   device (the default), host or disk places the routed experts
// A branch pass reads several continuations of one state in one pass, each seeing none of the
// others (label reads, CausalScoring). The prompt route's rounding depends on a pass's width, so a
// branch is compared with a pass of the same shape, bit for bit: alone, it reads as a plain chunk
// of its tokens; beside another branch, it reads the same whatever that branch's tokens are, in
// either place; after a prompt's last chunk in one pass, the sequence keeps the chunk's state and
// nothing of the branches. A prompt on the second sequence reads bit for bit as on the first, and
// a decode step of both in one pass gives both the same row.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/mistral5/executor.h"
#include "../real_test_env.h"
#include "largest_error.h"
#include "real_load.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace mistral5 = ninfer::models::mistral5;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::vector<float> host_logits(mistral5::Executor& executor, std::uint32_t rows) {
    const Tensor logits = executor.logits(rows);
    std::vector<__nv_bfloat16> raw(std::size_t(logits.ne[0]) * rows);
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(raw.data(), logits.data, raw.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) { out[i] = __bfloat162float(raw[i]); }
    return out;
}

// Row `row` of `rows` host logits.
std::vector<float> column(const std::vector<float>& logits, std::uint32_t rows, std::uint32_t row) {
    const std::size_t vocab = logits.size() / rows;
    return {logits.begin() + std::ptrdiff_t(row * vocab),
            logits.begin() + std::ptrdiff_t((row + 1) * vocab)};
}

double largest_difference(const std::vector<float>& a, const std::vector<float>& b,
                          std::int32_t domain) {
    double worst = 0;
    for (std::int32_t i = 0; i < domain; ++i) {
        ninfer::test::keep_largest(worst, double(std::fabs(a[std::size_t(i)] - b[std::size_t(i)])));
    }
    return worst;
}

// Deterministic ordinary token ids (Tekken's first 1000 ids are its control tokens).
std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525u + 1013904223u;
        token = std::int32_t(1000 + (state >> 8) % 60000);
    }
    return out;
}

std::vector<std::int32_t> joined(const std::vector<std::int32_t>& a,
                                 const std::vector<std::int32_t>& b) {
    std::vector<std::int32_t> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Mistral 5 branches: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    auto model = test::load_mistral5(reader, artifact_path,
                                     test::experts_from_env("NINFER_MISTRAL5_EXPERTS"), device);
    const auto domain = std::int32_t(model->resources().public_token_count);
    mistral5::Options options;
    options.max_context   = 4096;
    options.prefill_chunk = 2048;
    options.sequences     = 2;
    mistral5::Executor executor(*model, device, options);
    executor.warm_up();

    // Branches A and B, and B2 and A2 of their lengths with other tokens.
    const std::vector<std::int32_t> prefix = tokens(300, 1), a = tokens(51, 2), b = tokens(45, 3),
                                    a2 = tokens(51, 4), b2 = tokens(45, 5);
    const std::uint32_t la = std::uint32_t(a.size()), lb = std::uint32_t(b.size());
    const std::vector<std::uint32_t> ab{la, lb}, ba{lb, la};

    executor.reset(0);
    executor.forward(0, prefix, 1);
    mistral5::Snapshot state;
    executor.snapshot(0, state);
    const auto from_state = [&] { executor.restore(0, state); };
    const auto branches   = [&](const std::vector<std::int32_t>& run,
                              std::span<const std::uint32_t> lengths) {
        from_state();
        executor.forward_branches(0, run, lengths);
        return host_logits(executor, std::uint32_t(lengths.size()));
    };

    from_state();
    executor.forward(0, a, 1);
    const std::vector<float> a_plain = host_logits(executor, 1);
    const std::vector<float> a_alone = branches(a, std::vector<std::uint32_t>{la});
    expect(executor.position(0) == prefix.size(), "a branch pass leaves the sequence where it was");
    const double alone = largest_difference(a_alone, a_plain, domain);
    std::cout << "a branch alone against its plain chunk, max |logit difference|: " << alone << '\n';
    expect(alone == 0, "a branch alone reads as a plain chunk");

    const std::vector<float> with_b = branches(joined(a, b), ab), with_b2 = branches(joined(a, b2), ab);
    const std::vector<float> after_b = branches(joined(b, a), ba), after_b2 = branches(joined(b2, a), ba);
    const std::vector<float> a2_then_b = branches(joined(a2, b), ab);
    const double first  = largest_difference(column(with_b, 2, 0), column(with_b2, 2, 0), domain);
    const double second = largest_difference(column(after_b, 2, 1), column(after_b2, 2, 1), domain);
    const double behind = largest_difference(column(with_b, 2, 1), column(a2_then_b, 2, 1), domain);
    std::cout << "a branch against another branch's tokens, max |logit difference|: first " << first
              << ", second " << second << ", second behind another first " << behind << '\n';
    expect(first == 0, "the first branch reads the same whatever the second holds");
    expect(second == 0, "the second branch reads the same whatever the first holds");
    expect(behind == 0, "the second branch reads the same behind another first branch");
    std::cout << "A's last logits as the first of two branches against its plain chunk: "
              << largest_difference(column(with_b, 2, 0), a_plain, domain) << '\n';

    // The prompt's last chunk with both branches in one pass: the branches read as in a branch
    // pass of the same shape whatever the other holds, and the sequence ends at the prompt's end
    // with nothing of them: it continues the same after branches of other tokens.
    const std::size_t cut   = 250;
    const auto head         = std::span(prefix).first(cut);
    const auto tail         = std::span(prefix).subspan(cut);
    const auto one_pass_run = [&](const std::vector<std::int32_t>& run) {
        executor.reset(0);
        executor.forward(0, head, 1);
        executor.forward_prompt_branches(0, tail, run, ab);
        std::vector<float> read = host_logits(executor, 2);
        expect(executor.position(0) == prefix.size(),
               "a one-pass read leaves the sequence at its prompt's end");
        executor.forward(0, a, 1);
        return std::pair{read, host_logits(executor, 1)};
    };
    const auto [read_b, next_b]   = one_pass_run(joined(a, b));
    const auto [read_b2, next_b2] = one_pass_run(joined(a, b2));
    const double one_pass_first   = largest_difference(column(read_b, 2, 0), column(read_b2, 2, 0), domain);
    const double one_pass_next    = largest_difference(next_b, next_b2, domain);
    std::cout << "one pass against the other branch's tokens: first " << one_pass_first
              << ", the sequence after it " << one_pass_next << '\n';
    expect(one_pass_first == 0, "a one-pass branch reads the same whatever the other holds");
    expect(one_pass_next == 0, "a one-pass read leaves nothing of its branches in the sequence");

    // The second sequence: the same prompt reads as on the first, and one decode step of both
    // gives both the same row.
    executor.reset(0);
    executor.forward(0, prefix, 1);
    executor.forward(0, a, 1);
    const std::vector<float> first_sequence = host_logits(executor, 1);
    executor.reset(1);
    executor.forward(1, prefix, 1);
    executor.forward(1, a, 1);
    const double second_sequence = largest_difference(host_logits(executor, 1), first_sequence, domain);
    const std::vector<std::uint32_t> both{0, 1};
    const std::vector<std::int32_t> step{b.front(), b.front()};
    executor.decode(both, step);
    const std::vector<float> rows = host_logits(executor, 2);
    const double decoded = largest_difference(column(rows, 2, 0), column(rows, 2, 1), domain);
    std::cout << "the second sequence against the first: prompt " << second_sequence
              << ", one decode step of both " << decoded << '\n';
    expect(second_sequence == 0, "a prompt on the second sequence reads as on the first");
    expect(decoded == 0, "a decode step of both sequences gives both the same row");

    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Mistral 5 branches\n";
    return failures == 0 ? 0 : 1;
}
