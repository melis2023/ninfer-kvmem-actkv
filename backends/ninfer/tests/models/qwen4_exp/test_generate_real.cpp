// Qwen3.8-Flash-Next or dense Qwen4 end to end on a real artifact: load it (experts on the stage
// devices, in pinned host memory or on disk), feed chat prompts and greedy-decode short answers,
// checking that each answer names the expected fact and reporting prefill and decode throughput.
// Where decode replays CUDA graphs (experts not on disk), the prompts run again on an eager
// executor and every generated token must be the same. Sequences that take single steps or
// speculative rounds in turn, which moves the graphs the sequences share from one to the next at
// every step, must decode exactly as each did alone. An artifact with its MTP block also decodes
// the prompts by speculative rounds (MTP drafts, one verification, the greedy run kept, the rest
// dropped by the commit), alone and two sequences at once (also with each row verifying its own
// number of drafts, from none to all): fixed-mode repeats must match; differences from plain decode
// or another batch composition are reported. After plain steps of two sequences at once, which
// advance the MTP block by its catch-up alone, drafts must survive at least half as often as after
// the prompts. An artifact with its DFlash2 drafter takes the same checks with the DFlash2 block
// proposing the drafts from its ring of committed target features. Prompts of several sequences
// packed in one span (host or disk experts on one device) must leave each piece the logits it gets
// alone, bit for bit, and a span that keeps the state at a cut inside it the logits and the state
// of two calls split there (plain, with MTP and with DFlash2); with DFlash2, a step whose kept
// state lies before its end the logits and the state of one that keeps it at its end. A prompt fed
// in steps that leave no logits, whose last layer then runs its appends alone, must leave the state
// and logits of steps that leave them, byte for byte. The context cache's sequence images (live
// and at a snapshot) must continue as the sequence they were taken from.
//
//   NINFER_QWEN4_EXP_ARTIFACT  the model's .ninfer (required; skips without it)
//   NINFER_QWEN4_EXP_ADA_FP8   set: admit the FP8 A8 routes on an sm_89 rank (--ada-fp8's load
//                              policy); unset, an FP8 artifact's stored A8 permissions demote to
//                              their A16 routes, which is the other path the load gate guards
//   NINFER_QWEN4_EXP_FACTS     0: weights that know no facts (a synthetic checkpoint); every
//                              check but the expected facts runs
//   NINFER_QWEN4_EXP_DRAFTS    MTP drafts a round (default 3; 0 skips the speculative check)
//   NINFER_QWEN4_EXP_DFLASH2_DRAFTS  DFlash2 drafts a round (default 7; 0 skips its check)
//   NINFER_QWEN4_EXP_DEVICES   comma-separated device ids, one pipeline stage each (default 0)
//   NINFER_QWEN4_EXP_EXPERTS   device | host | disk (default device)
//   NINFER_QWEN4_EXP_NGRAM_TABLE  the n-gram table artifact of a model stored without its table
//   NINFER_QWEN4_EXP_NGRAM_RESIDENCY  disk | ram | ram-hot (default disk); ram-hot takes the
//                                     profile NINFER_QWEN4_EXP_NGRAM_PROFILE and 4 GiB of RAM
//   NINFER_QWEN4_EXP_NGRAM_IO  buffered | direct | mmap (default buffered)
//   NINFER_QWEN4_EXP_PREFILL_CHUNK  the prefill chunk (default 512); a prompt goes in calls of the
//                                   executor's prompt_step(), as the Engine feeds it: with host
//                                   or disk experts on one device, spans of up to eight chunks,
//                                   sixteen in an executor of one sequence
//   NINFER_TEST_KV             the KV format, a --kv-dtype name (default bf16)
//   NINFER_QWEN4_EXP_EXPERT_CACHE_MIB  host or disk experts: the device expert cache (default: what
//                                      the devices have free)
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/sealed_kv.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen4_exp/executor.h"
#include "models/qwen4_exp/model.h"
#include "models/qwen4_exp/ngram_component.h"
#include "models/qwen4_exp/ngram_profile.h"
#include "../real_test_env.h"
#include "largest_error.h"
#include "runtime/engine/model_instance.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::string env_or(const char* name, const char* fallback) {
    const char* value = std::getenv(name);
    return value != nullptr ? value : fallback;
}

// The tokens' bytes as the output channel stores them, without Tokenizer::decode's UTF-8 check:
// a synthetic checkpoint (NINFER_QWEN4_EXP_FACTS=0) decodes byte tokens that need not form UTF-8.
std::string text_of(const ninfer::models::qwen3_5::frontend::Tokenizer& tokenizer,
                    std::span<const int> ids) {
    std::string out;
    for (const int id : ids) { out += tokenizer.decode_token_bytes(id); }
    return out;
}

std::vector<int> device_list() {
    const char* value = std::getenv("NINFER_QWEN4_EXP_DEVICES");
    std::vector<int> out;
    std::stringstream stream(value != nullptr ? value : "0");
    for (std::string item; std::getline(stream, item, ',');) { out.push_back(std::stoi(item)); }
    return out;
}

// The executor queues on its own (non-blocking) streams: read the logits after they are done.
void read_logits(const Executor& executor, std::vector<__nv_bfloat16>& out) {
    if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
        cudaMemcpy(out.data(), executor.logits(1).data, out.size() * 2, cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
        throw std::runtime_error("reading the logits failed");
    }
}

int argmax(const std::vector<__nv_bfloat16>& logits, std::size_t domain) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < domain; ++i) {
        if (__bfloat162float(logits[i]) > __bfloat162float(logits[best])) { best = i; }
    }
    return static_cast<int>(best);
}

struct Prompt {
    std::string text;
    std::string expect; // empty: any answer, for a throughput sample
    int max_tokens = 24;
};

// Runs every prompt from an empty sequence of a fresh executor; returns each prompt's greedy tokens
// and counts the answers that miss their fact.
// With a shared context store, gives the sequence the pages of its first `positions` positions.
void hold_context(Executor& executor, std::uint32_t sequence, std::size_t positions) {
    const auto count = std::min<std::size_t>(positions, executor.options().max_context);
    if (!executor.reserve_context(sequence, static_cast<std::uint32_t>(count))) {
        throw std::runtime_error("the shared context store has too few free pages");
    }
}

std::vector<std::vector<int>> generate(const Model& model, DeviceContext& device,
                                       const ExecutorOptions& options,
                                       const std::vector<Prompt>& prompts, int& failures) {
    Executor executor(model, device, options);
    device.synchronize();
    std::cout << "executor: state " << executor.memory().state_bytes / 1e6 << " MB, workspace "
              << executor.memory().workspace_bytes / 1e6 << " MB, expert cache "
              << executor.memory().expert_cache_bytes / 1e6 << " MB\n";
    const auto& tokenizer    = *model.resources().tokenizer;
    const std::size_t domain = model.resources().public_token_count;
    std::vector<std::vector<int>> out;
    std::vector<__nv_bfloat16> logits(model.config().vocab_size);
    for (const auto& prompt : prompts) {
        executor.release_context(0);
        const auto ids = tokenizer.encode(prompt.text, {.parse_added_tokens = true});
        std::vector<std::int32_t> tokens(ids.begin(), ids.end());
        hold_context(executor, 0, tokens.size() + std::size_t(prompt.max_tokens) + 1);
        const auto prefill_start = Clock::now();
        const std::size_t step = executor.prompt_step();
        for (std::size_t at = 0; at < tokens.size(); at += step) {
            const std::size_t n = std::min<std::size_t>(step, tokens.size() - at);
            executor.forward(0, std::span(tokens).subspan(at, n), 1);
        }
        read_logits(executor, logits);
        const auto prefill_end = Clock::now();
        std::vector<int> generated;
        int next = argmax(logits, domain);
        // Where a decode step's time goes: queueing its work on the host, then waiting for the
        // device to finish it.
        double enqueue = 0.0, wait = 0.0;
        for (int step = 0; step < prompt.max_tokens; ++step) {
            generated.push_back(next);
            if (next == 248046 || next == 248044) { break; }
            const std::int32_t token = next;
            const auto t0 = Clock::now();
            executor.forward(0, std::span(&token, 1), 1);
            const auto t1 = Clock::now();
            read_logits(executor, logits);
            enqueue += seconds(t0, t1);
            wait += seconds(t1, Clock::now());
            next = argmax(logits, domain);
        }
        const auto decode_end  = Clock::now();
        const std::string text = text_of(tokenizer, generated);
        const bool ok          = text.find(prompt.expect) != std::string::npos;
        std::cout << (ok ? "OK   " : "FAIL ") << tokens.size() << " prompt tokens in "
                  << seconds(prefill_start, prefill_end) << " s, " << generated.size()
                  << " tokens at " << double(generated.size()) / seconds(prefill_end, decode_end)
                  << " tok/s (per step: enqueue " << 1e3 * enqueue / std::max<std::size_t>(1, generated.size() - 1)
                  << " ms, wait " << 1e3 * wait / std::max<std::size_t>(1, generated.size() - 1)
                  << " ms): \"" << text << "\"\n";
        failures += ok ? 0 : 1;
        const auto cache = executor.expert_cache_stats();
        if (cache.slots != 0) {
            std::cout << "     expert cache: " << cache.slots << " slots, hit rate "
                      << double(cache.hits) / double(std::max<std::uint64_t>(cache.routes, 1))
                      << " over " << cache.routes << " routes, " << cache.admitted << " admitted ("
                      << cache.copied_bytes / 1e9 << " GB)\n";
        }
        out.push_back(std::move(generated));
    }
    // The n-gram rows: read per pass, and the time the PLE layer's device waited for them.
    const NgramTableStats rows = executor.ngram_stats();
    std::cout << "n-gram rows: " << rows.rows << " in " << rows.batches << " passes, "
              << rows.resident_rows << " from RAM, "
              << 1e6 * rows.read_seconds / double(std::max<std::uint64_t>(rows.batches, 1))
              << " us a pass; " << rows.stalls << " stalls, " << 1e3 * rows.stall_seconds
              << " ms waited\n";
    return out;
}

// Prefills `text` into `sequence`, prompt_step() tokens a call as the Engine feeds a prompt, and
// returns its first greedy token.
int prefill(Executor& executor, const Model& model, std::uint32_t sequence, const std::string& text,
            std::vector<__nv_bfloat16>& logits) {
    const auto ids = model.resources().tokenizer->encode(text, {.parse_added_tokens = true});
    const std::vector<std::int32_t> tokens(ids.begin(), ids.end());
    const std::size_t step = executor.prompt_step();
    for (std::size_t at = 0; at < tokens.size(); at += step) {
        const std::size_t n = std::min<std::size_t>(step, tokens.size() - at);
        executor.forward(sequence, std::span(tokens).subspan(at, n), 1);
    }
    read_logits(executor, logits);
    return argmax(logits, model.resources().public_token_count);
}

// Greedy tokens of `steps` decode steps of one sequence, alone.
std::vector<int> decode_alone(Executor& executor, const Model& model, std::uint32_t sequence,
                              int first, int steps, std::vector<__nv_bfloat16>& logits) {
    std::vector<int> out{first};
    for (int step = 1; step < steps; ++step) {
        const std::int32_t token = out.back();
        executor.forward(sequence, std::span(&token, 1), 1);
        read_logits(executor, logits);
        out.push_back(argmax(logits, model.resources().public_token_count));
    }
    return out;
}

// Each fixed batch must repeat exactly; record differences from solitary greedy decode because
// batch width can change floating-point reductions. A restored sequence must continue exactly.
int check_batch_and_snapshot(const Model& model, DeviceContext& device, ExecutorOptions options) {
    const std::vector<std::string> texts = {
        "<|im_start|>user\nName three primary colors.<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n",
        "<|im_start|>user\nCount from one to ten in words.<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n",
        "<|im_start|>user\nWhat is the boiling point of water in Celsius?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"};
    constexpr int kSteps = 24;
    options.sequences    = static_cast<std::uint32_t>(texts.size());
    Executor executor(model, device, options);
    constexpr std::size_t kHeld = 128;
    for (std::uint32_t s = 0; s < texts.size(); ++s) { hold_context(executor, s, kHeld); }
    std::vector<__nv_bfloat16> logits(model.config().vocab_size);
    std::vector<std::vector<int>> alone;
    for (std::uint32_t s = 0; s < texts.size(); ++s) {
        executor.reset(s);
        alone.push_back(decode_alone(executor, model, s,
                                     prefill(executor, model, s, texts[s], logits), kSteps,
                                     logits));
    }
    std::vector<std::vector<int>> together(texts.size()), first_batch;
    for (int repetition = 0; repetition < 2; ++repetition) {
        together.assign(texts.size(), {});
        for (std::uint32_t s = 0; s < texts.size(); ++s) {
            executor.reset(s);
            together[s].push_back(prefill(executor, model, s, texts[s], logits));
        }
        const std::size_t domain = model.resources().public_token_count;
        std::vector<__nv_bfloat16> batch_logits(logits.size() * texts.size());
        std::vector<std::uint32_t> sequences(texts.size());
        std::iota(sequences.begin(), sequences.end(), 0U);
        for (int step = 1; step < kSteps; ++step) {
            std::vector<std::int32_t> tokens;
            for (const auto& row : together) { tokens.push_back(row.back()); }
            executor.decode(sequences, tokens);
            if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
                cudaMemcpy(batch_logits.data(), executor.logits(std::uint32_t(texts.size())).data,
                           batch_logits.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                throw std::runtime_error("reading the batch logits failed");
            }
            for (std::size_t s = 0; s < texts.size(); ++s) {
                const std::vector<__nv_bfloat16> column(
                    batch_logits.begin() + std::ptrdiff_t(s * logits.size()),
                    batch_logits.begin() + std::ptrdiff_t((s + 1) * logits.size()));
                together[s].push_back(argmax(column, domain));
            }
        }
        if (repetition == 0) { first_batch = together; }
    }
    int failures = 0;
    // Single steps of the sequences in turn: each step's graphs ran the sequence before it.
    std::vector<std::vector<int>> turns(texts.size());
    for (std::uint32_t s = 0; s < texts.size(); ++s) {
        executor.reset(s);
        turns[s].push_back(prefill(executor, model, s, texts[s], logits));
    }
    for (int step = 1; step < kSteps; ++step) {
        for (std::uint32_t s = 0; s < texts.size(); ++s) {
            const std::int32_t token = turns[s].back();
            executor.forward(s, std::span(&token, 1), 1);
            read_logits(executor, logits);
            turns[s].push_back(argmax(logits, model.resources().public_token_count));
        }
    }
    for (std::size_t s = 0; s < texts.size(); ++s) {
        const bool same = turns[s] == alone[s];
        std::cout << (same ? "OK   " : "FAIL ") << "steps in turn decode as alone, sequence " << s
                  << '\n';
        failures += same ? 0 : 1;
    }
    for (std::size_t s = 0; s < texts.size(); ++s) {
        const bool same = together[s] == alone[s];
        std::cout << (same ? "SAME " : "DIFF ") << "batched versus alone, sequence " << s << ": \""
                  << text_of(*model.resources().tokenizer, together[s]) << "\"\n";
        const bool repeat = together[s] == first_batch[s];
        std::cout << (repeat ? "OK   " : "FAIL ") << "batched fixed-mode repeat " << s << '\n';
        failures += repeat ? 0 : 1;
    }
    // A snapshot after the prompt, a detour of decode steps, then the restored sequence.
    SequenceSnapshot snapshot;
    executor.reset(0);
    const int first = prefill(executor, model, 0, texts[0], logits);
    executor.snapshot(0, snapshot);
    const auto before = decode_alone(executor, model, 0, first, kSteps, logits);
    executor.restore(0, snapshot);
    hold_context(executor, 0, kHeld);
    const auto after = decode_alone(executor, model, 0, first, kSteps, logits);
    const bool same  = before == after && before == alone[0];
    std::cout << (same ? "OK   " : "FAIL ") << "restored sequence continues as before\n";
    failures += same ? 0 : 1;
    return failures;
}

// How two logit vectors differ: the positions that differ and the largest difference.
std::string difference(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    std::size_t count = 0;
    float largest     = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const float x = __bfloat162float(a[i]);
        const float y = __bfloat162float(b[i]);
        if (std::memcmp(&a[i], &b[i], 2) != 0) {
            ++count;
            ninfer::test::keep_largest(largest, std::fabs(x - y));
        }
    }
    return " (" + std::to_string(count) + " logits differ, by up to " + std::to_string(largest) +
           ")";
}

// Prompts of several sequences in one span, as the Engine packs prompt steps with host or disk
// experts on one device: each piece's logits must equal those of its prompt fed alone bit for bit,
// and each sequence must then decode as it did alone. The pieces take one to two chunks, one is a
// few tokens (the decode form of the experts) between others, one ends in a chunk of 37 tokens
// (which the staged misses take when the CPU shares them), and one stops at a chunk boundary of its
// prompt, whose rest is fed alone after the span.
int check_packed_prompts(const Model& model, DeviceContext& device, ExecutorOptions options) {
    options.sequences = 4;
    Executor executor(model, device, options);
    if (!executor.packs_prompts()) {
        std::cout << "packed prompts: not checked (no prompt spans)\n";
        return 0;
    }
    const std::uint32_t c = options.prefill_chunk;
    const std::array<std::size_t, 4> lengths = {c + 37, 2 * c + c / 3, c / 2 + 1, 6};
    std::vector<std::vector<std::int32_t>> prompts;
    for (std::size_t s = 0; s < lengths.size(); ++s) {
        std::string text = "<|im_start|>user\nWhich room was warmest? Answer with its number.\n";
        for (std::size_t i = 0; i < lengths[1] / 8 + 16; ++i) {
            text += "Reading " + std::to_string(s * 1000 + i) + ": room " +
                    std::to_string((s * 7 + i * 3) % 23) + " stood at " +
                    std::to_string((s * 13 + i * 37) % 41) + " degrees.\n";
        }
        const auto ids = model.resources().tokenizer->encode(text, {.parse_added_tokens = true});
        if (ids.size() < lengths[s]) { throw std::runtime_error("packed prompts: short fixture"); }
        prompts.emplace_back(ids.begin(), ids.begin() + std::ptrdiff_t(lengths[s]));
    }
    constexpr int kSteps = 8;
    const std::size_t vocab = model.config().vocab_size;
    std::vector<__nv_bfloat16> logits(vocab);
    std::vector<std::vector<__nv_bfloat16>> alone_logits;
    std::vector<std::vector<int>> alone;
    for (std::uint32_t s = 0; s < prompts.size(); ++s) {
        executor.reset(s);
        executor.forward(s, prompts[s], 1);
        read_logits(executor, logits);
        alone_logits.push_back(logits);
        alone.push_back(decode_alone(executor, model, s,
                                     argmax(logits, model.resources().public_token_count), kSteps,
                                     logits));
    }
    // Sequence 2 (one chunk), 3 (six tokens), 0 (two chunks) and the first two chunks of 1.
    for (std::uint32_t s = 0; s < prompts.size(); ++s) { executor.reset(s); }
    const std::array<std::uint32_t, 4> order = {2, 3, 0, 1};
    std::vector<PromptPiece> pieces;
    for (const std::uint32_t s : order) {
        const std::size_t n = s == 1 ? 2 * std::size_t(c) : prompts[s].size();
        pieces.push_back({.sequence = s, .tokens = std::span(prompts[s]).first(n)});
    }
    executor.forward_pieces(pieces);
    std::vector<__nv_bfloat16> packed(vocab * pieces.size());
    if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
        cudaMemcpy(packed.data(), executor.logits(std::uint32_t(pieces.size())).data,
                   packed.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("reading the packed logits failed");
    }
    const std::size_t domain = model.resources().public_token_count;
    int failures = 0;
    std::array<int, 4> firsts{};
    for (std::size_t p = 0; p < order.size(); ++p) {
        const std::uint32_t s = order[p];
        const std::vector<__nv_bfloat16> column(packed.begin() + std::ptrdiff_t(p * vocab),
                                                packed.begin() + std::ptrdiff_t((p + 1) * vocab));
        firsts[s] = argmax(column, domain);
        if (s == 1) { continue; }
        const bool same = std::memcmp(column.data(), alone_logits[s].data(), vocab * 2) == 0;
        std::cout << (same ? "OK   " : "FAIL ") << "packed piece logits equal alone, sequence "
                  << s << ", " << prompts[s].size() << " tokens"
                  << (same ? std::string() : difference(column, alone_logits[s])) << '\n';
        failures += same ? 0 : 1;
    }
    executor.forward(1, std::span(prompts[1]).subspan(2 * std::size_t(c)), 1);
    read_logits(executor, logits);
    const bool rest = std::memcmp(logits.data(), alone_logits[1].data(), vocab * 2) == 0;
    std::cout << (rest ? "OK   " : "FAIL ") << "prompt continued after a packed piece equals alone"
              << (rest ? std::string() : difference(logits, alone_logits[1])) << '\n';
    failures += rest ? 0 : 1;
    firsts[1] = argmax(logits, domain);
    for (std::uint32_t s = 0; s < prompts.size(); ++s) {
        const bool same = decode_alone(executor, model, s, firsts[s], kSteps, logits) == alone[s];
        std::cout << (same ? "OK   " : "FAIL ") << "sequence " << s
                  << " decodes after a packed prompt as alone\n";
        failures += same ? 0 : 1;
    }
    return failures;
}

// The bytes of a snapshot's buffers (device or pinned host), layer after layer, then the MTP
// block's and the ring's.
std::vector<std::byte> snapshot_bytes(const SequenceSnapshot& snapshot) {
    std::vector<const models::qwen4_exp::SnapshotBuffer*> buffers;
    for (const auto& layer : snapshot.layers) {
        for (const auto& buffer : layer.buffers) { buffers.push_back(&buffer); }
    }
    for (const auto& buffer : snapshot.mtp) { buffers.push_back(&buffer); }
    buffers.push_back(&snapshot.ring);
    std::vector<std::byte> out;
    for (const models::qwen4_exp::SnapshotBuffer* buffer : buffers) {
        if (buffer->bytes == 0) { continue; }
        const std::size_t at = out.size();
        out.resize(at + buffer->bytes);
        if (cudaMemcpy(out.data() + at, buffer->p, buffer->bytes, cudaMemcpyDefault) !=
            cudaSuccess) {
            throw std::runtime_error("reading a snapshot failed");
        }
    }
    return out;
}

// A prompt step that passes a cut (Executor::forward with a PromptCut), as the Engine runs one
// across a shared prefix with host or disk experts on one device: its logits must equal those of
// the two calls split at the cut bit for bit, its cut state the snapshot after the first call
// byte for byte, and that state, restored or saved as an image once the sequence moved on, must
// continue the prompt as the sequence did. The cut lies inside a chunk past the DFlash2 window,
// so a drafter's ring is rewritten whole before it, and the step holds more than one window
// after it.
int check_prompt_cut(const Model& model, DeviceContext& device, ExecutorOptions options,
                     const char* label) {
    options.sequences = 1;
    Executor executor(model, device, options);
    if (!executor.packs_prompts()) {
        std::cout << "prompt cut: not checked (no prompt spans)\n";
        return 0;
    }
    const std::uint32_t c = options.prefill_chunk;
    const std::size_t cut = 4 * std::size_t(c) + 133, total = 6 * std::size_t(c) + 77;
    if (total > executor.prompt_step()) {
        std::cout << "prompt cut: not checked (the span holds fewer than six chunks)\n";
        return 0;
    }
    std::string text = "<|im_start|>system\nThe readings below come from one building.\n";
    for (std::size_t i = 0; i < total / 8 + 16; ++i) {
        text += "Reading " + std::to_string(i) + ": room " + std::to_string((i * 3) % 23) +
                " stood at " + std::to_string((i * 37) % 41) + " degrees.\n";
    }
    const auto ids = model.resources().tokenizer->encode(text, {.parse_added_tokens = true});
    if (ids.size() < total) { throw std::runtime_error("prompt cut: short fixture"); }
    const std::vector<std::int32_t> prompt(ids.begin(), ids.begin() + std::ptrdiff_t(total));
    const auto head = std::span(prompt).first(cut), rest = std::span(prompt).subspan(cut);
    constexpr int kSteps = 8;
    const std::size_t vocab  = model.config().vocab_size;
    const std::size_t domain = model.resources().public_token_count;
    std::vector<__nv_bfloat16> logits(vocab), split_logits(vocab);
    int failures = 0;
    const auto report = [&](bool pass, const std::string& what) {
        std::cout << (pass ? "OK   " : "FAIL ") << "prompt cut (" << label << "): " << what << '\n';
        failures += pass ? 0 : 1;
    };
    // Two calls split at the cut, a snapshot between them.
    SequenceSnapshot split;
    executor.reset(0);
    executor.forward(0, head, 1);
    executor.snapshot(0, split);
    const std::vector<std::byte> split_state = snapshot_bytes(split);
    executor.forward(0, rest, 1);
    read_logits(executor, split_logits);
    const auto split_tokens =
        decode_alone(executor, model, 0, argmax(split_logits, domain), kSteps, logits);
    // One call with the cut.
    SequenceSnapshot at;
    executor.reset(0);
    executor.forward(0, prompt, 1, {}, {.tokens = std::uint32_t(cut), .state = &at});
    read_logits(executor, logits);
    const bool same = std::memcmp(logits.data(), split_logits.data(), vocab * 2) == 0;
    report(same, "logits equal two calls split at the cut" +
                     (same ? std::string() : difference(logits, split_logits)));
    device.synchronize();
    report(at.position == split.position && at.drafter_follows == split.drafter_follows &&
               at.context.previous == split.context.previous && snapshot_bytes(at) == split_state,
           "the cut's state equals the snapshot between the calls");
    constexpr std::size_t kPage = 7'000'003;
    const std::size_t count = (executor.image_bytes(at.position) + kPage - 1) / kPage;
    std::vector<std::byte> bytes(count * kPage);
    std::vector<std::byte*> pages(count);
    for (std::size_t i = 0; i < count; ++i) { pages[i] = bytes.data() + i * kPage; }
    const SequenceImage image = executor.save_image(0, &at, pages, kPage);
    report(decode_alone(executor, model, 0, argmax(logits, domain), kSteps, logits) == split_tokens,
           "the sequence decodes on as after the two calls");
    const auto continues = [&](const char* from) {
        executor.forward(0, rest, 1);
        read_logits(executor, logits);
        const bool same = std::memcmp(logits.data(), split_logits.data(), vocab * 2) == 0;
        report(same &&
                   decode_alone(executor, model, 0, argmax(logits, domain), kSteps, logits) ==
                       split_tokens,
               std::string("the prompt continues from ") + from + " as after the two calls" +
                   (same ? std::string() : difference(logits, split_logits)));
    };
    executor.reset(0);
    executor.load_image(0, image, pages, kPage);
    continues("an image of the cut's state, saved after the step");
    executor.restore(0, at);
    continues("the cut's state");
    return failures;
}

// A prompt step whose kept state lies before its end (Executor::forward's state_at, the prompt's
// anchor, as the Engine passes it without the context cache), more than a drafter window long:
// its logits and its state, the drafter's ring among it, must equal those of the step that keeps
// the state at its end, byte for byte, and the sequence must decode on the same.
int check_state_before_end(const Model& model, DeviceContext& device, ExecutorOptions options,
                           const char* label) {
    options.sequences = 1;
    Executor executor(model, device, options);
    const std::uint32_t window = *model.dflash2_config()->sliding_window;
    const std::size_t total    = std::size_t(window) + 3 * std::size_t(options.prefill_chunk) / 2;
    if (!executor.packs_prompts() || total > executor.prompt_step()) {
        std::cout << "state before the step's end: not checked (no span of " << total
                  << " tokens)\n";
        return 0;
    }
    std::string text = "<|im_start|>user\nThe readings below come from one building.\n";
    for (std::size_t i = 0; i < total / 8 + 16; ++i) {
        text += "Reading " + std::to_string(i) + ": room " + std::to_string((i * 5) % 29) +
                " stood at " + std::to_string((i * 31) % 43) + " degrees.\n";
    }
    const auto ids = model.resources().tokenizer->encode(text, {.parse_added_tokens = true});
    if (ids.size() < total) { throw std::runtime_error("state before end: short fixture"); }
    const std::vector<std::int32_t> prompt(ids.begin(), ids.begin() + std::ptrdiff_t(total));
    constexpr int kSteps       = 8;
    const std::size_t vocab    = model.config().vocab_size;
    const std::size_t domain   = model.resources().public_token_count;
    const std::uint32_t anchor = std::uint32_t(total) - 300;
    std::vector<__nv_bfloat16> logits(vocab), end_logits(vocab);
    int failures = 0;
    const auto report = [&](bool pass, const std::string& what) {
        std::cout << (pass ? "OK   " : "FAIL ") << "state before the step's end (" << label
                  << "): " << what << '\n';
        failures += pass ? 0 : 1;
    };
    SequenceSnapshot at_end, before_end;
    executor.reset(0);
    executor.forward(0, prompt, 1);
    read_logits(executor, end_logits);
    executor.snapshot(0, at_end);
    const std::vector<std::byte> end_state = snapshot_bytes(at_end);
    const auto end_tokens =
        decode_alone(executor, model, 0, argmax(end_logits, domain), kSteps, logits);
    executor.reset(0);
    executor.forward(0, prompt, 1, {}, {}, anchor);
    read_logits(executor, logits);
    const bool same = std::memcmp(logits.data(), end_logits.data(), vocab * 2) == 0;
    report(same, "logits equal the step that keeps its end" +
                     (same ? std::string() : difference(logits, end_logits)));
    executor.snapshot(0, before_end);
    report(snapshot_bytes(before_end) == end_state, "the state equals the step that keeps its end");
    report(decode_alone(executor, model, 0, argmax(logits, domain), kSteps, logits) == end_tokens,
           "the sequence decodes on the same");
    return failures;
}

// A prompt fed in steps that leave no logits (Executor::forward with 0 rows), whose last layer
// then runs only its KV and indexer appends (unless an MTP block follows the prompt), must leave
// the sequence's whole state (its image: the paged KV, the indexer's pooled keys, the recurrent
// state) and the last step's logits that steps leaving one row leave, byte for byte, and decode on
// the same: in steps of one chunk (passes) and, with prompt spans, of two chunks (spans).
int check_kv_only(const Model& model, DeviceContext& device, ExecutorOptions options,
                  const char* label) {
    options.sequences = 1;
    Executor executor(model, device, options);
    const std::uint32_t c   = options.prefill_chunk;
    const std::size_t total = 3 * std::size_t(c) + c / 3;
    std::string text        = "<|im_start|>system\nThe readings below come from one building.\n";
    for (std::size_t i = 0; i < total / 8 + 16; ++i) {
        text += "Reading " + std::to_string(i) + ": room " + std::to_string((i * 5) % 23) +
                " stood at " + std::to_string((i * 29) % 41) + " degrees.\n";
    }
    const auto ids = model.resources().tokenizer->encode(text, {.parse_added_tokens = true});
    if (ids.size() < total) { throw std::runtime_error("K/V-only steps: short fixture"); }
    const std::vector<std::int32_t> prompt(ids.begin(), ids.begin() + std::ptrdiff_t(total));
    constexpr int kSteps           = 8;
    constexpr std::size_t kPage    = 7'000'003;
    const std::size_t vocab        = model.config().vocab_size;
    const std::size_t domain       = model.resources().public_token_count;
    std::vector<std::size_t> steps = {c};
    if (executor.packs_prompts()) { steps.push_back(2 * std::size_t(c)); }
    int failures = 0;
    for (const std::size_t step : steps) {
        // [0]: the steps before the last leave no logits; [1]: one row each. An image's last KV
        // page carries the positions after the prompt, which the previous run's decode wrote: the
        // first run only puts the same decode there before each compared one.
        std::array<std::vector<__nv_bfloat16>, 2> logits;
        std::array<std::vector<std::byte>, 2> state;
        std::array<std::vector<int>, 2> tokens;
        for (const std::uint32_t rows : {1U, 0U, 1U}) {
            executor.reset(0);
            for (std::size_t at = 0; at < prompt.size(); at += step) {
                const std::size_t n = std::min(step, prompt.size() - at);
                executor.forward(0, std::span(prompt).subspan(at, n),
                                 at + n < prompt.size() ? rows : 1U);
            }
            logits[rows].resize(vocab);
            read_logits(executor, logits[rows]);
            const std::size_t count =
                (executor.image_bytes(executor.position(0)) + kPage - 1) / kPage;
            state[rows].assign(count * kPage, std::byte{0});
            std::vector<std::byte*> pages(count);
            for (std::size_t i = 0; i < count; ++i) { pages[i] = state[rows].data() + i * kPage; }
            executor.save_image(0, nullptr, pages, kPage);
            std::vector<__nv_bfloat16> scratch(vocab);
            tokens[rows] =
                decode_alone(executor, model, 0, argmax(logits[rows], domain), kSteps, scratch);
        }
        const bool same_logits = std::memcmp(logits[0].data(), logits[1].data(), vocab * 2) == 0;
        const bool pass        = same_logits && state[0] == state[1] && tokens[0] == tokens[1];
        std::cout << (pass ? "OK   " : "FAIL ") << "K/V-only steps (" << label << "), " << step
                  << "-token steps over " << prompt.size() << " tokens: logits "
                  << (same_logits ? "equal" : "differ" + difference(logits[0], logits[1]))
                  << ", state " << (state[0] == state[1] ? "equal" : "differs") << ", decode "
                  << (tokens[0] == tokens[1] ? "equal" : "differs") << '\n';
        failures += pass ? 0 : 1;
    }
    return failures;
}

// Greedy tokens of one speculative round per step for `sequences` (prefilled, their first tokens
// in `rows`), until each row holds `steps` tokens: the drafter (the MTP block or DFlash2) drafts
// from each row's last token, the target verifies the anchor and the drafts, the drafts up to the
// first that differs from the verification's argmax are accepted with the argmax after them, and
// the commit keeps the tokens fed up to there. Counts the drafts proposed and accepted.
// With `wrong`, one draft of each round (a different one each round) is replaced by another
// token, so rounds keep every number of tokens from one to all. With `packed`, sequence j
// verifies (round + j) % (k + 1) of its drafts in round `round`, the rows packed at their own
// widths as the Engine packs a batch: every width from the anchor alone to all k drafts, and
// different widths within a round. Runs at most `rounds` rounds.
void decode_speculative(Executor& executor, const Model& model,
                        std::span<const std::uint32_t> sequences,
                        std::vector<std::vector<int>>& rows, int steps, std::uint64_t& drafted,
                        std::uint64_t& accepted, bool wrong = false, bool packed = false,
                        std::size_t rounds = SIZE_MAX) {
    const std::size_t k      = executor.draft_tokens();
    const std::size_t w      = k + 1;
    const std::size_t b      = sequences.size();
    const std::size_t vocab  = model.config().vocab_size;
    const std::size_t domain = model.resources().public_token_count;
    std::vector<__nv_bfloat16> logits(vocab * w * b);
    for (std::size_t round = 0; round < rounds; ++round) {
        std::vector<std::uint32_t> live;
        std::vector<std::size_t> index;
        for (std::size_t j = 0; j < b; ++j) {
            if (int(rows[j].size()) < steps) {
                live.push_back(sequences[j]);
                index.push_back(j);
            }
        }
        if (live.empty()) { return; }
        std::vector<std::int32_t> anchors, proposed(live.size() * k), tokens;
        for (const std::size_t j : index) { anchors.push_back(rows[j].back()); }
        executor.draft(live, anchors, proposed);
        if (wrong && round % (k + 1) < k) {
            for (std::size_t r = 0; r < live.size(); ++r) {
                auto& draft = proposed[r * k + round % (k + 1)];
                draft       = (draft + 1) % static_cast<std::int32_t>(domain);
            }
        }
        std::vector<std::uint32_t> widths;
        for (std::size_t r = 0; r < live.size(); ++r) {
            const std::size_t own = packed ? (round + index[r]) % (k + 1) : k;
            widths.push_back(std::uint32_t(own + 1));
            tokens.push_back(anchors[r]);
            tokens.insert(tokens.end(), proposed.begin() + std::ptrdiff_t(r * k),
                          proposed.begin() + std::ptrdiff_t(r * k + own));
        }
        executor.verify(live, tokens, widths);
        const std::size_t columns = tokens.size();
        if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
            cudaMemcpy(logits.data(), executor.logits(std::uint32_t(columns)).data,
                       columns * vocab * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("reading the verification logits failed");
        }
        std::vector<std::uint32_t> kept;
        std::size_t start = 0;
        for (std::size_t r = 0; r < live.size(); ++r) {
            const std::size_t own = widths[r] - 1;
            auto& row             = rows[index[r]];
            std::size_t col       = 0;
            for (;; ++col) {
                const std::vector<__nv_bfloat16> column(
                    logits.begin() + std::ptrdiff_t((start + col) * vocab),
                    logits.begin() + std::ptrdiff_t((start + col + 1) * vocab));
                const int target = argmax(column, domain);
                row.push_back(target);
                if (col == own || target != proposed[r * k + col] || int(row.size()) >= steps) {
                    break;
                }
            }
            drafted += own;
            accepted += col < own ? col : own;
            kept.push_back(std::uint32_t(col + 1));
            start += widths[r];
        }
        executor.commit(live, kept);
    }
}

// One pass of several sequences that take several tokens each: a verification and a decode step
// leave in every column the logits a decode step of that token alone leaves. Where the executor
// keeps a decode step's bits in no more than a decode call's columns, differences are reported
// only.
int check_joint_columns(const Model& model, DeviceContext& device, ExecutorOptions options,
                        const std::vector<Prompt>& prompts, std::uint32_t rows) {
    options.sequences     = rows;
    options.lookup_tokens = std::max(options.lookup_tokens, 7U);
    options.widen_lookup  = true;
    if (rows > 8) {
        // A card of 24 GB holds twelve states only with short contexts and their snapshots aside.
        options.host_snapshots = true;
        options.max_context    = 1024;
    }
    Executor executor(model, device, options);
    if (executor.speculative_rows() < rows) { return 0; }
    const bool exact = executor.exact_columns() > 8;
    std::vector<std::uint32_t> batch(rows);
    std::iota(batch.begin(), batch.end(), 0U);
    std::vector<std::uint32_t> verified, kept, decoded;
    if (rows == 4) {
        verified = exact ? std::vector<std::uint32_t>{16, 1, 32, 15}
                         : std::vector<std::uint32_t>{3, 1, 2, 2};
        kept     = exact ? std::vector<std::uint32_t>{9, 1, 32, 4}
                         : std::vector<std::uint32_t>{2, 1, 2, 1};
        decoded =
            exact ? std::vector<std::uint32_t>{5, 1, 8, 3} : std::vector<std::uint32_t>{1, 3, 1, 2};
    } else {
        // Two or three tokens a row, within 32 columns at twelve rows.
        for (const std::uint32_t s : batch) {
            verified.push_back(2 + (s % 4 == 3));
            kept.push_back(1 + s % 2);
            decoded.push_back(1 + (s % 3 == 0));
        }
    }
    const auto vocabulary = static_cast<std::size_t>(model.config().vocab_size);
    // Each sequence alone, a token a step: what it feeds and the logits after every token.
    std::vector<SequenceSnapshot> start(rows);
    std::vector<std::vector<int>> fed(rows);
    std::vector<std::vector<std::vector<__nv_bfloat16>>> alone(rows);
    for (const std::uint32_t s : batch) {
        executor.reset(s);
        std::vector<__nv_bfloat16> logits(vocabulary);
        // The last prompt is the long one.
        int token = prefill(
            executor, model, s,
            prompts[rows == 4 && s == 2 ? prompts.size() - 1 : s % (prompts.size() - 1)].text,
            logits);
        executor.snapshot(s, start[s]);
        for (std::uint32_t i = 0; i < kept[s] + decoded[s] + 2 || i < verified[s]; ++i) {
            fed[s].push_back(token);
            executor.decode(std::span(&s, 1), std::span<const int>(&token, 1));
            read_logits(executor, logits);
            alone[s].push_back(logits);
            token = argmax(logits, model.resources().public_token_count);
        }
        executor.restore(s, start[s]);
    }
    std::vector<std::uint32_t> at(rows, 0);
    const auto compare = [&](const std::vector<std::uint32_t>& widths, const char* what,
                             bool passes_shown = true) {
        std::vector<__nv_bfloat16> logits;
        const auto total =
            static_cast<std::uint32_t>(std::accumulate(widths.begin(), widths.end(), 0U));
        const ninfer::Tensor all = executor.logits(total);
        const auto physical      = static_cast<std::size_t>(all.ne[0]);
        logits.resize(physical * total);
        if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
            cudaMemcpy(logits.data(), all.data, logits.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("reading the logits failed");
        }
        std::size_t column = 0, differ = 0;
        for (std::uint32_t s = 0; s < rows; ++s) {
            for (std::uint32_t i = 0; i < widths[s]; ++i, ++column) {
                differ += std::memcmp(logits.data() + column * physical, alone[s][at[s] + i].data(),
                                      vocabulary * sizeof(__nv_bfloat16)) != 0;
            }
        }
        const bool same = differ == 0;
        if (same && !passes_shown) { return 0; }
        std::cout << (same    ? "OK   "
                      : exact ? "FAIL "
                              : "DIFF ")
                  << what << " of " << total << " columns of " << rows
                  << " sequences versus their steps alone: " << differ << " columns differ\n";
        return same || !exact ? 0 : 1;
    };
    const auto tokens = [&](const std::vector<std::uint32_t>& widths) {
        std::vector<int> out;
        for (std::uint32_t s = 0; s < rows; ++s) {
            out.insert(out.end(), fed[s].begin() + at[s], fed[s].begin() + at[s] + widths[s]);
        }
        return out;
    };
    const auto advance = [&](const std::vector<std::uint32_t>& widths) {
        for (std::uint32_t s = 0; s < rows; ++s) { at[s] += widths[s]; }
    };
    int failures = 0;
    executor.verify(batch, tokens(verified), verified, true);
    failures += compare(verified, "a verification");
    executor.commit(batch, kept);
    advance(kept);
    executor.decode(batch, tokens(decoded), decoded);
    failures += compare(decoded, "a decode step");
    advance(decoded);
    const std::vector<std::uint32_t> one(rows, 1);
    executor.decode(batch, tokens(one));
    failures += compare(one, "the decode step after them");
    if (rows == 4) {
        // A run of one sequence, as a request whose reasoning closes feeds it, alone and beside
        // the rounds of the others, and the steps after it.
        const std::uint32_t long_run = 2, count = exact ? 24 : 3, beside = exact ? 3 : 1;
        const auto restart = [&] {
            for (const std::uint32_t s : batch) { executor.restore(s, start[s]); }
            std::fill(at.begin(), at.end(), 0U);
        };
        const auto steps = [&](const char* what) {
            const std::uint32_t from = at[long_run];
            int differ               = 0;
            for (; differ == 0 && at[long_run] < fed[long_run].size(); ++at[long_run]) {
                executor.decode(std::span(&long_run, 1),
                                std::span(&fed[long_run][at[long_run]], 1));
                differ = compare({0, 0, 1, 0}, what, false);
            }
            std::cout << "     " << at[long_run] - from << " steps " << what << '\n';
            failures += differ;
        };
        restart();
        executor.decode(std::span(&long_run, 1), std::span(fed[long_run]).first(count),
                        std::span(&count, 1));
        failures += compare({0, 0, count, 0}, "a run of one sequence");
        at[long_run] += count;
        steps("after the run");
        restart();
        const std::vector<std::uint32_t> joint{beside, 1, count, beside};
        executor.verify(batch, tokens(joint), joint, true);
        failures += compare(joint, "a run beside the others' drafts");
        executor.commit(batch, joint);
        advance(joint);
        steps("after that run");
    }
    return failures;
}

// Check expected facts, fixed-profile repeats and snapshot continuation. Report plain/MTP and
// batch-composition differences without treating another arithmetic profile as an exact oracle.
int check_speculative(const Model& model, DeviceContext& device, ExecutorOptions options,
                      const std::vector<Prompt>& prompts,
                      const std::vector<std::vector<int>>& plain) {
    options.sequences = 2;
    Executor executor(model, device, options);
    std::vector<__nv_bfloat16> logits(model.config().vocab_size);
    int failures          = 0;
    std::uint64_t drafted = 0, accepted = 0;
    double elapsed = 0;
    std::size_t tokens = 0;
    std::vector<std::vector<int>> speculative;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const auto prompt_start = Clock::now();
        executor.reset(0);
        std::vector<std::vector<int>> rows{{prefill(executor, model, 0, prompts[i].text, logits)}};
        const std::uint32_t sequence = 0;
        std::uint64_t prompt_drafted = 0, prompt_accepted = 0;
        decode_speculative(executor, model, std::span(&sequence, 1), rows, int(plain[i].size()),
                           prompt_drafted, prompt_accepted);
        elapsed += seconds(prompt_start, Clock::now());
        drafted += prompt_drafted;
        accepted += prompt_accepted;
        tokens += rows[0].size();
        const bool same = rows[0] == plain[i];
        std::cout << (same ? "SAME " : "DIFF ") << "speculative versus plain, prompt " << i << " ("
                  << prompt_accepted << " of " << prompt_drafted << " drafts accepted): \""
                  << text_of(*model.resources().tokenizer, rows[0]) << "\"\n";
        const bool fact = text_of(*model.resources().tokenizer, rows[0]).find(prompts[i].expect) !=
                          std::string::npos;
        speculative.push_back(rows[0]);
        executor.reset(0);
        std::vector<std::vector<int>> repeated{
            {prefill(executor, model, 0, prompts[i].text, logits)}};
        std::uint64_t ignored = 0, kept = 0;
        decode_speculative(executor, model, std::span(&sequence, 1), repeated, int(plain[i].size()),
                           ignored, kept);
        const bool repeat = repeated[0] == rows[0];
        std::cout << ((repeat && fact) ? "OK   " : "FAIL ")
                  << "speculative repeat and expected fact, prompt " << i << '\n';
        failures += repeat && fact ? 0 : 1;
    }
    std::cout << "     " << executor.draft_tokens() << " drafts a round: "
              << double(accepted) / double(std::max<std::uint64_t>(drafted, 1))
              << " of the drafts accepted, " << tokens / elapsed
              << " tok/s over the prompts (prefill included)\n";
    // Replay the same forced-wrong schedule exactly; restore the normal schedule after that detour.
    {
        std::uint64_t ignored = 0, kept = 0;
        executor.reset(0);
        const int first = prefill(executor, model, 0, prompts[0].text, logits);
        SequenceSnapshot snapshot;
        executor.snapshot(0, snapshot);
        const std::uint32_t sequence = 0;
        std::vector<std::vector<int>> wrong{{first}};
        decode_speculative(executor, model, std::span(&sequence, 1), wrong, int(plain[0].size()),
                           ignored, kept, true);
        std::cout << (wrong[0] == plain[0] ? "SAME " : "DIFF ")
                  << "forced-wrong drafts versus plain\n";
        executor.restore(0, snapshot);
        std::vector<std::vector<int>> wrong_repeat{{first}};
        decode_speculative(executor, model, std::span(&sequence, 1), wrong_repeat,
                           int(plain[0].size()), ignored, kept, true);
        const bool same = wrong_repeat[0] == wrong[0] &&
            text_of(*model.resources().tokenizer, wrong[0]).find(prompts[0].expect) != std::string::npos;
        std::cout << (same ? "OK   " : "FAIL ") << "forced-wrong repeat and expected fact\n";
        failures += same ? 0 : 1;
        executor.restore(0, snapshot);
        std::vector<std::vector<int>> restored{{first}};
        decode_speculative(executor, model, std::span(&sequence, 1), restored, int(plain[0].size()),
                           ignored, kept);
        const bool again = restored[0] == speculative[0];
        std::cout << (again ? "OK   " : "FAIL ") << "speculative decode from a snapshot\n";
        failures += again ? 0 : 1;
    }
    std::vector<std::vector<int>> rows;
    for (std::uint32_t s = 0; s < 2; ++s) {
        executor.reset(s);
        rows.push_back({prefill(executor, model, s, prompts[s].text, logits)});
    }
    const std::vector<std::uint32_t> both{0, 1};
    std::array<SequenceSnapshot, 2> snapshots;
    executor.snapshot(0, snapshots[0]);
    executor.snapshot(1, snapshots[1]);
    const auto prompted = rows;
    auto repeated       = rows;
    const int steps     = int(std::max(plain[0].size(), plain[1].size()));
    decode_speculative(executor, model, both, rows, steps, drafted, accepted);
    executor.restore(0, snapshots[0]);
    executor.restore(1, snapshots[1]);
    std::uint64_t ignored = 0, kept = 0;
    decode_speculative(executor, model, both, repeated, steps, ignored, kept);
    for (std::uint32_t s = 0; s < 2; ++s) {
        const bool repeat = rows[s] == repeated[s];
        rows[s].resize(std::min(rows[s].size(), plain[s].size()));
        const bool same = rows[s] == plain[s];
        std::cout << (same ? "SAME " : "DIFF ") << "batched speculative versus plain, sequence "
                  << s << "\n";
        const bool fact = text_of(*model.resources().tokenizer, rows[s]).find(prompts[s].expect) !=
                          std::string::npos;
        std::cout << ((repeat && fact) ? "OK   " : "FAIL ")
                  << "batched speculative repeat and expected fact " << s << '\n';
        failures += repeat && fact ? 0 : 1;
    }
    // The same rows packed at their own widths, as the Engine verifies a batch.
    std::array<std::vector<std::vector<int>>, 2> packed;
    for (auto& run : packed) {
        executor.restore(0, snapshots[0]);
        executor.restore(1, snapshots[1]);
        run = prompted;
        decode_speculative(executor, model, both, run, steps, ignored, kept, false, true);
    }
    for (std::uint32_t s = 0; s < 2; ++s) {
        const bool repeat = packed[0][s] == packed[1][s];
        auto& answer      = packed[0][s];
        answer.resize(std::min(answer.size(), plain[s].size()));
        std::cout << (answer == plain[s] ? "SAME " : "DIFF ")
                  << "packed speculative versus plain, sequence " << s << "\n";
        const bool fact = text_of(*model.resources().tokenizer, answer).find(prompts[s].expect) !=
                          std::string::npos;
        std::cout << ((repeat && fact) ? "OK   " : "FAIL ")
                  << "packed speculative repeat and expected fact " << s << '\n';
        failures += repeat && fact ? 0 : 1;
    }
    // Rounds of sequences 0 and 1 in turn, each alone: the drafts' and verifications' graphs move
    // between them every round, and each must decode its prompt as sequence 0 did alone.
    std::vector<std::vector<int>> turns;
    for (std::uint32_t s = 0; s < 2; ++s) {
        executor.reset(s);
        turns.push_back({prefill(executor, model, s, prompts[s].text, logits)});
    }
    for (bool more = true; more;) {
        more = false;
        for (std::uint32_t s = 0; s < 2; ++s) {
            std::vector<std::vector<int>> row{turns[s]};
            decode_speculative(executor, model, std::span(&s, 1), row, int(plain[s].size()),
                               ignored, kept, false, false, 1);
            turns[s] = std::move(row[0]);
            more     = more || turns[s].size() < plain[s].size();
        }
    }
    for (std::uint32_t s = 0; s < 2; ++s) {
        const bool same = turns[s] == speculative[s];
        std::cout << (same ? "OK   " : "FAIL ") << "speculative rounds in turn decode as alone, "
                  << "sequence " << s << '\n';
        failures += same ? 0 : 1;
    }
    // Plain steps of both sequences at once, as the Engine runs requests that cannot draft (near
    // the end of the context or of a budget): each MTP block advances by its catch-up alone, and
    // the rounds after them draft from the state it left, their drafts surviving at least half as
    // often as after the prompts above. Both sequences take the prompt with the longest answer, so
    // that rounds follow the steps.
    {
        constexpr int kPlainSteps = 6;
        const auto longest        = static_cast<std::size_t>(
            std::max_element(plain.begin(), plain.end(),
                             [](const auto& a, const auto& b) { return a.size() < b.size(); }) -
            plain.begin());
        std::vector<std::vector<int>> resumed;
        for (std::uint32_t s = 0; s < 2; ++s) {
            executor.reset(s);
            resumed.push_back({prefill(executor, model, s, prompts[longest].text, logits)});
        }
        const std::size_t domain = model.resources().public_token_count;
        std::vector<__nv_bfloat16> pair(logits.size() * 2);
        for (int step = 0; step < kPlainSteps; ++step) {
            const std::array<std::int32_t, 2> next{resumed[0].back(), resumed[1].back()};
            executor.decode(both, next);
            if (cudaStreamSynchronize(executor.head_stream()) != cudaSuccess ||
                cudaMemcpy(pair.data(), executor.logits(2).data, pair.size() * 2,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                throw std::runtime_error("reading the batch logits failed");
            }
            for (std::size_t s = 0; s < 2; ++s) {
                const std::vector<__nv_bfloat16> column(
                    pair.begin() + std::ptrdiff_t(s * logits.size()),
                    pair.begin() + std::ptrdiff_t((s + 1) * logits.size()));
                resumed[s].push_back(argmax(column, domain));
            }
        }
        std::uint64_t later_drafted = 0, later_accepted = 0;
        decode_speculative(executor, model, both, resumed, int(plain[longest].size()),
                           later_drafted, later_accepted);
        const double before = double(accepted) / double(std::max<std::uint64_t>(drafted, 1));
        const double after =
            double(later_accepted) / double(std::max<std::uint64_t>(later_drafted, 1));
        bool facts = true;
        for (std::uint32_t s = 0; s < 2; ++s) {
            facts = facts && text_of(*model.resources().tokenizer, resumed[s]).find(
                                 prompts[longest].expect) != std::string::npos;
        }
        const bool kept_up = later_drafted > 0 && after >= 0.5 * before;
        std::cout << (kept_up && facts ? "OK   " : "FAIL ") << "drafts after " << kPlainSteps
                  << " plain steps of both sequences: " << later_accepted << " of "
                  << later_drafted << " accepted (" << after << ", " << before
                  << " after the prompts), expected facts\n";
        failures += kept_up && facts ? 0 : 1;
    }
    return failures;
}

// The context cache's images: a sequence's live state and the state at an earlier snapshot, saved
// to host memory and loaded into another sequence, must continue as the original did (greedy
// tokens identical to the plain decode), the snapshot's after the original moved on.
int check_images(const Model& model, DeviceContext& device, ExecutorOptions options,
                 const std::vector<Prompt>& prompts, const std::vector<std::vector<int>>& plain) {
    options.sequences = 2;
    Executor executor(model, device, options);
    std::vector<__nv_bfloat16> logits(model.config().vocab_size);
    int failures = 0;
    executor.reset(0);
    const int first = prefill(executor, model, 0, prompts[0].text, logits);
    SequenceSnapshot snapshot;
    executor.snapshot(0, snapshot);
    const std::uint32_t position = executor.position(0);
    // Pages of an odd size, in reverse order in memory, so copies split inside regions and
    // consecutive slices of an image are not consecutive in memory.
    constexpr std::size_t kPage = 5'000'011;
    const std::size_t count     = (executor.image_bytes(position) + kPage - 1) / kPage;
    std::vector<std::byte> live_bytes(count * kPage), snapshot_bytes(count * kPage);
    const auto pages_of = [&](std::vector<std::byte>& bytes) {
        std::vector<std::byte*> pages(count);
        for (std::size_t i = 0; i < count; ++i) { pages[i] = bytes.data() + (count - 1 - i) * kPage; }
        return pages;
    };
    const std::vector<std::byte*> live_pages = pages_of(live_bytes);
    const std::vector<std::byte*> snapshot_pages = pages_of(snapshot_bytes);
    const SequenceImage live = executor.save_image(0, nullptr, live_pages, kPage);
    // The original moves on; the snapshot's positions stay as they were.
    (void)decode_alone(executor, model, 0, first, 8, logits);
    const SequenceImage earlier = executor.save_image(0, &snapshot, snapshot_pages, kPage);
    const auto decoded = [&](const SequenceImage& image, const std::vector<std::byte*>& pages) {
        executor.reset(1);
        executor.load_image(1, image, pages, kPage);
        return decode_alone(executor, model, 1, first, int(plain[0].size()), logits);
    };
    for (const auto& [label, tokens] : {std::pair{"live", decoded(live, live_pages)},
                                        std::pair{"snapshot", decoded(earlier, snapshot_pages)}}) {
        const bool same = tokens == plain[0];
        std::cout << (same ? "OK   " : "FAIL ") << "sequence image (" << label
                  << ") continues as the original\n";
        failures += same ? 0 : 1;
    }
    std::cout << "     an image of " << position << " positions is "
              << double(executor.image_bytes(position)) / 1e6 << " MB\n";
    return failures;
}

// Full-vocabulary numerical evidence with teacher-forced inputs. Fixed-mode repetition is
// checked here; a separate comparison evaluates resident versus hybrid on identical records.
int record_logits(const Model& model, DeviceContext& device, ExecutorOptions options,
                  const std::filesystem::path& report_path, const std::string& residency) {
    options.max_context = 4096;
    options.sequences = 1;
    options.draft_tokens = 0;
    if (const char* share = std::getenv("NINFER_QWEN4_EXP_DMA_SHARE")) {
        options.hybrid_experts.dma_share = std::stof(share);
    }
    if (residency == "host") { options.hybrid_experts.cpu_threads = 8; }
    const auto domain = model.resources().public_token_count;
    const auto vocab = model.config().vocab_size;
    const auto seed = model.resources().tokenizer->encode(
        "The river reaches the old mill. Calculate 17 * 23. "
        "def square(x): return x * x\nВ библиотеке хранятся карты. 北京是中国的首都。\n");
    if (seed.empty()) { throw std::runtime_error("empty numerical fixture tokens"); }
    const auto payload_path = std::filesystem::path(report_path.string() + ".bf16");
    std::ofstream payload(payload_path, std::ios::binary);
    payload.exceptions(std::ios::badbit | std::ios::failbit);
    nlohmann::json report{{"vocab", vocab}, {"domain", domain}, {"dtype", "bf16-le"},
        {"residency", residency}, {"devices", device_list()},
        {"dma_share", options.hybrid_experts.dma_share ? nlohmann::json(*options.hybrid_experts.dma_share)
                                                       : nlohmann::json("auto")},
        {"prefill_chunk", options.prefill_chunk},
        {"kv", "bf16"}, {"prefixes", nlohmann::json::array()}, {"records", nlohmann::json::array()}};
    Executor executor(model, device, options);
    std::vector<__nv_bfloat16> logits(vocab);
    std::size_t offset = 0;
    for (const int prefix : {128, 2112}) {
        std::vector<std::int32_t> ids(prefix + 15);
        for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = seed[i % seed.size()]; }
        report["prefixes"].push_back({{"prefix", prefix}, {"tokens", ids}});
        std::vector<std::vector<__nv_bfloat16>> expected;
        for (int repeat = 0; repeat < 2; ++repeat) {
            executor.reset(0);
            for (std::size_t at = 0; at < std::size_t(prefix); at += options.prefill_chunk) {
                executor.forward(0, std::span(ids).subspan(at,
                    std::min<std::size_t>(options.prefill_chunk, prefix - at)), 1);
            }
            for (int step = 0; step < 16; ++step) {
                if (step) { executor.forward(0, std::span(ids).subspan(prefix + step - 1, 1), 1); }
                read_logits(executor, logits);
                for (std::size_t i = 0; i < domain; ++i) {
                    if (!std::isfinite(__bfloat162float(logits[i]))) {
                        throw std::runtime_error("non-finite numerical fixture logits");
                    }
                }
                if (repeat == 0) {
                    expected.push_back(logits);
                    payload.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 2);
                    report["records"].push_back({{"prefix", prefix}, {"step", step}, {"offset", offset}});
                    offset += logits.size() * 2;
                } else if (std::memcmp(logits.data(), expected[step].data(), logits.size() * 2) != 0) {
                    throw std::runtime_error("fixed numerical fixture mode did not repeat");
                }
            }
        }
    }
    payload.close();
    report["payload"] = payload_path.filename().string();
    report["fixed_mode_repeats"] = true;
    std::ofstream out(report_path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << report.dump(2) << '\n';
    std::cout << "LOGITS_REPORT_READY records=" << report["records"].size()
              << " public_vocab=" << domain << " bytes=" << offset << '\n';
    return 0;
}

int run(const char* artifact_path) {
    const auto start   = Clock::now();
    const auto devices = device_list();
    DeviceContext device{std::span<const int>(devices)};
    // The card's measured routes, as the Engine installs them: some widths change kernels by them.
    runtime::install_device_route_profile_for(EngineOptions{}, device);
    const artifact::Reader reader(artifact_path);
    LoadOptions load;
    load.artifact       = artifact_path;
    load.ranks          = devices.size();
    const char* experts = std::getenv("NINFER_QWEN4_EXP_EXPERTS");
    const std::string residency = experts != nullptr ? experts : "device";
    load.experts = residency == "host"   ? ExpertResidency::Host
                   : residency == "disk" ? ExpertResidency::Disk
                                         : ExpertResidency::Device;
    const char* drafts_env      = std::getenv("NINFER_QWEN4_EXP_DRAFTS");
    const std::uint32_t drafts =
        drafts_env != nullptr ? static_cast<std::uint32_t>(std::stoul(drafts_env)) : 3;
    load.mtp   = drafts > 0 && reader.directory().components.contains("mtp");
    const char* dflash2_env = std::getenv("NINFER_QWEN4_EXP_DFLASH2_DRAFTS");
    const std::uint32_t dflash2_drafts =
        dflash2_env != nullptr ? static_cast<std::uint32_t>(std::stoul(dflash2_env)) : 7;
    load.dflash2 = dflash2_drafts > 0 && reader.directory().components.contains("dflash2");
    const char* ada_env = std::getenv("NINFER_QWEN4_EXP_ADA_FP8");
    load.ada_fp8 = ada_env != nullptr && ada_env[0] != '\0';
    std::cout << (load.ada_fp8 ? "FP8 A8 routes admitted on sm_89 ranks (--ada-fp8)"
                               : "FP8 A8 permissions demote to A16 (no --ada-fp8)")
              << '\n';
    auto model = load_model(reader, load, device);
    device.synchronize();
    const auto loaded = Clock::now();
    std::cout << "loaded in " << seconds(start, loaded) << " s: stages";
    for (std::size_t s = 0; s < model->stages().stages(); ++s) {
        std::cout << ' ' << model->stages().stage_layers(s);
    }
    std::cout << ", read " << model->storage_stats().read_bytes / 1e9 << " GB, pinned "
              << model->storage_stats().pinned_bytes / 1e9 << " GB\n";

    ExecutorOptions options;
    options.max_context   = 8192;
    options.kv_cache      = test::kv_from_env();
    const char* chunk     = std::getenv("NINFER_QWEN4_EXP_PREFILL_CHUNK");
    options.prefill_chunk = chunk != nullptr ? static_cast<std::uint32_t>(std::stoul(chunk)) : 512;
    if (const char* cache = std::getenv("NINFER_QWEN4_EXP_EXPERT_CACHE_MIB")) {
        options.expert_cache_bytes = std::uint64_t(std::stoull(cache)) << 20;
    }
    const char* table     = std::getenv("NINFER_QWEN4_EXP_NGRAM_TABLE");
    // A dense model or slice without PLE layers reads no table.
    if (!model->config().ple_layers.empty()) {
        options.ngram = ngram_table_source(reader, artifact_path, model->config(),
                                           table != nullptr ? table : "");
    }
    const std::string rows_from  = env_or("NINFER_QWEN4_EXP_NGRAM_RESIDENCY", "disk");
    const std::string rows_io    = env_or("NINFER_QWEN4_EXP_NGRAM_IO", "buffered");
    options.ngram_read.residency = rows_from == "ram"       ? NgramResidency::Ram
                                   : rows_from == "ram-hot" ? NgramResidency::RamHot
                                                            : NgramResidency::Disk;
    options.ngram_read.io        = rows_io == "direct" ? NgramIo::Direct
                                   : rows_io == "mmap" ? NgramIo::Mapped
                                                       : NgramIo::Buffered;
    if (options.ngram_read.residency == NgramResidency::RamHot) {
        const auto profile = read_ngram_profile(env_or("NINFER_QWEN4_EXP_NGRAM_PROFILE", ""));
        options.ngram_read.hot_rows     = profile.rows;
        options.ngram_read.budget_bytes = std::uint64_t{4} << 30U;
    }
    if (options.ngram) {
        std::cout << "n-gram table: " << options.ngram->layout.rows << " rows of "
                  << options.ngram->layout.row_bytes << " bytes in "
                  << options.ngram->layout.segments.size() << " file segment(s) of "
                  << options.ngram->layout.segments.front().path.filename().string() << "\n";
    } else {
        std::cout << "n-gram table: none (no PLE layers)\n";
    }
    if (const char* output = std::getenv("NINFER_QWEN4_EXP_LOGITS_REPORT")) {
        return record_logits(*model, device, options, output, residency);
    }
    std::vector<Prompt> prompts = {
        {"<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "Paris"},
        {"<|im_start|>user\nWhat is 17 multiplied by 23? Reply with just the number.<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "391"},
        {"<|im_start|>user\nDescribe the water cycle in three sentences.<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "", 96},
    };
    // A fact deep inside a long context: several prefill chunks and the indexer's sparse
    // selection (past 2,051 positions) must still find it.
    std::string haystack;
    const char* filler[] = {
        "The river bends twice before it reaches the old mill, where the water slows. ",
        "Farmers in the valley rotate barley and clover to keep the soil rich. ",
        "A lighthouse keeper logs the passing ships and the weather every hour. ",
        "The library catalog lists maps, letters and ledgers from three centuries. ",
    };
    for (int i = 0; i < 300; ++i) {
        haystack += filler[i % 4];
        if (i == 97) { haystack += "Remember this: the vault combination is 4771. "; }
    }
    prompts.push_back(
        {"<|im_start|>user\n" + haystack +
             "\nWhat is the vault combination? Reply with the number only.<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "4771"});
    if (env_or("NINFER_QWEN4_EXP_FACTS", "1") == "0") {
        std::cout << "expected facts: not checked (NINFER_QWEN4_EXP_FACTS=0)\n";
        for (Prompt& prompt : prompts) { prompt.expect.clear(); }
    }
    int failures = 0;
    const auto replayed = generate(*model, device, options, prompts, failures);
    failures += check_batch_and_snapshot(*model, device, options);
    failures += check_packed_prompts(*model, device, options);
    failures += check_prompt_cut(*model, device, options, "plain");
    failures += check_kv_only(*model, device, options, "plain");
    failures += check_images(*model, device, options, prompts, replayed);
    if (load.mtp) {
        ExecutorOptions speculative = options;
        speculative.draft_tokens    = drafts;
        failures += check_prompt_cut(*model, device, speculative, "MTP");
        failures += check_kv_only(*model, device, speculative, "MTP");
        failures += check_speculative(*model, device, speculative, prompts, replayed);
        failures += check_joint_columns(*model, device, speculative, prompts, 4);
        speculative.kv_cache = KvCacheStorage::Int8Group64;
        failures += check_joint_columns(*model, device, speculative, prompts, 4);
        speculative.kv_cache = options.kv_cache;
        failures += check_joint_columns(*model, device, speculative, prompts, 12);
    } else {
        std::cout << "speculative decoding: not checked (no MTP block, or no drafts)\n";
    }
    if (load.dflash2) {
        std::cout << "DFlash2 drafts:\n";
        ExecutorOptions speculative = options;
        speculative.draft_tokens    = dflash2_drafts;
        speculative.dflash2         = true;
        failures += check_prompt_cut(*model, device, speculative, "DFlash2");
        failures += check_state_before_end(*model, device, speculative, "DFlash2");
        failures += check_kv_only(*model, device, speculative, "DFlash2");
        speculative.lookup_tokens = 15;
        failures += check_speculative(*model, device, speculative, prompts, replayed);
    } else {
        std::cout << "DFlash2 speculative decoding: not checked (no drafter, or no drafts)\n";
    }
    {
        // The Engine keeps the snapshots in pinned host memory where a device lacks their room:
        // the same snapshots, restores and drafted outputs as in device memory.
        std::cout << "snapshots in pinned host memory:\n";
        ExecutorOptions host = options;
        host.host_snapshots  = true;
        failures += check_batch_and_snapshot(*model, device, host);
        failures += check_prompt_cut(*model, device, host, "host snapshots");
        if (load.mtp) {
            host.draft_tokens = drafts;
            failures += check_prompt_cut(*model, device, host, "host snapshots, MTP");
            failures += check_speculative(*model, device, host, prompts, replayed);
        }
    }
    {
        // What the sequences share where their own state does not fit, as the Engine builds it: one
        // device pool a streamed layer, one store of the context of fewer sequences, and both. The
        // tokens are those of their own state, three sequences decoding in turn and batched, and
        // a restore.
        const auto check    = [&](ExecutorOptions shared, const char* what,
                               const std::vector<std::vector<int>>& expected) {
            std::cout << what << ":\n";
            const auto together = generate(*model, device, shared, prompts, failures);
            for (std::size_t i = 0; i < prompts.size(); ++i) {
                const bool same = together[i] == expected[i];
                std::cout << (same ? "SAME " : "FAIL ") << what << " versus own state, prompt " << i
                          << '\n';
                failures += same ? 0 : 1;
            }
            failures += check_batch_and_snapshot(*model, device, shared);
        };
        // A sealed KV cache does not stream.
        if (!kv_storage_sealed(options.kv_cache)) {
            ExecutorOptions own     = options;
            own.sequences           = 3;
            own.kv_resident         = 2048;
            const auto alone        = generate(*model, device, own, prompts, failures);
            ExecutorOptions pool    = own;
            pool.kv_resident_shared = true;
            check(pool, "streamed KV, one shared pool", alone);
            ExecutorOptions store  = own;
            store.context_capacity = own.max_context;
            check(store, "streamed KV, one shared context store", alone);
            store.kv_resident_shared = true;
            check(store, "streamed KV, one shared pool and context store", alone);
        }
        ExecutorOptions resident  = options;
        resident.sequences        = 3;
        const auto device_kv      = generate(*model, device, resident, prompts, failures);
        resident.context_capacity = resident.max_context;
        check(resident, "device KV, one shared context store", device_kv);
    }
    if (load.experts != ExpertResidency::Disk) {
        std::cout << "eager decode (no CUDA graphs):\n";
        options.cuda_graphs = false;
        const auto eager    = generate(*model, device, options, prompts, failures);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            if (eager[i] != replayed[i]) {
                const auto at = std::mismatch(eager[i].begin(), eager[i].end(), replayed[i].begin(),
                                              replayed[i].end());
                std::cout << "FAIL prompt " << i << ": graph decode diverges from eager decode at "
                          << "token " << (at.first - eager[i].begin()) << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_QWEN4_EXP_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP: NINFER_QWEN4_EXP_ARTIFACT is not set\n";
        return 77;
    }
    try {
        const int failures = run(artifact);
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " qwen4_exp generate\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
