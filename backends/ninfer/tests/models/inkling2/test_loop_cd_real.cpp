// Inkling 2's LoopCD-Logits on a real artifact (skipped without one):
//   NINFER_INKLING_ARTIFACT  an Inkling 2 .ninfer (its text component is enough)
//   NINFER_INKLING_EXPERTS   host or disk places the routed experts (device by default); prompts
//                            then run as spans of 512-token chunks
//   NINFER_INKLING_DRAFTER   dspark or dflash2 binds that drafter of the artifact, none neither;
//                            unset, its DSpark drafter if it has one, else its DFlash2 drafter
//                            (a model binds one drafter at most)
// LoopCD-Logits against the first pass reads the logits of the coda and head run from the first
// pass's core output (arXiv:2610.02185, Eq. 3): by definition the logits of the model with one
// pass of its core. The oracle of the reference is therefore the executor of the artifact's config
// with num_passes 1, whose 24 visits are the prelude, the core once and the coda, each with keys,
// values and histories of its own, from the states the reference coda starts from. For every call
// (two prompt chunks or spans, a decode step, a verification and its commit, a decode step after
// it, branches, a shared prompt pass of two sequences and a decode step of both), the executor's
// logits must be, bit for bit, ops::loop_cd_logits over the model's (the executor without LoopCD)
// and the one-pass model's, fixed (omega 0.5) and adaptive (omega 1.0); with omega 0 the model's;
// without CUDA Graphs and with a drafter what they are with graphs and without one; and a sequence
// loaded from an image decodes as the sequence it came from.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/inkling2/executor.h"
#include "models/inkling2/model.h"
#include "ninfer/ops/loop.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
namespace ink = ninfer::models::inkling2;

int failures = 0;
// Host or disk experts: each executor's device cache, and the prompt chunk that makes the
// prompts spans.
std::optional<std::uint64_t> expert_cache;
std::uint32_t prefill_chunk = 2048;

void expect(bool ok, const std::string& what) {
    std::cout << (ok ? "ok   " : "FAIL ") << what << '\n';
    if (!ok) { ++failures; }
}

using Logits = std::vector<std::uint16_t>; // BF16 words, column-major [vocab][columns]

Logits logits(ink::Executor& executor, std::uint32_t rows) {
    const Tensor t = executor.logits(rows);
    Logits out(std::size_t(t.ne[0]) * rows);
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, out.size() * 2, cudaMemcpyDeviceToHost));
    return out;
}

// Deterministic ordinary token ids.
std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525u + 1013904223u;
        token = std::int32_t(1000 + (state >> 8) % 60000);
    }
    return out;
}

struct Variant {
    LoopCdMode mode = LoopCdMode::Hidden;
    float omega     = 0.0F;
    bool graphs     = true;
    bool dspark = false, dflash2 = false;
};

ink::ExecutorOptions executor_options(const Variant& v) {
    ink::ExecutorOptions o;
    o.max_context        = 4096;
    o.prefill_chunk      = prefill_chunk;
    o.sequences          = 2;
    o.draft_tokens       = 3;
    o.cuda_graphs        = v.graphs;
    o.kv_cache           = KvCacheStorage::Mxfp8;
    o.loop_cd_mode       = v.mode;
    o.loop_cd_omega      = v.omega;
    o.dspark             = v.dspark;
    o.dflash2            = v.dflash2;
    o.expert_cache_bytes = expert_cache;
    return o;
}

const std::vector<std::int32_t> kFirst = tokens(1500, 1), kSecond = tokens(700, 2),
                                kMore = tokens(32, 3), kOther = tokens(20, 4);

using Call = std::function<Logits(ink::Executor&)>;
const std::vector<std::pair<std::string, Call>>& calls() {
    static const std::vector<std::pair<std::string, Call>> list{
        {"a first prompt",
         [](ink::Executor& e) {
             e.forward(0, kFirst, 4);
             return logits(e, 4);
         }},
        {"a second prompt",
         [](ink::Executor& e) {
             e.forward(0, kSecond, 4);
             return logits(e, 4);
         }},
        {"a decode step",
         [](ink::Executor& e) {
             const std::vector<std::uint32_t> s{0};
             e.decode(s, std::span(kMore).first(1));
             return logits(e, 1);
         }},
        {"a verification of four rows",
         [](ink::Executor& e) {
             const std::vector<std::uint32_t> s{0}, kept{2};
             e.verify(s, std::span(kMore).subspan(1, 4));
             auto out = logits(e, 4);
             e.commit(s, kept);
             return out;
         }},
        {"a decode step after the commit",
         [](ink::Executor& e) {
             const std::vector<std::uint32_t> s{0};
             e.decode(s, std::span(kMore).subspan(5, 1));
             return logits(e, 1);
         }},
        {"two branches",
         [](ink::Executor& e) {
             const std::vector<std::uint32_t> lengths{3, 4};
             e.forward_branches(0, std::span(kMore).subspan(6, 7), lengths);
             return logits(e, 2);
         }},
        // A DSpine or DFlash2 drafter's pass keeps one sequence's rows: the calls below need none.
        {"a shared prompt pass of two sequences",
         [](ink::Executor& e) {
             const std::vector<ink::PromptPiece> pieces{
                 {.sequence = 1, .tokens = kOther, .logits = true},
                 {.sequence = 0, .tokens = std::span(kMore).subspan(13, 6), .logits = true}};
             e.forward_pieces(pieces);
             return logits(e, 2);
         }},
        {"a decode step of both sequences",
         [](ink::Executor& e) {
             const std::vector<std::uint32_t> s{0, 1};
             const std::vector<std::int32_t> t{kMore[19], kMore[20]};
             e.decode(s, t);
             return logits(e, 2);
         }},
    };
    return list;
}
constexpr std::size_t kSpineCalls = 6;

std::vector<Logits> run(const ink::Model& model, DeviceContext& device, const Variant& v,
                        std::size_t count, std::uint64_t* kv_bytes = nullptr,
                        bool image_check = false) {
    ink::Executor e(model, device, executor_options(v));
    e.warm_up();
    e.reset(0);
    e.reset(1);
    if (kv_bytes != nullptr) { *kv_bytes = e.memory().kv_bytes; }
    std::vector<Logits> out;
    for (std::size_t i = 0; i < count; ++i) { out.push_back(calls()[i].second(e)); }
    if (image_check) {
        // A sequence loaded from sequence 0's image decodes as sequence 0.
        const std::uint32_t at  = e.position(0);
        const std::size_t bytes = e.image_bytes(at);
        std::vector<std::byte> image(bytes);
        std::byte* page = image.data();
        const std::span<std::byte* const> pages(&page, 1);
        const ink::SequenceImage saved = e.save_image(0, nullptr, pages, bytes);
        CUDA_CHECK(cudaDeviceSynchronize());
        e.reset(1);
        e.load_image(1, saved, pages, bytes);
        const std::vector<std::uint32_t> both{0, 1};
        const std::vector<std::int32_t> step{kMore[21], kMore[21]};
        e.decode(both, step);
        const Logits rows       = logits(e, 2);
        const std::size_t vocab = rows.size() / 2;
        expect(std::memcmp(rows.data(), rows.data() + vocab, vocab * 2) == 0,
               "a sequence loaded from an image (its reference coda's caches in it) decodes as "
               "the sequence it came from");
    }
    return out;
}

// ops::loop_cd_logits over the model's logits z and the reference's, every column at weight omega.
Logits combine(const Logits& z, const Logits& reference, std::uint32_t vocab, std::int32_t domain,
               float omega, bool adaptive) {
    const auto columns = std::int32_t(z.size() / vocab);
    DeviceBuffer dz(z.size() * 2), dr(reference.size() * 2), lane(4), row(4);
    dz.copy_from_host(z.data(), z.size() * 2);
    dr.copy_from_host(reference.data(), reference.size() * 2);
    lane.copy_from_host(&omega, 4);
    row.fill(0);
    DeviceBuffer scratch(std::max<std::size_t>(ops::loop_cd_logits_workspace_bytes(columns), 256));
    WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
    Tensor zt(dz.p, DType::BF16, {std::int32_t(vocab), columns});
    const Tensor rt(dr.p, DType::BF16, {std::int32_t(vocab), columns});
    const ops::LoopLaneOmega lanes{.lane_omega = Tensor(lane.p, DType::FP32, {1}),
                                   .rows       = Tensor(row.p, DType::I32, {1}),
                                   .row_width  = columns};
    ops::loop_cd_logits(zt, rt, lanes, adaptive, domain, arena, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    Logits out(z.size());
    dz.copy_to_host(out.data(), out.size() * 2);
    return out;
}

void compare(const std::vector<Logits>& got, const std::vector<Logits>& expected,
             const std::string& what) {
    for (std::size_t i = 0; i < got.size(); ++i) {
        expect(got[i] == expected[i], what + ": " + calls()[i].first);
    }
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_INKLING_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Inkling 2 LoopCD-Logits: NINFER_INKLING_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    ink::LoadOptions load{.artifact = artifact_path};
    if (const char* experts = std::getenv("NINFER_INKLING_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { load.experts = ExpertResidency::Host; }
        if (place == "disk") { load.experts = ExpertResidency::Disk; }
        if (place == "host" || place == "disk") {
            expert_cache  = std::uint64_t{512} << 20;
            prefill_chunk = 512;
        }
    }
    const char* drafter = std::getenv("NINFER_INKLING_DRAFTER");
    const std::string_view drafter_name = drafter != nullptr ? drafter : "";
    if (drafter_name == "dspark" || (drafter_name.empty() && ink::has_dspark(reader))) {
        load.dspark = true;
    } else if (drafter_name == "dflash2" || (drafter_name.empty() && ink::has_dflash2(reader))) {
        load.dflash2 = true;
    } else if (drafter_name != "none" && !drafter_name.empty()) {
        std::cerr << "NINFER_INKLING_DRAFTER takes dspark, dflash2 or none\n";
        return 2;
    }
    auto model = ink::load_model(reader, load, device);
    auto& config = const_cast<ink::TextConfig&>(model->config());
    if (config.num_passes < 2) {
        std::cout << "SKIP Inkling 2 LoopCD-Logits: the artifact runs its core once\n";
        return 77;
    }
    const std::uint32_t vocab = config.unpadded_vocab_size;
    const auto domain = std::int32_t(std::min<std::uint64_t>(vocab, model->resources().public_token_count));
    const std::size_t all = calls().size();

    std::uint64_t base_kv = 0, cd_kv = 0;
    const std::vector<Logits> z = run(*model, device, Variant{}, all, &base_kv);
    // The one-pass model: the artifact's config with its core run once, while its executor lives.
    std::vector<Logits> z1;
    {
        const std::uint32_t passes = config.num_passes;
        config.num_passes          = 1;
        z1                         = run(*model, device, Variant{}, all);
        config.num_passes          = passes;
    }

    expect(run(*model, device, {.mode = LoopCdMode::Logits, .omega = 0.0F}, all) == z,
           "LoopCD-Logits with omega 0 gives the model's logits");
    for (const auto& [mode, omega] : {std::pair{LoopCdMode::Logits, 0.5F},
                                      std::pair{LoopCdMode::Adaptive, 1.0F}}) {
        const bool adaptive    = mode == LoopCdMode::Adaptive;
        const std::string name = std::string(adaptive ? "adaptive" : "fixed") + " omega " +
                                 std::to_string(omega).substr(0, 3);
        std::vector<Logits> expected;
        for (std::size_t i = 0; i < all; ++i) {
            expected.push_back(combine(z[i], z1[i], vocab, domain, omega, adaptive));
        }
        const std::vector<Logits> got =
            run(*model, device, {.mode = mode, .omega = omega}, all, &cd_kv, adaptive);
        compare(got, expected,
                name + ": the model's logits against the one-pass model's, bit for bit");
        std::size_t moved = 0;
        for (std::size_t i = 0; i < all; ++i) { moved += got[i] != z[i] ? 1 : 0; }
        expect(moved == all, name + ": every call's logits differ from the model's");
        const std::vector<Logits> plain =
            run(*model, device, {.mode = mode, .omega = omega, .graphs = false}, all);
        compare(plain, got, name + ": without CUDA Graphs as with them");
        if (model->dspark()) {
            compare(run(*model, device, {.mode = mode, .omega = omega, .dspark = true}, all), got,
                    name + ": with the DSpark drafter as without it");
        }
        if (model->dflash2()) {
            const std::vector<Logits> spine =
                run(*model, device, {.mode = mode, .omega = omega, .dflash2 = true}, kSpineCalls);
            compare(spine, std::vector<Logits>(got.begin(), got.begin() + kSpineCalls),
                    name + ": with the DFlash2 drafter as without it");
        }
    }
    std::cout << "KV bytes: the model " << base_kv << ", with LoopCD-Logits " << cd_kv << " (+"
              << (cd_kv - base_kv) << ")\n";
    expect(cd_kv > base_kv, "the reference coda's visits own caches");

    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Inkling 2 LoopCD-Logits\n";
    return failures == 0 ? 0 : 1;
}
