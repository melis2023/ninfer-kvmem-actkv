// Muse Glimmer: a decode step of 9 to 16 rows on a real artifact (skipped without one), as
// tests/models/wide_decode_check.h checks it:
//   NINFER_MUSE_ARTIFACT  a .ninfer of the family
//   NINFER_TEST_KV        the full-attention blocks' --kv-dtype (F16 without it)
#include "core/device.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "models/dspine/proposal_tree.h"
#include "models/muse_glimmer/executor.h"
#include "../real_test_env.h"
#include "../wide_decode_check.h"
#include "../shared_prompt_check.h"
#include "largest_error.h"
#include "real_load.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>

int main() {
    using namespace ninfer;
    const char* artifact_path = std::getenv("NINFER_MUSE_ARTIFACT");
    if (artifact_path == nullptr) {
        std::cout << "SKIP Muse Glimmer wide decode: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    DeviceContext device(0);
    device.bind_to_current_thread();
    const artifact::Reader reader(artifact_path);
    const bool assistant = models::muse_glimmer::has_dflash2(reader);
    auto model = test::load_muse(reader, artifact_path, device, assistant);
    if (assistant && native_weight(model->weight(model->weights().output_head).view).qtype ==
                         QType::NVFP4) {
        // Use the same token history in both paths. Equal argmax IDs alone would miss drift
        // in low-ranking logits and later changes in the cached keys and values.
        models::muse_glimmer::ExecutorOptions opt;
        opt.max_context      = 512;
        opt.prefill_chunk    = 512;
        opt.dflash2          = true;
        opt.draft_tokens     = 15;
        opt.lookup_tokens    = 127;
        opt.draft_gemv_order = true;
        models::muse_glimmer::Executor e(*model, device, opt);
        const std::uint32_t slot = 0;
        const std::span<const std::uint32_t> row(&slot, 1);
        const auto prefix = test::wide_tokens(127, 301);
        const auto steps  = test::wide_tokens(33, 302);
        e.forward(slot, prefix, 1);
        std::vector<std::vector<float>> reference;
        for (auto token : steps) {
            e.decode(row, {&token, 1});
            reference.push_back(test::shared_logits(e, 1).front());
        }
        // Include the first column after a full eight-column product on Pascal and Volta.
        for (const std::uint32_t width : {2U, 4U, 5U, 7U, 8U, 9U, 12U, 13U, 16U, 17U, 33U}) {
            e.reset(slot);
            e.forward(slot, prefix, 1);
            e.verify(row, std::span(steps).first(width));
            const auto logits = test::shared_logits(e, width);
            if (!std::equal(logits.begin(), logits.end(), reference.begin())) {
                std::cerr << "NVFP4 verification changed logits at width " << width << '\n';
                return 1;
            }
            e.commit(row, std::span(&width, 1));
        }
        std::cout << "PASS NVFP4 verification in single-token order\n";
    }
    if (assistant) {
        models::muse_glimmer::ExecutorOptions opt;
        opt.max_context = 4096;
        opt.prefill_chunk = 512;
        opt.dflash2 = true;
        opt.draft_tree = 31;
        opt.lookup_tokens = 127;
        opt.draft_tokens = 15;
        models::muse_glimmer::Executor e(*model, device, opt);
        const std::uint32_t slot = 0, keep = 4;
        const std::span<const std::uint32_t> row(&slot, 1);
        // Select the path through rows 0, 2, 5 and 31 across the sliding ring wrap.
        const std::int32_t path[] = {0, 2, 5, 31};
        models::dspine::ProposalTree tree;
        tree.mask[0] = 1;
        for (int i = 1; i < 32; ++i) {
            int parent = i == 5 ? 2 : (i == 31 ? 5 : 0);
            tree.depth[i] = tree.depth[parent] + 1;
            tree.mask[i] = tree.mask[parent] | std::int32_t(1U << i);
        }
        const auto tokens = test::wide_tokens(32, 302);
        auto run = [&](bool branch) {
            e.reset(slot);
            const auto context = test::wide_tokens(2142, 301);
            for (std::size_t i = 0; i < context.size(); i += 512) {
                e.forward(slot, std::span(context).subspan(i, std::min<std::size_t>(512, context.size()-i)), 1);
            }
            auto chain = tokens;
            if (branch) {
                e.verify_tree(tokens, tree);
            } else {
                for (int i = 0; i < 4; ++i) { chain[i] = tokens[path[i]]; }
                e.verify(row, chain);
            }
            auto logits = test::shared_logits(e, 32);
            if (branch) {
                for (int i = 0; i < 4; ++i) { logits[i] = logits[path[i]]; }
                e.compact_tree(path);
            }
            logits.resize(4);
            e.commit(row, std::span(&keep, 1));
            const std::int32_t anchor = 33;
            std::vector<std::int32_t> drafts(15);
            std::vector<float> confidence(15);
            e.draft(row, {&anchor, 1}, 15, drafts, confidence);
            if (branch) {
                models::dspine::ProposalTree next;
                next.budget = 7;
                std::vector<std::int32_t> greedy(15);
                e.draft_tree(anchor, 15, next, greedy);
                if (greedy != drafts) { throw std::runtime_error("tree changed the copy prefix"); }
            }
            e.decode(row, {&anchor, 1});
            logits.push_back(test::shared_logits(e, 1).front());
            return std::tuple(logits, drafts, confidence);
        };
        if (run(false) != run(true)) {
            std::cerr << "FAIL tree changed target logits or next DFlash2 proposal\n";
            return 1;
        }
        std::cout << "PASS tree verification and commit\n";
    }
    if (assistant) {
        // A round of two sequences commits the drafter's context in one call: the drafts are those
        // after a round of each sequence alone.
        models::muse_glimmer::ExecutorOptions opt;
        opt.max_context   = 2304;
        opt.prefill_chunk = 256;
        opt.sequences     = 2;
        opt.dflash2       = true;
        opt.draft_tokens  = 15;
        opt.shared_rows   = 32;
        opt.checkpoints   = false;
        models::muse_glimmer::Executor e(*model, device, opt);
        const std::array<std::uint32_t, 2> two{0, 1}, lengths{700, 2142};
        const auto prompt = [&](std::uint32_t s) {
            e.reset(s);
            const auto context = test::wide_tokens(lengths[s], 311 + int(s));
            for (std::size_t i = 0; i < context.size(); i += 256) {
                const auto chunk = std::min<std::size_t>(256, context.size() - i);
                e.forward(s, std::span(context).subspan(i, chunk), 1);
            }
        };
        using Drafts      = std::pair<std::vector<std::int32_t>, std::vector<float>>;
        const auto rounds = [&](std::span<const std::uint32_t> slots) {
            Drafts out;
            for (const std::uint32_t s : slots) { prompt(s); }
            for (int round = 0; round < 3; ++round) {
                std::vector<std::int32_t> tokens, anchors;
                std::vector<std::uint32_t> kept;
                for (const std::uint32_t s : slots) {
                    const auto ids = test::wide_tokens(17, 320 + 2 * round + int(s));
                    tokens.insert(tokens.end(), ids.begin(), ids.end() - 1);
                    anchors.push_back(ids.back());
                    kept.push_back(std::array<std::uint32_t, 6>{5, 16, 12, 1, 3, 9}[2 * round + s]);
                }
                e.verify(slots, tokens);
                e.commit(slots, kept);
                std::vector<std::int32_t> drafts(15 * slots.size());
                std::vector<float> confidence(drafts.size());
                e.draft(slots, anchors, 15, drafts, confidence);
                out.first.insert(out.first.end(), drafts.begin(), drafts.end());
                out.second.insert(out.second.end(), confidence.begin(), confidence.end());
            }
            return out;
        };
        const Drafts together = rounds(two);
        std::size_t same = 0, count = 0;
        float apart = 0;
        for (const std::uint32_t s : two) {
            const Drafts alone = rounds({&two[s], 1});
            for (std::size_t round = 0; round < 3; ++round) {
                // Behind the first draft that differs the two proposals follow different texts.
                for (std::size_t i = 0; i < 15; ++i, ++count) {
                    const std::size_t at = 15 * (2 * round + s) + i;
                    if (together.first[at] != alone.first[15 * round + i]) {
                        count += 15 - i;
                        break;
                    }
                    ++same;
                    ninfer::test::keep_largest(
                        apart, std::fabs(together.second[at] - alone.second[15 * round + i]));
                }
            }
        }
        std::cout << "a shared round's drafts: " << same << " of " << count
                  << " those of each sequence alone, confidences within " << apart << '\n';
        if (same * 10 < count * 9 || apart > 0.1F) {
            std::cerr << "FAIL a round of two sequences changed the drafter's context\n";
            return 1;
        }
    }
    const auto domain = std::int32_t(model->resources().public_token_count);
    constexpr std::uint32_t kSequences = 16;
    models::muse_glimmer::ExecutorOptions options;
    options.max_context   = 512;
    options.prefill_chunk = 512;
    options.sequences     = kSequences;
    options.lookup_tokens = 127;
    options.kv_cache      = test::kv_from_env();
    models::muse_glimmer::Executor executor(*model, device, options);
    executor.warm_up();
    int failures = test::wide_decode_check(executor, kSequences, domain);

    // Keep a prefix past the first warp. Changing every rejected token must
    // change neither the prefix logits nor the step after the commit.
    const std::uint32_t slot = 0, keep = 99;
    const std::span<const std::uint32_t> row(&slot, 1);
    auto run = [&](const std::vector<std::int32_t>& tokens) {
        executor.reset(slot);
        executor.forward(slot, test::wide_tokens(101, 42), 1);
        executor.verify(row, tokens);
        auto logits = test::shared_logits(executor, keep);
        executor.commit(row, std::span(&keep, 1));
        if (executor.position(slot) != 101 + keep) { ++failures; }
        executor.decode(row, test::wide_tokens(1, 45));
        logits.push_back(test::shared_logits(executor, 1).front());
        return logits;
    };
    auto tokens = test::wide_tokens(128, 43);
    const auto reference = run(tokens);
    const auto suffix = test::wide_tokens(tokens.size() - keep, 44);
    std::copy(suffix.begin(), suffix.end(), tokens.begin() + keep);
    if (run(tokens) != reference) {
        std::cerr << "FAIL rejected lookup tokens changed committed logits\n";
        ++failures;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Muse Glimmer wide decode\n";
    return failures == 0 ? 0 : 1;
}
