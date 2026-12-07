// A dense model with a loop adapter (docs/looped-qwen.md) must generate the same tokens however the
// Engine runs it.
//
// Greedy output is an exact oracle: every row below runs the same kernels on the same data as its
// reference, so a difference is a fault in the loop's execution, not rounding. Captured CUDA Graphs
// run the adapter's side work (the low-rank products, a pass's mixers) beside the stream, and eager
// execution runs it inline; the two give the same bytes, also for four requests admitted together,
// whose prompts and decode steps run in shared passes (a batch reduces in another order than one
// request alone, so its tokens are compared with the same batch eagerly). Pipeline stages cut the
// stored layers at the core's first or last layer and give one device's tokens. One pass with the
// adapter is the base model. Each row also continues its long prompt from the context cache, which
// restores every visit's keys, values and Gated DeltaNet state.
//
//   NINFER_TEST_ARTIFACT      the base model's artifact (Qwen3.8-27B or a recipe of it)
//   NINFER_TEST_LOOP_ADAPTER  the loop adapter overlay (--loop-adapter)
//   NINFER_TEST_DEVICE_IDS    optional, two or more ids: the stage rows put stage i on the i-th id
//                             (wrapping around), and tensor-parallel rows run graphs against eager
//                             execution over them; without it the stages share device 0 and the
//                             tensor-parallel rows are skipped.
//
// Speculative rows (MTP, and DFlash2 where the artifact carries a drafter) compare graphs with eager
// execution of the same backend.

#include "guarded_main.h"
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Configuration {
    std::string label;
    bool overlay        = true;
    std::uint32_t passes = 0;
    bool cuda_graph     = true;
    std::vector<int> devices;
    std::vector<std::uint32_t> stage_layers;
    bool tensor_parallel = false;
    ninfer::SpeculativeBackend speculative = ninfer::SpeculativeBackend::None;
    // Four requests submitted as one group on an Engine of four lanes.
    bool group = false;
};

std::vector<int> device_ids() {
    std::vector<int> out;
    const char* ids = std::getenv("NINFER_TEST_DEVICE_IDS");
    if (ids == nullptr || *ids == '\0') { return out; }
    std::istringstream list{ids};
    for (std::string item; std::getline(list, item, ',');) { out.push_back(std::stoi(item)); }
    return out;
}

// Stage i on the i-th listed device, wrapping around; device 0 for every stage without the list.
std::vector<int> stage_devices(std::size_t stages) {
    const std::vector<int> available = device_ids();
    std::vector<int> out;
    for (std::size_t stage = 0; stage < stages; ++stage) {
        out.push_back(available.empty() ? 0 : available[stage % available.size()]);
    }
    return out;
}

ninfer::EngineOptions engine_options(const Configuration& configuration) {
    ninfer::EngineOptions options;
    options.artifact_path   = std::getenv("NINFER_TEST_ARTIFACT");
    options.max_context     = 2048;
    // The shared KV pool: one request's context, four with the group rows.
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(configuration.group ? 8192 : 2048);
    options.prefill_chunk   = 512;
    options.cuda_graph_mode =
        configuration.cuda_graph ? ninfer::CudaGraphMode::On : ninfer::CudaGraphMode::Off;
    options.max_concurrency = configuration.group ? 4 : 1;
    if (configuration.overlay) {
        options.loop_depth.adapter = std::getenv("NINFER_TEST_LOOP_ADAPTER");
    }
    options.loop_depth.passes   = configuration.passes;
    options.devices             = configuration.devices;
    options.stage_layers        = configuration.stage_layers;
    options.tensor_parallel     = configuration.tensor_parallel;
    options.speculative.backend = configuration.speculative;
    if (configuration.speculative == ninfer::SpeculativeBackend::Mtp) {
        options.speculative.draft_tokens = 3;
    } else if (configuration.speculative != ninfer::SpeculativeBackend::None) {
        options.speculative.draft_tokens = 7;
    }
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t outputs, bool reuse = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

// Token ids inside the vocabulary and not special. 1,300 of them is three prompt chunks of 512 with
// a partial last one: the prompt tiles past 64 columns, where a pass's mixers run one at a time.
std::vector<ninfer::TokenId> long_prompt(std::uint32_t salt = 0) {
    std::vector<ninfer::TokenId> prompt;
    prompt.push_back(248045);
    for (std::uint32_t index = 0; index < 1300; ++index) {
        prompt.push_back(static_cast<ninfer::TokenId>(1000 + (index * 37U + salt) % 5000U));
    }
    return prompt;
}

std::vector<ninfer::TokenId> short_prompt(std::uint32_t salt = 0) {
    return {248045, 846, 198, static_cast<ninfer::TokenId>(5834 + salt), 248046, 198};
}

using Tokens = std::vector<ninfer::TokenId>;

struct Outputs {
    Tokens short_run;
    Tokens long_run;
    Tokens continued_run;
    std::uint32_t reused_tokens = 0;
    // The group rows: four requests together.
    std::vector<Tokens> together;
};

std::vector<ninfer::PreparedPrompt> group_prompts(const ninfer::Engine& engine) {
    std::vector<ninfer::PreparedPrompt> prompts;
    prompts.push_back(engine.prepare_tokens(short_prompt(0), false));
    prompts.push_back(engine.prepare_tokens(long_prompt(11), false));
    prompts.push_back(engine.prepare_tokens(short_prompt(7), false));
    Tokens medium = long_prompt(29);
    medium.resize(300);
    prompts.push_back(engine.prepare_tokens(std::move(medium), false));
    return prompts;
}

constexpr std::uint32_t kGroupOutputs[] = {32, 20, 40, 28};

Outputs generate(const Configuration& configuration) {
    std::cout << "running: " << configuration.label << std::endl;
    ninfer::Engine engine(engine_options(configuration));
    Outputs out;
    out.short_run = engine.generate(engine.prepare_tokens(short_prompt()), greedy(24)).generated_token_ids;
    out.long_run  = engine.generate(engine.prepare_tokens(long_prompt()), greedy(24, true)).generated_token_ids;
    Tokens continuation = long_prompt();
    continuation.insert(continuation.end(), out.long_run.begin(), out.long_run.end());
    continuation.push_back(198);
    const ninfer::GenerationResult continued =
        engine.generate(engine.prepare_tokens(std::move(continuation)), greedy(8, true));
    out.continued_run = continued.generated_token_ids;
    out.reused_tokens = continued.reused_prompt_tokens;
    if (configuration.group) {
        std::vector<ninfer::GenerationSubmission> submissions;
        std::vector<ninfer::PreparedPrompt> prompts = group_prompts(engine);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            submissions.push_back({.prompt = std::move(prompts[i]), .options = greedy(kGroupOutputs[i])});
        }
        for (ninfer::GenerationHandle& handle : engine.submit_group(std::move(submissions))) {
            out.together.push_back(handle.wait().generated_token_ids);
        }
    }
    return out;
}

std::size_t first_difference(const Tokens& want, const Tokens& got) {
    std::size_t first = 0;
    while (first < want.size() && first < got.size() && want[first] == got[first]) { ++first; }
    return first;
}

// Compares a row with its reference; returns 1 on any difference.
int compare(const std::string& label, const Outputs& expected, const Outputs& outputs) {
    int failures = 0;
    const auto check = [&](const char* name, const Tokens& want, const Tokens& got) {
        const bool same = want == got;
        std::cout << ", " << name << (same ? " identical" : " DIFFERS");
        if (!same) {
            std::cerr << label << ": " << name << " first differs at token "
                      << first_difference(want, got) << '\n';
            failures = 1;
        }
    };
    std::cout << label;
    check("short", expected.short_run, outputs.short_run);
    check("long", expected.long_run, outputs.long_run);
    check("continued", expected.continued_run, outputs.continued_run);
    if (outputs.reused_tokens != expected.reused_tokens) {
        std::cerr << label << ": reused " << outputs.reused_tokens << " prompt tokens, the reference "
                  << expected.reused_tokens << '\n';
        failures = 1;
    }
    for (std::size_t i = 0; i < outputs.together.size() && i < expected.together.size(); ++i) {
        check(("together " + std::to_string(i)).c_str(), expected.together[i], outputs.together[i]);
    }
    std::cout << '\n';
    return failures;
}

int run() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    const char* adapter  = std::getenv("NINFER_TEST_LOOP_ADAPTER");
    if (artifact == nullptr || *artifact == '\0' || adapter == nullptr || *adapter == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT or NINFER_TEST_LOOP_ADAPTER is not set\n";
        return 77;
    }
    using ninfer::SpeculativeBackend;
    int failures = 0;

    // The eager reference, then graphs, on one device.
    const Outputs reference = generate({.label = "one device, eager", .cuda_graph = false});
    if (reference.short_run.size() != 24 || reference.long_run.size() != 24 ||
        reference.continued_run.size() != 8 || reference.reused_tokens == 0) {
        std::cerr << "the reference did not generate its tokens or reuse its prefix\n";
        return 1;
    }
    failures += compare("one device, graphs", reference, generate({.label = "one device, graphs"}));

    // Four requests together, eagerly and with graphs; a lone request on the four-lane Engine
    // gives the one-lane reference.
    const Outputs group_eager =
        generate({.label = "four lanes, eager", .cuda_graph = false, .group = true});
    const Outputs group_graphs = generate({.label = "four lanes, graphs", .group = true});
    for (std::size_t i = 0; i < group_eager.together.size(); ++i) {
        if (group_eager.together[i].size() != kGroupOutputs[i]) {
            std::cerr << "four lanes: request " << i << " generated " << group_eager.together[i].size()
                      << " tokens\n";
            ++failures;
        }
    }
    failures += compare("four lanes, eager", reference, group_eager);
    failures += compare("four lanes, graphs", group_eager, group_graphs);

    // Pipeline stages cut at the core's first layer and after its last.
    for (const std::vector<std::uint32_t>& cut :
         {std::vector<std::uint32_t>{24, 40}, std::vector<std::uint32_t>{40, 24}}) {
        const std::string label = "two stages cut at " + std::to_string(cut[0]);
        failures += compare(label, reference,
                            generate({.label = label, .devices = stage_devices(2), .stage_layers = cut}));
    }

    // One pass with the adapter is the base model.
    const Outputs base = generate({.label = "base model", .overlay = false});
    failures += compare("one pass with the adapter", base,
                        generate({.label = "one pass with the adapter", .passes = 1}));

    // Speculative rounds: graphs against eager execution of the same backend.
    for (const SpeculativeBackend backend : {SpeculativeBackend::Mtp, SpeculativeBackend::DFlash2}) {
        const std::string name = backend == SpeculativeBackend::Mtp ? "MTP" : "DFlash2";
        std::optional<Outputs> eager;
        try {
            eager = generate({.label = name + ", eager", .cuda_graph = false, .speculative = backend});
        } catch (const std::exception& error) {
            std::cout << name << " rows skipped: " << error.what() << '\n';
            continue;
        }
        failures += compare(name + ", graphs", *eager,
                            generate({.label = name + ", graphs", .speculative = backend}));
    }

    // Tensor parallelism over the listed devices: graphs against eager execution.
    if (const std::vector<int> ids = device_ids(); ids.size() >= 2) {
        const Configuration graphs{.label = "tensor parallel, graphs", .devices = ids, .tensor_parallel = true};
        Configuration eager = graphs;
        eager.label         = "tensor parallel, eager";
        eager.cuda_graph    = false;
        failures += compare(graphs.label, generate(eager), generate(graphs));
    } else {
        std::cout << "tensor-parallel rows skipped: NINFER_TEST_DEVICE_IDS lists fewer than two devices\n";
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
