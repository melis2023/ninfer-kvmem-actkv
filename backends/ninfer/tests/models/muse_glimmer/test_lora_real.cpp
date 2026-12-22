// Run with the base, its matching embedded edit and the GGUF made from the same edit.
#include "ninfer/engine.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

PromptInput prompt() {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = "Explain how a rainbow forms and why the colors appear in order.";
    user.parts.push_back(std::move(part));
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    return input;
}

void compare(const GenerationResult& result, const GenerationResult& reference) {
    if (result.generated_token_ids != reference.generated_token_ids ||
        result.content_logprobs.empty() ||
        result.content_logprobs.size() != reference.content_logprobs.size()) {
        throw std::runtime_error("LoRA: token mismatch or missing log probabilities");
    }
    for (std::size_t i = 0; i < result.content_logprobs.size(); ++i) {
        const auto& a = result.content_logprobs[i];
        const auto& b = reference.content_logprobs[i];
        if (a.logprob != b.logprob || a.top_values != b.top_values) {
            throw std::runtime_error("LoRA: log probability mismatch at " + std::to_string(i));
        }
    }
}

} // namespace

int main() {
    const char* base    = std::getenv("NINFER_MUSE_ARTIFACT");
    const char* edited  = std::getenv("NINFER_MUSE_UNCENSORED");
    const char* adapter = std::getenv("NINFER_MUSE_LORA");
    if (!base || !edited || !adapter) { return 77; }
    try {
        EngineOptions options;
        options.max_context           = 1024;
        options.max_concurrency       = 2;
        options.context_cache.enabled = false;
        options.speculative.automatic = false;
        RequestOptions request;
        request.execution.requested_output_tokens = 64;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        request.execution.logprobs                = true;
        std::vector<GenerationResult> references, batched;
        for (auto path : {base, edited}) {
            options.artifact_path = path;
            Engine engine(options);
            references.push_back(engine.generate(engine.prepare(prompt()), request));
            // Muse selects different matrix products for one row and a batch. Keep
            // the batch width and the slot of the reference equal to the mixed run.
            std::vector<GenerationSubmission> control;
            for (int i = 0; i < 2; ++i) {
                control.push_back({.prompt = engine.prepare(prompt()), .options = request});
            }
            auto results = engine.submit_group(std::move(control));
            for (int i = 0; i < 2; ++i) {
                auto result = results[i].wait();
                if (i == int(references.size()) - 1) {
                    const auto& single = references.back();
                    std::cout << "Control single vs batch: same IDs "
                              << (single.generated_token_ids == result.generated_token_ids)
                              << ", first log probabilities "
                              << single.content_logprobs.at(0).logprob << " / "
                              << result.content_logprobs.at(0).logprob << std::endl;
                    batched.push_back(std::move(result));
                }
            }
        }
        options.artifact_path = base;
        options.lora_adapters.push_back({.path = adapter, .scale = 1.0F});
        Engine engine(options);
        std::vector<GenerationSubmission> group;
        for (int i = 0; i < 2; ++i) {
            auto input         = prompt();
            input.options.lora = std::vector<LoraScale>{{.id = 0, .scale = float(i)}};
            compare(engine.generate(engine.prepare(input), request), references[i]);
            std::cout << "Exact single scale " << i << std::endl;
            group.push_back({.prompt = engine.prepare(std::move(input)), .options = request});
        }
        auto handles = engine.submit_group(std::move(group));
        for (int i = 0; i < 2; ++i) {
            compare(handles[i].wait(), batched[i]);
            std::cout << "Exact mixed scale " << i << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
    return 0;
}
