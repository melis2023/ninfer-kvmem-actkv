#pragma once

#include "ninfer/observability/execution.h"
#include "ninfer/request.h"
#include "runtime/engine/diagnostics.h"

#include <cstddef>
#include <string>

namespace ninfer::runtime {

// A failed request publishes no GenerationResult. Preserve its cache evidence without logging
// any prompt content or token IDs. Branches share the prefix but have distinct prompt lengths.
inline std::string numerical_prompt_context(std::size_t prompt, std::size_t reused,
                                             PrefixReusePath path, std::size_t branch = 0) {
    const char* source = "root";
    switch (path) {
    case PrefixReusePath::Root: break;
    case PrefixReusePath::PrivateEndpoint: source = "endpoint"; break;
    case PrefixReusePath::PrivateTurnClosure: source = "turn closure"; break;
    case PrefixReusePath::PrivateResponseReplay: source = "response replay"; break;
    case PrefixReusePath::PrivateLongAnchor: source = "long anchor"; break;
    case PrefixReusePath::SharedStablePrefix: source = "shared prefix"; break;
    }
    std::string text = "prompt " + std::to_string(prompt) + " tokens, reused " +
                       std::to_string(reused) + " (" + source + ")";
    if (branch) { text += ", branch " + std::to_string(branch); }
    return text;
}

// An out-of-range positive ID must also take the negative-token failure path. Keep it
// distinct from the sampler's marker for a selected logit that is not finite.
inline constexpr TokenId kInvalidSampleId = -2;

[[noreturn]] inline void fail_sample(const DiagnosticObserver& diagnostics, std::uint64_t id,
                                     bool non_finite, std::size_t generated,
                                     const std::string& context) {
    const std::string where = generated == 0 ? std::string("at the end of the prompt")
                                             : "after " + std::to_string(generated) +
                                                   " generated tokens";
    const char* reason = non_finite ? "non-finite logits" : "a token outside the vocabulary";
    publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                       "request %llu: %s %s, %s - ending the request",
                       static_cast<unsigned long long>(id), reason, where.c_str(), context.c_str());
    throw RequestError(RequestErrorKind::NumericalFailure,
                       std::string("the model produced ") + reason + " " + where);
}

} // namespace ninfer::runtime
