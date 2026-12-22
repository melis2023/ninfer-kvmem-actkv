#include "runtime/engine/numerical_failure.h"

#include <iostream>
#include <string>

using namespace ninfer;

int main() {
    for (const bool invalid_id : {false, true}) {
        std::string message;
        DiagnosticObserver observer;
        observer.callback = [&](const Diagnostic& event) { message = event.message; };
        try {
            runtime::fail_sample(observer, 11, !invalid_id, 0,
                                 runtime::numerical_prompt_context(
                                     88006, 11520, PrefixReusePath::PrivateLongAnchor, 2));
        } catch (const RequestError& error) {
            if (error.kind() != RequestErrorKind::NumericalFailure) { throw; }
        }
        if (message.find(invalid_id ? "outside the vocabulary" : "non-finite logits") ==
                std::string::npos ||
            message.find("88006 tokens") == std::string::npos ||
            message.find("reused 11520") == std::string::npos ||
            message.find("long anchor") == std::string::npos ||
            message.find("branch 2") == std::string::npos) {
            std::cerr << "The numerical error lost the cause or the failed branch context.\n";
            return 1;
        }
    }
    return 0;
}
