#pragma once

#include "ninfer/base.h"

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::serve {

// Diagnostic only. Compare the public token streams, independently of slot selection, media
// identity, the last token fed to the model and which recurrent states the Engine kept.
class PrefixTrace {
public:
    std::string complete(std::vector<TokenId> prompt, std::vector<TokenId> generated,
                         std::size_t cached, std::size_t sampled = 0) {
        std::lock_guard lock(mutex_);
        std::ostringstream line;
        if (!prompt_.empty()) {
            const auto [left, right] =
                std::mismatch(prompt_.cbegin(), prompt_.cend(), prompt.begin(), prompt.end());
            const bool reply = left == prompt_.end();
            const auto& part = reply ? generated_ : prompt_;
            const auto [a, b] = reply
                ? std::mismatch(part.begin(), part.end(), right, prompt.end())
                : std::pair{left, right};
            const auto offset = static_cast<std::size_t>(a - part.begin());
            line << "[prefix-debug] previous_prompt=" << prompt_.size()
                 << " previous_generated=" << generated_.size() << " prompt=" << prompt.size()
                 << " cached=" << cached << " common=" << (b - prompt.begin())
                 << " sampled=" << sampled;
            if (a == part.end()) {
                line << " match=full";
            } else if (b == prompt.end()) {
                line << " match=shorter_prompt";
            } else {
                line << " mismatch=" << (reply ? "generated" : "prompt") << " offset=" << offset
                     << " previous_id=" << *a << " replay_id=" << *b;
            }
        }
        prompt_    = std::move(prompt);
        generated_ = std::move(generated);
        return line.str();
    }

private:
    std::mutex mutex_;
    std::vector<TokenId> prompt_, generated_;
};

} // namespace ninfer::serve
