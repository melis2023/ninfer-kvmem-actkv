#include "serve/prefix_trace.h"

#include <iostream>
#include <string>
#include <vector>

int main() {
    ninfer::serve::PrefixTrace trace;
    int failures = 0;
    const auto check = [&](bool ok, const char* message) {
        if (!ok) {
            std::cerr << message << '\n';
            ++failures;
        }
    };
    check(trace.complete({1, 2}, {3, 4}, 0).empty(), "no previous request");
    auto line = trace.complete({1, 2, 3, 5, 6}, {7}, 1);
    check(line.find("cached=1 common=3 sampled=0 mismatch=generated offset=1 previous_id=4 replay_id=5") !=
              std::string::npos, "equal lengths can hide a changed reply token");
    line = trace.complete({1, 9}, {}, 0);
    check(line.find("common=1 sampled=0 mismatch=prompt offset=1 previous_id=2 replay_id=9") !=
              std::string::npos, "the prompt itself changed");
    line = trace.complete({1, 9, 8}, {6}, 0);
    check(line.find("common=2 sampled=0 match=full") != std::string::npos, "empty previous generation");
    line = trace.complete({1, 9, 8}, {4}, 2);
    check(line.find("common=3 sampled=0 match=shorter_prompt") != std::string::npos &&
              line.find("_id=") == std::string::npos, "replay stops at the prompt boundary");
    line = trace.complete({1, 9, 8, 4, 5}, {6}, 3, 1);
    check(line.find("cached=3 common=4 sampled=1 match=full") != std::string::npos,
          "matching the whole reply does not imply a cache hit");
    std::vector<ninfer::TokenId> reply(104140, 42);
    trace.complete({1}, reply, 0);
    reply.insert(reply.begin(), 1);
    reply.back() = 43;
    line = trace.complete(reply, {}, 0);
    check(line.find("common=104140 sampled=0 mismatch=generated offset=104139") != std::string::npos &&
              line.size() < 256, "a late divergence produces one bounded diagnostic");
    return failures != 0;
}
