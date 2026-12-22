#pragma once

#include "models/mistral5/model.h"
#include "models/qwen3_5/frontend/steering.h"

#include "ninfer/engine_options.h"

#include <array>
#include <cstdint>
#include <vector>

// LoRA adapters that remove directions from what Mistral 5's residual writers write, in
// llama.cpp's GGUF form (docs/adapters.md). A site is a decoder layer's (llama.cpp's blk.N, a
// mixer and the FFN after it) attn_output, ffn_down (a dense FFN) or ffn_down_shexp (a MoE
// block's shared expert). Its lora_b holds up to four orthogonal rows b_e, lora_a = -B^T W is
// implied and not read, and the site's write o becomes o - s * sum_e f_e b^_e (b^_e . o) for a
// request's scale s, f_e = alpha / rank * |b_e|^2 (|b_e|^2 without alpha) and
// b^_e = b_e / |b_e|: llama.cpp's result for such an adapter. Individual expert sites are refused.
// A Nano ninfer.direction file supplies unit vectors and factors directly. Its ffn_output
// directions act on the sum of the shared and routed writes.

namespace ninfer::models::mistral5 {

// The most directions one site of one adapter removes.
inline constexpr int lora_rank = 4;
// The most directions one site removes over all of an Engine's adapters.
inline constexpr int lora_site_directions = lora_rank * int(kMaximumLoraAdapters);

// A site's directions: [first, first + count) of Lora::directions.
struct LoraSite {
    std::uint32_t first = 0, count = 0;
    std::uint32_t routed = 0; // directions that also act on the routed output
};

struct Lora {
    std::uint32_t adapters = 0;
    // For each Model::layers entry, its mixer's write and its FFN's write.
    std::vector<std::array<LoraSite, 2>> sites;
    // Each direction's unit vector (FP32 [directions][hidden]), factor f_e and adapter.
    std::vector<float> directions, factors;
    std::vector<std::int32_t> owners;
};

struct LoadedLora {
    Lora edits;
    // What the frontend resolves a request's `lora` scales and cache identity from: each
    // adapter's path, default scale and digest.
    qwen3_5::Steering steering;
};

// Reads and checks every adapter against `model`. Throws std::invalid_argument naming the file
// and the first inconsistency found.
LoadedLora load_lora(const std::vector<LoraAdapterSource>& sources, const Model& model);

} // namespace ninfer::models::mistral5
