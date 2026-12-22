#pragma once

#include <string_view>

namespace ninfer::models {

// Qwen4Exp (Qwen3.8-Flash-Next), Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, Mistral 5
// and Muse Glimmer are their own families (models/qwen4_exp, models/gemma4, models/flint,
// models/deepseek_v41, models/hy4_flash, models/inkling2, models/mistral5, models/muse_glimmer);
// dense Qwen4 (Qwen4) is the dense form of Qwen4Exp's family (models/qwen4_exp). The Qwen3.5
// config parser never resolves them.
enum class Architecture {
    Qwen3_5,
    Qwen3_5Moe,
    Qwen4Exp,
    Qwen4,
    Gemma4,
    Flint,
    DeepSeekV41,
    Inkling2,
    Hy4Flash,
    Mistral5,
    MuseGlimmer
};

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

} // namespace ninfer::models
