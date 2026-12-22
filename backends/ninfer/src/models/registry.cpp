#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    if (architecture == "MuseGlimmerForCausalLM" && model_type == "muse_glimmer") {
        return Architecture::MuseGlimmer;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4Exp:
        return "Qwen4ExpForCausalLM";
    case Architecture::Qwen4:
        return "Qwen4ForCausalLM";
    case Architecture::Gemma4:
        return "Gemma4ForCausalLM";
    case Architecture::Flint:
        return "FlintForCausalLM";
    case Architecture::DeepSeekV41:
        return "DeepseekV41ForCausalLM";
    case Architecture::Inkling2:
        return "Inkling2ForCausalLM";
    case Architecture::Hy4Flash:
        return "HYV4FlashForCausalLM";
    case Architecture::MuseGlimmer:
        return "MuseGlimmerForCausalLM";
    }
    return {};
}

} // namespace ninfer::models
