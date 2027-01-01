#pragma once

#include "ninfer/engine_options.h"
#include "ninfer/expert_limits.h"
#include "product/option_layers.h"

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

inline constexpr const char* kHybridExpertHelp =
    "  --experts-per-token N        experimental: force 1..16 routed experts per token\n"
    "                                on supported MoE models (default: model setting)\n"
    "  --expert-token-alpha         normalize by the trained top-k with --experts-per-token\n"
    "                                (Qwen MoE only, experimental)\n"
    "  Host and disk expert options (--expert-residency host|disk):\n"
    "  --expert-dma-share F|auto     GPU share of a decode or verification call's cache\n"
    "                                misses, 0..1; the CPU computes the rest (GGUF and\n"
    "                                Qwen3.5/3.6 MoE experts: the GPU's results bit for bit).\n"
    "                                Explicit 1 can use shared slots\n"
    "                                for partially pinned Qwen4-35B-A3B with auto cache.\n"
    "                                auto (default): those split each call by measured CPU\n"
    "                                and bus times, Flash-Next native experts and DeepSeek-V4.1\n"
    "                                disk experts copy every miss. Flash-Next, Gemma 4, Flint\n"
    "                                and DeepSeek-V4.1 calls of more than 8 tokens, and\n"
    "                                Qwen3.5/3.6 calls routed to half the experts or more,\n"
    "                                always use the GPU\n"
    "  --expert-cpu-threads N        CPU workers, 1..256 (default follows usable cores\n"
    "                                and quota). Windows caps this at allowed cores\n"
    "  --expert-profile FILE         fill the expert cache from recorded counts (default:\n"
    "                                embedded v4 counts, then the family profile if available)\n"
    "  --expert-profile-out FILE     record expert counts for this artifact after requests\n"
    "  --expert-map FILE             count every expert's routes in FILE while serving, for a\n"
    "                                viewer that maps it (FILE.1 and so on for further\n"
    "                                devices)\n"
    "  --expert-mirror DIR           disk experts: DIR on a second drive holds copies of the\n"
    "                                artifact's files; reads alternate by 1 MiB stripe\n"
    "  --expert-host-mib N           host experts: pin at most N MiB of them; the rest are\n"
    "                                kept in locked host memory or read from the artifact's\n"
    "                                files. On Windows and WSL2 the default divides what is\n"
    "                                left of the tightest shared budget by the physical GPU\n"
    "                                count and keeps 4 GiB (or a streamed KV cache with\n"
    "                                512 MiB, if larger) and the sizes --host-cache-mib\n"
    "                                and --kv-host-mib ask for free. N overrides this\n"
    "                                estimate, but for the streamed KV cache.\n"
    "  --expert-locked-mib N         host experts the pinned block does not hold: keep at\n"
    "                                most N MiB of them in locked host memory, where the CPU\n"
    "                                computes them in place and GPU copies start; the rest\n"
    "                                are read from the files (default: what the available\n"
    "                                memory past the pinned block holds, less 4 GiB or a\n"
    "                                larger streamed KV cache; 0: none)\n"
    "  --expert-direct auto|on|off   disk experts on Linux: the NVMe drive writes experts\n"
    "                                straight into device memory through the kernel modules\n"
    "                                in kernel/ninfer-direct (auto, the default: when they are\n"
    "                                loaded and a self-test read passes)\n"
    "  --expert-route-bias B         add B (0..1) to the routing score of each expert the GPU\n"
    "                                holds when a decode or verification call chooses a\n"
    "                                layer's experts, so more of them are hits; changes\n"
    "                                results (default 0: routing as trained; not with\n"
    "                                --tensor-parallel). Flash-Next, Qwen4-35B-A3B and Edge0\n"
    "                                need GGUF experts with staged misses.\n"
    "  Flash-Next-only expert options:\n"
    "  --expert-misses staged|mapped GGUF experts: copy misses into device staging while the\n"
    "                                cached experts run (default), or read host experts across\n"
    "                                the bus inside the expert kernels\n"
    "  --expert-tail-skip N          GGUF host experts: leave out of a decode or verification\n"
    "                                call each uncached expert that all its tokens rank past\n"
    "                                place N (1..9, below the route count); changes results\n"
    "  --expert-prefill-buffers 1|2  GGUF host experts: device buffers for a long prompt's\n"
    "                                uncached experts; 2 copies the next layer's while this one\n"
    "                                runs (default 2 with the automatic cache, which holds them\n"
    "                                as expert cache slots between prompts, else 1)\n"
    "  --expert-cache-adaptive       replace cold cached experts between calls;\n"
    "                                changes the CPU/GPU arithmetic partition\n";

template<class Value>
bool parse_hybrid_expert_option(std::string_view option, HybridExpertOptions& out, Value&& value) {
    if (switch_option(option, "expert-token-alpha", [&](bool on) { out.token_alpha = on; })) {
        return true;
    }
    if (option == "--experts-per-token") {
        const std::string text(value());
        std::uint32_t top = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), top);
        if (error != std::errc{} || end != text.data() + text.size() ||
            top == 0 || top > kMaxExpertsPerToken) {
            throw std::invalid_argument("--experts-per-token takes an integer in 1..16");
        }
        out.experts_per_token = top;
    } else if (option == "--expert-dma-share") {
        const std::string text(value());
        if (text == "auto") {
            out.dma_share.reset();
            return true;
        }
        float share = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), share);
        if (error != std::errc{} || end != text.data() + text.size() ||
            !std::isfinite(share) || share < 0 || share > 1) {
            throw std::invalid_argument("--expert-dma-share takes a finite value in 0..1 or auto");
        }
        out.dma_share = share;
    } else if (option == "--expert-cpu-threads") {
        const std::string text(value());
        std::uint32_t threads = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), threads);
        if (error != std::errc{} || end != text.data() + text.size() || threads == 0 || threads > 256) {
            throw std::invalid_argument("--expert-cpu-threads takes an integer in 1..256");
        }
        out.cpu_threads = threads;
    } else if (option == "--expert-tail-skip") {
        const std::string text(value());
        std::uint32_t rank      = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), rank);
        if (error != std::errc{} || end != text.data() + text.size() || rank == 0 || rank > 9) {
            throw std::invalid_argument("--expert-tail-skip takes an integer in 1..9");
        }
        out.tail_skip_rank = rank;
    } else if (option == "--expert-route-bias") {
        const std::string text(value());
        float bias = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), bias);
        if (error != std::errc{} || end != text.data() + text.size() || !std::isfinite(bias) ||
            bias < 0 || bias > 1) {
            throw std::invalid_argument("--expert-route-bias takes a finite value in 0..1");
        }
        out.route_bias = bias;
    } else if (option == "--expert-prefill-buffers") {
        const std::string_view count(value());
        if (count != "1" && count != "2") {
            throw std::invalid_argument("--expert-prefill-buffers takes 1 or 2");
        }
        out.prefill_buffers = count == "2" ? 2 : 1;
    } else if (option == "--expert-misses") {
        const std::string_view mode(value());
        if (mode == "staged") {
            out.mapped_misses = false;
        } else if (mode == "mapped") {
            out.mapped_misses = true;
        } else {
            throw std::invalid_argument("--expert-misses takes staged or mapped");
        }
    } else if (option == "--expert-map") {
        const std::string path(value());
        if (path.empty()) { throw std::invalid_argument("--expert-map takes a file path"); }
        out.map = path;
    } else if (option == "--expert-mirror") {
        const std::string path(value());
        if (path.empty()) { throw std::invalid_argument("--expert-mirror takes a directory"); }
        out.mirror = path;
    } else if (option == "--expert-host-mib") {
        const std::string text(value());
        std::uint64_t mib       = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (error != std::errc{} || end != text.data() + text.size() || mib > (1ULL << 40)) {
            throw std::invalid_argument("--expert-host-mib takes a whole number of MiB");
        }
        out.host_bytes = mib << 20;
    } else if (option == "--expert-locked-mib") {
        const std::string text(value());
        std::uint64_t mib       = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (error != std::errc{} || end != text.data() + text.size() || mib > (1ULL << 40)) {
            throw std::invalid_argument("--expert-locked-mib takes a whole number of MiB");
        }
        out.locked_bytes = mib << 20;
    } else if (option == "--expert-direct") {
        const std::string_view mode(value());
        if (mode == "auto") {
            out.direct = ExpertDirect::Auto;
        } else if (mode == "on") {
            out.direct = ExpertDirect::On;
        } else if (mode == "off") {
            out.direct = ExpertDirect::Off;
        } else {
            throw std::invalid_argument("--expert-direct takes auto, on or off");
        }
    } else if (switch_option(option, "expert-cache-adaptive",
                             [&](bool on) { out.adaptive_cache = on; })) {
    } else if (option == "--expert-profile" || option == "--expert-profile-out") {
        const std::string path(value());
        if (path.empty()) { throw std::invalid_argument(std::string(option) + " takes a file path"); }
        (option == "--expert-profile" ? out.routing_profile : out.record_profile) = path;
    } else {
        return false;
    }
    return true;
}

} // namespace ninfer::product
