#include "serve/serve_options.h"
#include "kvmem/cli_options.h"
#include "kvmem/token_options.hpp"
#include "product/hub/hub.h"
#include "product/kv_resident_options.h"
#include "product/loop_depth_options.h"
#include "product/loop_kv_options.h"
#include "product/option_layers.h"
#include "product/ngram_table_options.h"
#include "product/hybrid_expert_options.h"
#include "product/post_thinking_options.h"
#include "product/reasoning_loop_options.h"
#include "product/rope_yarn_options.h"
#include "product/tensor_split_options.h"
#include "product/speculative_options.h"
#include "text/banned_scripts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    errno            = 0;
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    // Where long has 32 bits (Windows), an out-of-range value reads as INT_MAX with ERANGE.
    if (end == text || *end != '\0' || errno == ERANGE || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

// A byte count written with a unit: B, K, M or G (also KB/KiB, MB/MiB, GB/GiB, any case), each a
// power of 1024, after a whole or decimal number (512K, 20M, 1.5G). A bare 0 is zero; any other
// count needs its unit. The bytes are rounded down and must not be zero.
std::uint64_t parse_byte_size(const char* text, const char* label) {
    const auto invalid = [&] {
        return std::invalid_argument(std::string("invalid ") + label + ": " +
                                     (text == nullptr ? "" : text) +
                                     " (a size with a unit: 512K, 20M, 1G; or 0)");
    };
    if (text == nullptr) { throw invalid(); }
    const std::string_view value(text);
    if (value == "0") { return 0; }
    std::size_t index = 0;
    std::uint64_t whole = 0;
    std::size_t whole_digits = 0;
    while (index < value.size() && value[index] >= '0' && value[index] <= '9') {
        if (whole > (std::numeric_limits<std::uint64_t>::max() - 9) / 10) { throw invalid(); }
        whole = whole * 10 + static_cast<std::uint64_t>(value[index] - '0');
        ++index;
        ++whole_digits;
    }
    std::uint64_t fraction = 0, scale = 1;
    if (index < value.size() && value[index] == '.') {
        ++index;
        std::size_t digits = 0;
        while (index < value.size() && value[index] >= '0' && value[index] <= '9') {
            if (++digits > 6) { throw invalid(); }
            fraction = fraction * 10 + static_cast<std::uint64_t>(value[index] - '0');
            scale *= 10;
            ++index;
        }
        if (digits == 0) { throw invalid(); }
    }
    if (whole_digits == 0) { throw invalid(); }
    std::string unit(value.substr(index));
    std::transform(unit.begin(), unit.end(), unit.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::uint64_t multiplier = 0;
    if (unit == "b") {
        multiplier = 1;
    } else if (unit == "k" || unit == "kb" || unit == "kib") {
        multiplier = 1ULL << 10;
    } else if (unit == "m" || unit == "mb" || unit == "mib") {
        multiplier = 1ULL << 20;
    } else if (unit == "g" || unit == "gb" || unit == "gib") {
        multiplier = 1ULL << 30;
    } else {
        throw invalid();
    }
    if (whole > std::numeric_limits<std::uint64_t>::max() / multiplier) { throw invalid(); }
    const std::uint64_t bytes = whole * multiplier + fraction * multiplier / scale;
    if (bytes == 0) { throw invalid(); }
    return bytes;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "fp16") { return KvCacheStorage::Float16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    // RotorQuant rk8v4: rotated INT8 keys with a packed signed int4 value plane. Opt-in.
    if (value == "rk8v4") { return KvCacheStorage::RotatedInt8KeyInt4ValueGroup64; }
    // rk4v4: rotated 4-bit Lloyd-Max keys with rk8v4's packed int4 value plane. Opt-in.
    if (value == "rk4v4") { return KvCacheStorage::RotatedLloyd4KeyInt4Value; }
    // rk4v4-e8: rotated E8-snapped int4 keys with the rk8v4 value plane. Opt-in.
    if (value == "rk4v4-e8") { return KvCacheStorage::RotatedInt4KeyInt4ValueE8; }
    // rk2v4-e8: rotated keys as E8 root codes, two bytes per eight dimensions. Opt-in.
    if (value == "rk2v4-e8") { return KvCacheStorage::RotatedE8RootKeyInt4Value; }
    if (value == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (value == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    // bf16p: BF16 rows packed losslessly into 392 bytes (bf16p_codec.cuh). Opt-in.
    if (value == "bf16p") { return KvCacheStorage::Bf16Packed; }
    // sk4v4, sk4v2, sk2v2: pages sealed with a trellis code, N bits a key and M a value. Opt-in.
    if (value == "sk4v4") { return KvCacheStorage::SealedK4V4; }
    if (value == "sk4v2") { return KvCacheStorage::SealedK4V2; }
    if (value == "sk2v2") { return KvCacheStorage::SealedK2V2; }
    // mxfp8: E4M3 values over a power-of-two scale per 32 (Inkling 2's default; Flint, Muse
    // Glimmer and Mistral 5 Nano take it too).
    if (value == "mxfp8") { return KvCacheStorage::Mxfp8; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

// Read at startup, so a missing or malformed file stops the server before the model loads.
std::string read_ui_settings(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument(std::string("--ui-config-file: cannot read ") + path); }
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    nlohmann::json settings;
    try {
        settings = nlohmann::json::parse(text);
    } catch (const nlohmann::json::parse_error& error) {
        throw std::invalid_argument(std::string("--ui-config-file: ") + path + ": " + error.what());
    }
    if (!settings.is_object()) {
        throw std::invalid_argument(std::string("--ui-config-file: ") + path +
                                    " must hold a JSON object");
    }
    return settings.dump();
}

// Spellings of one setting: a later layer's option replaces an earlier layer's other spelling.
constexpr product::SettingAlias kSettingAliases[] = {
    {"device", "devices"},
    {"copies", "devices"},
    {"vram-headroom-mib", "kv-headroom-mib"},
    {"full-draft-head", "lm-head-draft"},
    {"vision-offload", "vision-residency"},
    {"vision-cpu", "vision-residency"},
    {"lora-scaled", "lora"},
    {"control-vector-scaled", "control-vector"},
    {"use-original-prefix-caching", "use-alt-prefix-caching"},
};

// The options that size or shape the context cache, which --no-prefix-reuse removes.
constexpr std::string_view kContextCapacitySettings[] = {
    "device-state-slots", "host-state-slots", "host-kv-mib", "host-cache-mib",
    "context-cache-policy", "release-diverged-checkpoints", "thorough-admission-search",
    "recency-eviction", "value-aware-demote", "kv-lease-growth", "max-private-continuations",
    "max-shared-prefixes", "max-long-anchors-per-continuation", "auto-long-anchors",
    "max-cache-markers-per-request"};

// Options of the router itself; every other option of a router's layers is each model's.
bool router_option(std::string_view argument) {
    return argument == "--models-dir" || argument == "--models-preset" ||
           argument == "--models-max" || argument == "--sleep-idle-seconds" ||
           argument == "--unload-idle-seconds" || argument == "--models-switch-seconds" ||
           argument == "--models-hold-seconds";
}

ServeOptions parse_serve_arguments(bool artifact_given, const std::vector<std::string>& arguments,
                                   std::vector<product::OptionSpan>* spans);

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [options]\n"
           "\n"
           "Serves the OpenAI Responses/Chat Completions and Anthropic Messages APIs.\n" +
           std::string(product::hub::kArtifactReferenceHelp) +
           "  --help, -h                    show this help and exit\n"
           "  --version                     print the build version and exit\n"
           "  --config FILE                 read options from an INI or flat JSON launch file\n"
           "                                (`key = value` lines, docs/cli.md); repeatable,\n"
           "                                each later file and the command line override\n"
           "                                earlier ones; a file's `model` names the artifact\n"
           "  Every switch below also takes a --no- form, which turns it off.\n"
           "\n"
           "MODEL & CONTEXT\n"
           "  --max-context N               logical context ceiling of each request (default\n"
           "                                8192)\n"
           "  --max-concurrency N|auto      requests decoded together, 1..64 (default 1)\n"
           "                                up to 8 if --spec is neither none nor mtp\n"
           "                                (and for the families with an Engine core of\n"
           "                                their own); auto: the most requests whose\n"
           "                                states and --max-context KV windows fit\n"
           "  --prefill-chunk N             prefill chunk in tokens, a multiple of 128\n"
           "                                (default 1024; up to 4096 for one sequence of\n"
           "                                Qwen4 or Flash-Next with every expert on one\n"
           "                                GPU; 4096 for native MoE experts in host\n"
           "                                memory or files; 2048 for DeepSeek-V4.1);\n"
           "                                with an int8 or rk* KV cache a Qwen3.5-core\n"
           "                                model runs the nearby multiple of 128 that\n"
           "                                best fills the GPU's attention waves (up to\n"
           "                                256 more)\n" +
           std::string(ninfer::product::kPrefillTailHelp) +
           std::string(ninfer::product::kIq1mExpertsHelp) +
           std::string(ninfer::product::kBosExpertGuardHelp) +
           "  --decode-rounds-per-prefill N decode rounds after each prefill chunk while\n"
           "                                others generate (0: chunk / 64; 1 alternates)\n"
           "  --peer-prefill-span-chunks N  Qwen4Exp: cap a prefill span at N chunks\n"
           "                                while a short peer prefills (0: off)\n"
           "  --prefill-stall-budget-ms N|round\n"
           "                                cut a prefill step to about N ms, or to about one\n"
           "                                decode round, while others generate (0: the\n"
           "                                whole chunk; default round past\n"
           "                                --max-concurrency 8, else 0; Qwen3.5 family)\n"
           "  --default-max-tokens N        output limit of a request that sets none\n"
           "                                (default: the largest budget that still lets\n"
           "                                every lane be admitted at once, the remaining\n"
           "                                context with one lane)\n"
           "  --model-id ID                 public model name instead of the artifact's\n"
           "                                metadata.name\n"
           "  --chat-template FILE          replace the artifact's chat template at startup\n"
           "  --device N                    CUDA device index (default 0)\n"
           "  --devices A,B,...             one pipeline stage per listed device, 2..8;\n"
           "                                excludes --device\n"
           "  --copies \"A;B,C;...\"         one copy of the model per device list, 2..8, each\n"
           "                                with its own lanes and caches, behind one name; a\n"
           "                                conversation returns to the copy that read it\n"
           "  --stage-layers A,B,...        layers per stage in --devices order (default:\n"
           "                                split by free memory)\n"
           "  --tensor-parallel             the --devices share every layer: GDN heads, KV\n"
           "                                heads, dense FFN rows or MoE experts; head and\n"
           "                                MTP on the first (Qwen3.5-core models;\n"
           "                                the other MoE families divide only their routed\n"
           "                                experts)\n"
           "  --tensor-split A,B,...        relative share of each --devices entry (default:\n"
           "                                by each card's measured bandwidth and free memory)\n" +
           std::string(product::kTensorAttentionHelp) + std::string(product::kExpertPlacementHelp) +
           std::string(product::kTensorParallelTransportHelp) +
           std::string(product::kTensorParallelPartialsHelp) +
           std::string(product::kInvariantAttentionHelp) +
           "  --expert-residency device|host|disk  MoE experts on GPU (default), in pinned\n"
           "                                host memory, or in artifact files\n"
           "  --embedding-residency auto|device|host  token embedding on GPU or in mapped\n"
           "                                pinned host memory, read in place; auto (default):\n"
           "                                host where the hybrid cache sizes the KV pool from\n"
           "                                free memory, nothing drafts and the table is\n"
           "                                untied, on Linux\n"
           "  --expert-cache-mib N|auto     persistent GPU cache (default auto); native Qwen,\n"
           "                                Gemma, Flint and DeepSeek-V4.1 allow 0 (layer\n"
           "                                banks only).\n"
           "                                Flash-Next GGUF caps slots including loans at N MiB.\n"
           "                                Disk slots must hold one full layer call\n" +
           std::string(ninfer::product::kHybridExpertHelp) +
           std::string(ninfer::product::kNgramTableHelp) +
           "  --no-cuda-graph               decode without CUDA Graphs (on by default)\n"
           "  --cuda-graph                  CUDA Graphs also for host or disk experts on\n"
           "                                Windows and WSL2, which decode eagerly by default\n"
           "                                (the Qwen3.8-Flash-Next family keeps its graphs)\n"
           "  --cuda-graph-allowance-mib N  CUDA Graph driver-state allowance taken from the\n"
           "                                KV sizing budget (default 0: computed per\n"
           "                                profile)\n"
           "  --memory-plan                 report the memory this start takes, on every device\n"
           "                                and the host, without reading the weights, and exit\n"
           "  --gpu-clock-floor MHZ         hold the GPUs' graphics clock at MHZ or more while\n"
           "                                requests run, so pipeline stages do not wait at\n"
           "                                idle clocks (needs administrator or root rights)\n"
           "  --device-profile auto|off|calibrate\n"
           "                                per-GPU route profile: auto uses the stored or\n"
           "                                built-in one and calibrates a device that has\n"
           "                                none; off keeps the compiled routes; calibrate\n"
           "                                measures anew (default auto)\n"
           "  --device-profile-path FILE    profile file instead of the user cache\n"
           "  --context-cost-presets FILE   runtime context-cost presets over the\n"
           "                                compiled-in values\n"
           "\n"
           "PRECISION & KERNELS\n"
           "  --fast-prefill-kernel         prefill an int8 or rk* KV cache with the fast\n"
           "                                prompt-attention kernel (FP16 PV per 64-key\n"
           "                                tile), an fp8 cache with its in-register\n"
           "                                dequant kernel, and an nvfp4 cache past\n"
           "                                2048 keys with its FP4 Tensor Core QK\n"
           "                                kernel (Blackwell)\n"
           "  --prefill-cublas              hand wide prefill GEMMs to cuBLAS: a large\n"
           "                                prefill speedup for a small perplexity cost;\n"
           "                                wants a larger --prefill-chunk\n"
           "  --no-prefill-cublas-projections\n"
           "                                with --prefill-cublas or, on Muse Glimmer,\n"
           "                                --fast-prefill, keep the attention and GDN\n"
           "                                input projections off that route\n"
           "  --no-prefill-a8               prefill every projection on the A16 routes\n"
           "                                instead of the integer-activation ones\n"
           "  --fp8-fuse-rmsnorm            fuse attention and MLP norms with FP8 A8 quantization\n"
           "  --fp8-fuse-gated-norm         fuse GDN output norm with FP8 A8 quantization\n"
           "  --ada-fp8                     allow FP8 A8 on Ada for Qwen3.5 and Qwen4Exp\n"
           "                                (requires a build with sm_89). Qwen3.5 requires\n"
           "                                Ada or Blackwell on every rank. Qwen4Exp uses\n"
           "                                A16 on older ranks. Off by default.\n"
           "  --nvfp4-w4a8-int              NVFP4 weights on int8 tensor cores (W4A8),\n"
           "                                prefill and decode alike\n"
           "  --nvfp4-w4a16                 native-FP4 cards: NVFP4 weights on the A16\n"
           "                                routes instead of W4A4 (GGUF NVFP4 experts:\n"
           "                                int8 activations)\n"
           "  --int4-w4a8                   packed INT4 weights (Muse Glimmer INT4): INT8\n"
           "                                activations, one scale a token, as the release was\n"
           "                                trained; default BF16\n"
           "  --fast-prefill                lossy prompt routes past the defaults (Qwen3.5\n"
           "                                core, and Muse Glimmer NVFP4 on Turing and Ampere:\n"
           "                                --prefill-cublas; Muse on Ada: the int8 tensor\n"
           "                                cores. Mistral 5: Q8 dense products\n"
           "                                except on Volta, Turing, A100-class and RTX A6000.\n"
           "                                Experts: E4M3 on Ada and Blackwell, int8 on Ampere).\n"
           "                                Decode keeps its usual routes. Off by\n"
           "                                default\n"
           "  --gguf-shared-scales          lossy: round the activations of GGUF weights' matrix\n"
           "                                products with one scale per 128 values instead of\n"
           "                                one per 32 (faster prompts on Turing and newer).\n"
           "                                Off by default\n"
           "  --mlp-a8-decode               integer-activation MLP gate_up at decode and\n"
           "                                verify widths\n"
           "  --lm-head-q4 | --lm-head-q6   store the output head as Q4 or Q6 while loading\n"
           "                                (Q4 costs +0.69% perplexity, Q6 +0.01%)\n"
           "  --embedding-q4 | --embedding-q6\n"
           "                                store the token embedding as Q4 or Q6 while\n"
           "                                loading\n"
           "  --mtp-experts-q4              Qwen3.6-35B-A3B: store the MTP layer's routed\n"
           "                                experts in the text layers' formats\n"
           "  --gdn-state-fp16              keep the GDN recurrent state in FP16 (halves\n"
           "                                each host state image)\n"
           "  --rope-yarn                   past the model's native window, apply Qwen's\n"
           "                                YaRN at factor max-context / native instead of\n"
           "                                unscaled RoPE\n"
           "  --rope-yarn-factor F          apply YaRN at this fixed factor, 1..4, to every\n"
           "                                position whatever --max-context is (default 1:\n"
           "                                as --rope-yarn decides, or the factor of a model\n"
           "                                released with YaRN, such as Agnes-3.1-Pro)\n"
           "  --rope-scaling-factor F       instead of YaRN, interpolate positions past\n"
           "                                --rope-scaling-original-context linearly by F,\n"
           "                                1..32 (default 1: off)\n"
           "  --rope-scaling-original-context N\n"
           "                                the interpolation threshold (default: the\n"
           "                                model's native window)\n"
           "  --wddm-evictable-budget       Windows builds: budget against dedicated\n"
           "                                memory, committing arenas at startup\n"
           "\n"
           "ROUTER (several models, llama.cpp-compatible; give no artifact path)\n"
           "  --models-dir DIR              serve every model in DIR (and each subdirectory\n"
           "                                holding one) by its file or directory name, with\n"
           "                                the n-gram table beside it\n"
           "  --models-preset FILE          INI presets: [id] sections with model = PATH and\n"
           "                                options without dashes; [*] applies to all\n"
           "  --models-max N                models loaded at once (default 1, 0 = no limit);\n"
           "                                the least recently used idle one sleeps (with\n"
           "                                --model-suspend) or unloads to make room\n"
           "  --no-models-autoload          a request for a model that is not loaded fails\n"
           "                                instead of loading it (?autoload=1 overrides)\n"
           "  --sleep-idle-seconds N        put a model idle for N s to sleep (needs\n"
           "                                --model-suspend); also without a router\n"
           "  --unload-idle-seconds N       unload a model idle for N s\n"
           "  --models-switch-seconds N     after N s without room, the least recently used\n"
           "                                busy model takes no new requests and makes way\n"
           "                                once its own are done (default 30, 0 = never)\n"
           "  --models-hold-seconds N       a model loaded less than N s ago is not made to\n"
           "                                make way (default 60)\n"
           "\n"
           "MODEL SUSPEND\n"
           "  --model-suspend               enable POST /v1/models/{id}/suspend and /resume\n"
           "                                (and /models/unload, /models/load): device memory\n"
           "                                at fixed addresses, released while suspended;\n"
           "                                needs CUDA virtual memory management\n"
           "  --suspend-snapshot M          where suspended state waits: pageable (default;\n"
           "                                host memory only while suspended) or pinned\n"
           "                                (reserved at startup, faster transfers)\n"
           "  --suspend-weights S           resume reads the weights from: artifact\n"
           "                                (default) or host (a host copy taken at suspend:\n"
           "                                weight-sized host memory, resume at bus speed)\n"
           "  --no-auto-resume              a request while suspended fails (503) instead of\n"
           "                                resuming the model (also per suspend request)\n"
           "\n"
           "KV CACHE\n"
            "  --kv-page-budget N            pool every sequence's context-sized KV in N MiB\n"
            "                                (families other than Qwen3.5; default 0:\n"
            "                                separate caches)\n"
            "  --kv-host-vmm                 Muse Glimmer: back global full-attention KV in\n"
            "                                pinned Host VMM; int8/fp8 planes are read\n"
            "                                directly by attention, bf16/fp16 uses VRAM staging\n"
            "                                (one sequence)\n"
           "  --qsa-indexer-dtype fp32|bf16|int8|fp8_e4m3\n"
           "                                Qwen4/Flash-Next: the indexer's pooled keys'\n"
           "                                format (bf16 halves their device memory, int8\n"
           "                                and fp8_e4m3 take a quarter; default fp32)\n"
           "  --kv-capacity N|auto          shared KV capacity in tokens (default auto with\n"
           "                                the hybrid prefix cache, --max-context with the\n"
           "                                checkpoint catalog up to 8 requests, auto past\n"
           "                                them); auto sizes the pool from free memory\n"
           "  --kv-headroom-mib N           memory --kv-capacity auto leaves free (default\n"
           "                                " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "); alias --vram-headroom-mib\n"
           "  --kv-host-mib N|auto          Qwen3.5 family, one device, Linux: extend the KV\n"
           "                                pool past the device by N MiB of pinned host\n"
           "                                memory the GPU reads across the bus (default 0,\n"
           "                                off); auto: enough for every request to reach\n"
           "                                --max-context, within the host's free memory\n"
           "  --kv-dtype T                  KV storage: bf16 (default), int8, fp8, rk8v4,\n"
           "                                rk4v4, rk4v4-e8, rk2v4-e8, nvfp4, k8v4, bf16p,\n"
           "                                sk4v4, sk4v2 or sk2v2;\n"
           "                                fp16: Flash-Next, Gemma 4, Flint and Muse\n"
           "                                Glimmer; mxfp8: Inkling 2 (its default), Flint,\n"
           "                                Muse Glimmer and Mistral 5 Nano\n" +
           std::string(product::kKvResidentHelp) + std::string(product::kLoopKvHelp) +
           std::string(product::kLoopDepthHelp) +
           "\n"
           "CONTEXT CACHE\n"
           "  The hybrid prefix cache is the default. Pipeline --devices, --no-prefix-reuse,\n"
           "  --graft and each checkpoint catalog option below (state slots, host KV,\n"
           "  catalogs, anchors, prefix grid, session keys, cache policies, disk tier, slot\n"
           "  files) select the checkpoint catalog instead; --use-alt-prefix-caching keeps\n"
           "  the hybrid cache over several --devices.\n"
           "  --no-prefix-reuse             disable compatible-prefix caching (on by\n"
           "                                default); excludes the options below\n"
           "  --device-state-slots N        checkpoint states on the device beyond the\n"
           "                                active lanes (default min(max-concurrency,8))\n"
           "  --host-state-slots N          pinned host checkpoint states (default 8)\n"
           "  --host-kv-mib N               pinned host KV in MiB (default 8192)\n"
           "  --host-cache-mib N            one pinned host RAM ceiling instead of the two\n"
           "                                above: host states for every checkpoint the\n"
           "                                capture path creates (at most half), more\n"
           "                                automatic anchors with the headroom, host KV the\n"
           "                                rest; with the hybrid prefix cache the pool KV\n"
           "                                blocks and state snapshots share (default 8192,\n"
           "                                0 keeps the cache on the device); auto: the\n"
           "                                host memory free once the model is loaded, less\n"
           "                                --host-cache-reserve-mib (default 3072), at most\n"
           "                                --host-cache-max-mib and --host-cache-percent of\n"
           "                                the machine's memory\n"
           "  --host-cache-reserve-mib N    with --host-cache-mib auto: host memory left free\n"
           "                                for what grows after startup (default 3072)\n"
           "  --host-cache-max-mib N        with --host-cache-mib auto: the largest budget\n"
           "  --host-cache-percent N        with --host-cache-mib auto: the largest budget as\n"
           "                                a percentage of the machine's memory\n"
           "  --stable-prefill              Flash-Next family: reuse only complete text prompt\n"
           "                                chunks and run them independently (default off)\n"
           "  --host-cache-sharing          every family but Qwen3.5's core: a conversation's\n"
           "                                later host images take the pages an earlier one\n"
           "                                saved and copy only the rest (default on;\n"
           "                                --no-host-cache-sharing keeps whole copies)\n"
           "  --max-private-continuations N private continuation catalog (default 2x\n"
           "                                max-concurrency)\n"
           "  --max-shared-prefixes N       shared stable-prefix catalog (default\n"
           "                                max(max-concurrency,7))\n"
           "  --max-long-anchors-per-continuation N\n"
           "                                long anchors kept per continuation (default 2, 4\n"
           "                                with --auto-long-anchors)\n"
           "  --auto-long-anchors           anchor up to that many message boundaries of\n"
           "                                every request, so a request that rewrites\n"
           "                                earlier history resumes from the nearest anchor\n"
           "                                instead of root (off)\n"
           "  --branch-anchors              anchor a request where its prompt stops matching\n"
           "                                a retained conversation, when no checkpoint lies\n"
           "                                near that depth, so the next request diverging\n"
           "                                there resumes from it (off)\n"
           "  --no-endpoint-anchors         do not keep the endpoint a request resumes and\n"
           "                                extends as a long anchor; a later request that\n"
           "                                diverges there (another reply, an edited last\n"
           "                                message) then re-prefills the conversation (kept)\n"
           "  --long-anchor-spacing N       with --auto-long-anchors, minimum tokens between\n"
           "                                anchors, doubling per anchor back from the\n"
           "                                prompt end (default 1024; 0 anchors every\n"
           "                                boundary)\n"
           "  --progress-anchor-tokens N    anchor every prompt at each multiple of N tokens,\n"
           "                                so a client that cancels a long prefill and\n"
           "                                retries resumes from the deepest anchor instead\n"
           "                                of token zero (default 16384; 0 disables;\n"
           "                                otherwise at least 256)\n"
           "  --max-cache-markers-per-request N\n"
           "                                client cache markers one request may carry\n"
           "                                (default 4)\n"
           "  --auto-prefix-grid            offer shared candidates on a token grid, so\n"
           "                                callers whose prompts start alike share a prefix\n"
           "                                without a client hint; a grid frontier is\n"
           "                                published once two callers ask for it\n"
           "  --derive-session-keys         give a request without a session key one derived\n"
           "                                from its instructions and first user message,\n"
           "                                so the conversation keeps a session lineage\n"
           "                                and live-session retention (default off)\n"
           "  --context-cache-policy default|rolling\n"
           "                                rolling: a capture that extends a resident\n"
           "                                checkpoint inherits its demand, for one\n"
           "                                conversation whose prompt only grows\n"
           "  --release-diverged-checkpoints\n"
           "                                a conversation's private checkpoint that its\n"
           "                                next prompt diverges from keeps no value and\n"
           "                                goes first\n"
           "  --thorough-admission-search   search up to 250 ms for a new request's reuse\n"
           "                                plan even while others decode (otherwise 10 ms),\n"
           "                                longer for a costly request, exploring every\n"
           "                                eligible option\n"
           "  --recency-eviction            under pressure give up the least recently used\n"
           "                                owners first, only as many as needed, and demote\n"
           "                                kept ones to Host\n"
           "  --value-aware-demote          under pressure prefer evicting the conversations\n"
           "                                cheapest to rebuild and demoting the costliest\n"
           "  --kv-lease-growth             reserve a 4096-token output window and extend it\n"
           "                                instead of the whole max_tokens budget; an answer\n"
           "                                the pool cannot extend ends with length (default\n"
           "                                on past eight requests at once)\n"
           "  --concurrent-prefill          admit requests to free lanes during prefill\n"
           "                                on Qwen3.5-core models (default on)\n"
           "  --no-concurrent-prefill       wait until active prompts finish prefill unless\n"
           "                                their last chunks can share a pass\n"
           "  --disk-kv-path DIR            disk tier: evicted continuations write their KV\n"
           "                                and states there, per artifact and profile, and\n"
           "                                survive restarts\n"
           "  --disk-kv-gib N               disk tier budget (default 64)\n"
           "  --disk-kv-restore             seed a new request's matching prefix from the\n"
           "                                disk tier\n"
           "  --disk-kv-directstorage       read restores through DirectStorage (Windows\n"
           "                                builds with NINFER_DIRECTSTORAGE)\n"
           "  --slot-save-path DIR          enable POST /slots/{id}?action=save|restore|erase,\n"
           "                                which writes a retained session to a file in DIR\n"
           "                                or restores one from it\n"
           "  --auto-save-evicted           write a retained session back to the slot file it\n"
           "                                was last saved to or restored from before an\n"
           "                                involuntary eviction destroys it (needs\n"
           "                                --slot-save-path)\n"
           "  --use-alt-prefix-caching      the hybrid prefix cache, the default:\n"
           "                                content-addressed KV blocks and sparse state\n"
           "                                snapshots; free VRAM becomes block cache and\n"
           "                                --host-cache-mib sizes the Host tier; named, it\n"
           "                                rejects a catalog option instead of yielding\n"
           "  --use-original-prefix-caching the checkpoint catalog instead of the hybrid\n"
           "                                prefix cache\n"
           "  --device-snapshot-slots N     hybrid: device state snapshot slots (default\n"
           "                                min(concurrency,8) + 2, lowered as far as one\n"
           "                                when the KV capacity would not fit beside them;\n"
           "                                a given count is kept)\n"
           "  --cache-taps-per-request N    hybrid: new prefill snapshots per request\n"
           "                                (default 8; 2 without a Host tier)\n"
           "  --cache-tap-ladder N          hybrid: ladder base in tokens for history\n"
           "                                snapshots (default 4096; max(4096, 2x N) with\n"
           "                                --prefill-chunk N)\n"
           "  --cache-tap-min-gap N         hybrid: minimum tokens between ladder snapshots\n"
           "                                (default 1024; max(1024, N) with --prefill-chunk N)\n"
           "  --prefix-cache-file PATH      hybrid: restore the Host tier from PATH at\n"
           "                                startup when this binary wrote it for the same\n"
           "                                artifact and KV format, and save it there when\n"
           "                                the server stops (Ctrl+C twice) (default off);\n"
           "                                Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and\n"
           "                                Flash-Next save their own context caches, also\n"
           "                                beside the checkpoint catalog's options\n"
           "\n"
           "SPECULATIVE DECODING\n"
           "  --spec none|mtp|dmtp|dflash|dflash2|dspark|dspine\n"
           "                                speculative decoding backend (default, where the\n"
           "                                artifact has the drafter: dflash2 with 4 drafts\n"
           "                                for Flash-Next with host experts, or with device\n"
           "                                experts and one slot; mtp with 3 for those over\n"
           "                                pipeline stages or with only the MTP block, and\n"
           "                                for Edge0 with host experts or, with one slot,\n"
           "                                device experts or disk experts on a GPU of 40 GiB\n"
           "                                or more; mtp with 6 for Qwen4-35B-A3B and Gemma 4\n"
           "                                26B-A4B; with one slot mtp or dspark with 7 for\n"
           "                                Gemma 4 31B (3 on Volta and Turing) and mtp\n"
           "                                with 2 for Mistral 5 Nano; dspark with 3 adapting\n"
           "                                for Inkling 2, with device experts up to 8 slots;\n"
           "                                dspark for DeepSeek-V4.1 up to 2 slots; dflash2\n"
           "                                for Muse Glimmer with its drafter up to 8 slots\n"
           "                                (7 drafts on Volta and newer GPUs, 4 where one is\n"
           "                                older; with GGUF blocks 1..15 adapting on a single\n"
           "                                Ampere or newer GPU, 3 on a single older one, 4 on\n"
           "                                several); on Volta and newer GPUs dflash2 or mtp\n"
           "                                for Qwen3.8-27B and mtp for Qwen3.6-35B-A3B, 1..3\n"
           "                                adapting with 2 to 8 slots),\n"
           "                                else none; dspark: the release's\n"
           "                                DSpark drafter\n"
           "                                (DeepSeek-V4.1, Inkling 2); dflash2 on Inkling 2:\n"
           "                                incoai's DFlash2 drafter; dflash and dspark on\n"
           "                                the Gemma 4 31B: the artifact's DFlash or DSpark\n"
           "                                drafter;\n"
           "                                dmtp: Qwen4-35B-A3B MTP and 1..6 more drafts\n"
           "                                (7 total by default); dspine: DSpine)\n"
           "  --draft-model PATH            DMTP or DSpine drafter artifact trained for\n"
           "                                this model\n"
           "  --solospec-adapter DIR        solospec: the SoloSpec adapter directory with\n"
           "                                adapter.lora and the LiteTree runtime files\n"
           "  --draft-tokens N              drafts per round, 1..15 (Flash-Next dflash2: 1..7;\n"
           "                                Inkling 2 dflash2: 1..7, 7 the default;\n"
           "                                Muse Glimmer with --spec dflash2: up to 15,\n"
           "                                the block less one by default;\n"
           "                                dspark: up to its block of 5, the default, 7 for\n"
           "                                Inkling 2; Gemma 4 dflash and dspark: 1..7;\n"
           "                                dspine: up to its block less one, 7 for Gemma 4,\n"
           "                                Flint and DeepSeek-V4.1)\n"
           "  --batch-draft-tokens A,B,...  Muse DFlash2: the most drafts a request in a round of\n"
           "                                two requests, of three and so on, the last for more\n"
           "                                (0..15; --draft-tokens by default)\n"
           "  --draft-tree N                Muse DFlash2: 1..31 nodes (one slot, F16 KV, greedy)\n"
           "  --draft-gemv-order            Muse DFlash2: keep single-token NVFP4 sums during\n"
           "                                verification (one GPU and slot, F16 KV, slower)\n"
           "  --no-draft-probes             Muse DFlash2 with one slot: skip timed switches\n"
           "                                to plain decode (requires fixed draft width)\n"
           "  --draft-min-joint-p P         Muse DFlash2, one slot: stop after cumulative\n"
           "                                confidence falls to P or below (0..1)\n"
           "  --draft-kv-dtype bf16|f16|int8  the masked drafter's own KV precision\n"
           "                                (default int8; bf16 and f16 keep more precision)\n"
           "  --mtp-kv-dtype bf16|fp8|int8  the MTP layer's own KV precision\n"
           "                                (default fp8, the upstream draft choice)\n"
           "  --draft-min-p P               draft probability floor 0..1 for Flash-Next MTP,\n"
           "                                DFlash2 and DSpine; Gemma 4 MTP, DSpark and\n"
           "                                DSpine; Flint and DeepSeek-V4.1 DSpine;\n"
           "                                Inkling 2 DSpark, DFlash2 and DSpine;\n"
           "                                Muse Glimmer DFlash2 and\n"
           "                                Mistral 5 Nano MTP. Verify through the first\n"
           "                                draft at or below P. Default 0 with --spec, 0.5\n"
           "                                for automatic Flash-Next MTP, Inkling 2 DSpark\n"
           "                                and Nano MTP with RAM or disk experts\n"
           "                                (0.8 on Turing), 0.7 for automatic DFlash2 and\n"
           "                                the seven drafts of Gemma 4 31B, 0.9\n"
           "                                for automatic MTP of six drafts (Qwen4-35B-A3B,\n"
           "                                Gemma 4 26B-A4B).\n"
           "  --draft-confidence C          dspark: verify drafts while their confidence is\n"
           "                                at least C, 0..1 (default 0.5, or 0.7 with disk\n"
           "                                experts mostly outside the GPU cache; 0 keeps\n"
           "                                every draft)\n"
           "  --draft-experts N             dspark: each drafter block keeps its N most routed\n"
           "                                experts on the GPU, 3..128 (0 keeps all; default 64\n"
           "                                with the STQ drafter and host or disk experts,\n"
           "                                else all)\n"
           "  --lm-head-draft               draft with the optimized proposal head, which\n"
           "                                the artifact must store (the default when it does)\n"
           "  --full-draft-head             draft with the full output head even when the\n"
           "                                artifact stores a proposal head\n"
           "  --adaptive-mtp                each MTP round verifies 3..--draft-tokens\n"
           "                                drafts, the width the drafts' measured survival\n"
           "                                and round cost favor; greedy output is unchanged;\n"
           "                                with DFlash, DFlash2 or DSpine (Qwen3.5-core\n"
           "                                models) a round drafts and verifies\n"
           "                                --draft-tokens or half of them; with DSpark or\n"
           "                                DFlash2 on Inkling 2 a lone request's round takes\n"
           "                                1..--draft-tokens drafts\n"
           "  --mtp-attention-window auto|N the MTP draft head attends to its first 64 keys\n"
           "                                and the newest N before its query, not the\n"
           "                                whole history; verification is unchanged; 0\n"
           "                                reads the whole history (default auto: Qwen3.5-\n"
           "                                core models the newest 4096 from position 32768)\n"
           "  --ngram-draft-tokens N        copy up to N tokens (1..63) per round from\n"
           "                                earlier prompt, tool-result or output text,\n"
           "                                verified alongside --spec; on with 15 whenever\n"
           "                                --spec is set, 0 disables it, above 15 needs\n"
           "                                --max-concurrency 1\n"
           "  --ngram-min-match N           shortest match a copy is drawn from, 4..64\n"
           "                                (default 12)\n"
           "  --ngram-archive-mib N         keep finished requests' copy sources in RAM for\n"
           "                                later requests naming the same\n"
           "                                X-NInfer-Draft-Session (default 0: off)\n"
           "  --ngram-session-mib N         per-session share of that archive (default 128)\n"
           "  --ngram-native-sessions       also recognize the session identities Kilo,\n"
           "                                Codex and Claude send\n"
           "  --lookup-ngram N              context-lookup drafting: the last N tokens are\n"
           "                                matched against the sequence so far and what\n"
           "                                followed is proposed, alone (Flint, Hy4-Flash,\n"
           "                                DeepSeek-V4.1, Inkling 2, Mistral 5 Nano) or\n"
           "                                where the drafter's proposal would be (default\n"
           "                                0: off; without --spec 8 on Flint, beside the\n"
           "                                MTP of Qwen4-35B-A3B, Gemma 4 26B-A4B and\n"
           "                                Mistral 5 Nano, beside Muse Glimmer's DFlash2\n"
           "                                and, for table rows alone, Inkling 2's DSpark and\n"
           "                                Flash-Next's drafters)\n"
           "  --lookup-draft-tokens N       drafts a context lookup proposes a round, apart\n"
           "                                from --draft-tokens: 1..63 on Flash-Next's family\n"
           "                                (past 15 with device-resident GGUF experts on\n"
           "                                one device), 1..127 on Muse Glimmer (1..63 with\n"
           "                                sealed KV, above 15 may extend DFlash2), 1..7\n"
           "                                on other families\n"
           "                                (default 31 on a wide route, 7 elsewhere, 3 on\n"
           "                                Inkling 2, DeepSeek-V4.1 and Hy4-Flash; for the\n"
           "                                next rows of a table 31 on Muse Glimmer, 7 on\n"
           "                                those three)\n"
           "\n"
           "VISION (off by default)\n"
           "  --vision                      accept images and video and load the Vision GPU\n"
           "                                allocations\n"
           "  --vision-residency auto|resident|overlay|cpu\n"
           "                                overlay keeps the Vision tower in host memory\n"
           "                                and borrows device memory per image (alias\n"
           "                                --vision-offload); cpu runs it on CPU threads\n"
           "                                with no device Vision memory, and caps\n"
           "                                --vision-max-merged at 256 unless given; auto\n"
           "                                (the default) is overlay with the routed\n"
           "                                experts off the device, resident otherwise\n"
           "  --vision-cpu                  --vision with --vision-residency cpu\n"
           "  --no-vision-embedding-cache   encode repeated images and videos again instead\n"
           "                                of keeping the tower's output in the media\n"
           "                                cache (default: kept)\n"
           "  --vision-adaptive-video       opt-in Qwen4/Flash-Next video geometry\n"
           "                                (default off; preserves frame sampling)\n"
           "  --vision-max-merged N         merged tokens of one media item, 64..16384\n"
           "                                (default 16384); larger media is downscaled\n"
           "  --media-cache-mib N           retained prepared media (default 1024; 0\n"
           "                                disables)\n"
           "  --media-urls SIZE             fetch the HTTP(S) image and video URLs of\n"
           "                                requests, each up to SIZE (512K, 20M; at most\n"
           "                                256M); default 0 refuses every URL\n"
           "  --media-live-mib N            all live prepared media payloads, and so one\n"
           "                                request's (default 2048)\n"
           "  --media-preprocess-threads N  media preprocessing workers (default 0: auto, at\n"
           "                                most 16)\n"
           "\n"
           "SAMPLING & THINKING\n"
           "  --temperature F               0 or more\n"
           "  --top-p F                     0..1\n"
           "  --top-k N                     0..64\n"
           "  --min-p F                     0..1\n"
           "  --presence-penalty F          any finite value\n"
           "  --frequency-penalty F         any finite value\n"
           "  --seed N                      seed of a request that sets none (default: fresh\n"
           "                                per request)\n"
           "  --greedy                      force temperature 0 (exact argmax)\n"
           "  --gumbel-sampling             draw sampled tokens by Gumbel-max over keyed\n"
           "                                noise, and MTP-style and DSpark drafts as the\n"
           "                                drafter's draws under the same noise: other\n"
           "                                tokens than the default draw for the same seed\n"
           "                                (default off)\n"
           "  --post-thinking               sample a thinking request's answer with the\n"
           "                                post-thinking preset (temperature 0.2) from the\n"
           "                                token after its reasoning closes (default off;\n"
           "                                a request opts in with a post_thinking object)\n"
           "  --post-thinking-temperature F 0 or more; implies --post-thinking\n"
           "  --post-thinking-top-p F       0..1; implies --post-thinking\n"
           "  --post-thinking-top-k N       0..64; implies --post-thinking\n"
           "  --post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]\n"
           "                                the same fields in one flag\n"
           "  --no-thinking                 disable thinking by default\n"
           "  --preserve-thinking           retain closed-turn assistant reasoning in later\n"
           "                                prompts\n"
           "  --default-thinking-budget N   cap model-origin thinking of thinking requests;\n"
           "                                control tokens count toward the output limit\n"
           "  --thinking-answer-reserve N   output tokens a thinking request keeps for its\n"
           "                                answer, whatever its budget, at most a third of\n"
           "                                its output limit: reasoning still open there closes\n"
           "                                as at a budget (default 512; 0: off)\n"
           "  --thinking-budget-message TEXT\n"
           "                                notice a request gets at its thinking budget;\n"
           "                                the canonical </think> close is appended when\n"
           "                                missing\n"
           "  --reasoning-loop off|stop|conclude\n"
           "                                every 512 thinking tokens, test whether the\n"
           "                                thinking repeats whole passages; stop ends the\n"
           "                                reply as length, conclude closes the thinking\n"
           "                                and lets the model answer (default off)\n"
           "  --default-reasoning-effort E  none, off, minimal, low, medium, high, xhigh or max\n"
           "                                for requests that set no effort and keep\n"
           "                                thinking on\n"
           "\n"
           "PROMPT GRAFTS\n"
           "  --graft NAME=PATH             load a phantom-kv graft (a safetensors container\n"
           "                                with a .json sidecar beside it); a request\n"
           "                                selecting it with \"graft\": \"NAME\" runs as if\n"
           "                                the graft's hidden turn preceded its own\n"
           "                                messages; repeatable\n"
           "  --default-graft NAME          apply a loaded graft to every request that names\n"
           "                                none; a request opts out with \"graft\": \"\"\n"
           "\n"
           "STEERING (a request's \"lora\": [{\"id\": N, \"scale\": S}] sets its scales)\n" +
           std::string(product::kSteeringHelp) +
           "  Send \"lora\": [] to disable all adapters for one request. The X-NInfer-LoRA\n"
           "  response header lists the active adapters and their scales.\n"
           "\n"
           "API BEHAVIOR\n"
           "  --structured-output           enforce response formats (JSON, JSON Schema,\n"
           "                                regex, choice, GBNF) and strict tool arguments;\n"
           "                                reserves the grammar masks and adds a grammar\n"
           "                                stage to every DFlash round\n"
           "  --strict-tools off|unset|all  tools that are strict without strict: true in their\n"
           "                                definition: unset takes those without strict, all\n"
           "                                also those with strict: false, for clients that\n"
           "                                send it on every tool; needs --structured-output\n"
           "                                (default: off)\n"
           "  --banned-script NAME          a Unicode script (Han, Hiragana, Katakana,\n"
           "                                Hangul, CJK, ...) whose letters the reply to a\n"
           "                                request without banned_scripts never contains;\n"
           "                                repeatable; needs --structured-output\n"
           "  --unconstrained-response-format\n"
           "                                without --structured-output, generate such a\n"
           "                                request unconstrained instead of refusing it\n"
           "  --no-structured-output-instruction\n"
           "                                keep a constrained request's messages as sent,\n"
           "                                without the format instruction; the grammar\n"
           "                                alone enforces the format\n"
           "  --prompt-logprobs             score the prompt of a /v1/completions request\n"
           "                                with echo and logprobs: each prompt token's\n"
           "                                log probability and top alternatives; such a\n"
           "                                prompt runs whole, in steps of 256 tokens\n"
           "  --assistant-prefill           continue a Chat Completions request's trailing\n"
           "                                assistant message in place, as /v1/messages\n"
           "                                does; needs thinking disabled\n"
           "  --lenient-assistant-history   accept Responses assistant text or reasoning\n"
           "                                after calls and render it before the calls.\n"
           "                                Retain a summary or another server's\n"
           "                                encrypted_content without raw reasoning_text\n"
           "                                as input metadata only\n"
           "  --lenient-image-detail        read an OpenAI image detail other than auto, low\n"
           "                                or high as auto instead of refusing the request\n"
           "  --usage-chunk-choice          give the streamed usage chunk a zero-delta\n"
           "                                choice, for strict parsers that reject\n"
           "                                choices:[]\n"
           "  --decision-max-cot-share F    cap the share of recent decisions that may\n"
           "                                escalate to reasoning (0..1, or off; default\n"
           "                                uncapped)\n"
           "  --decision-cot-window N       sliding window of decisions for\n"
           "                                --decision-max-cot-share (0: all decisions\n"
           "                                since start; default 1000)\n"
           "\n"
           "NETWORK & LIMITS\n"
           "  --host H                      listen address (default 127.0.0.1)\n"
           "  --port N                      listen port (default 8080)\n"
           "  --stats-port N                also serve /health, /stats, /v1/load and /metrics\n"
           "                                on port N with a worker of their own (default off)\n"
           "  --api-key KEY                 require this bearer or x-api-key value (default:\n"
           "                                none)\n"
           "  --admin-token KEY             the admin credential; enables the admin routes, of\n"
           "                                which POST /shutdown, the HTTP form of the Ctrl+Break\n"
           "                                graceful stop, is the first; the request must carry "
           "it\n"
           "                                as a bearer or x-api-key (default: off)\n"
           "  --cors                        send permissive CORS headers for browser clients\n"
           "  --no-webui                    do not serve a WebUI built in with\n"
           "                                NINFER_WEBUI_DIR on GET /\n"
           "  --webui-mcp-proxy             relay the WebUI's MCP traffic at /cors-proxy to\n"
           "                                http and https targets; it reaches any host, so\n"
           "                                only on a trusted bind\n"
           "  --ui-config-file PATH         JSON object of WebUI settings that /props reports\n"
           "                                as ui_settings, the WebUI's defaults (MCP servers\n"
           "                                among them)\n"
           "  --max-request-mib N           request body limit, enforced before parsing\n"
           "                                (default 384)\n"
           "  --max-pending-requests N      requests waiting for admission (default\n"
           "                                max(16, max-concurrency)); 0 refuses a request past\n"
           "                                max-concurrency at once\n"
           "  --pending-timeout-ms N        preparation-plus-admission wait (default 600000)\n"
           "  --recover-invariant-failures  on a broken internal invariant, fail the active\n"
           "                                requests and keep serving the queue instead of\n"
           "                                failing the engine\n"
           "  --response-store-max-records N\n"
           "                                retained Responses objects (default 1024)\n"
           "  --response-store-max-mib N    Responses state budget (default 256)\n"
           "\n"
           "LOGGING\n"
           "  --request-log-jsonl FILE      append full-precision server and request records\n"
           "  --request-log-max-mib N       rotate the request log at N MiB (default 0: one\n"
           "                                unbounded file)\n"
           "  --request-log-keep N          rotated request logs kept (default 4)\n"
           "  --log-stats-interval-ms N     throughput report interval (default 5000; 0\n"
           "                                disables)\n"
           "  --log-level L                 trace, debug, info (default), warning, error,\n"
           "                                critical or off\n"
           "  --log-colours on|off          colour the console log's levels and statistics\n"
           "                                (default: levels on a console, statistics off)\n"
           "  --log-stats-panel on|off|graph\n"
           "                                pin session statistics beneath the console log on\n"
           "                                an interactive terminal; graph adds live prefill/\n"
           "                                decode bars and sparklines (default off)\n"
           "\n"
           "NOTES\n"
           "  Sampler defaults come from the loaded model and the resolved thinking mode;\n"
           "  server flags and request fields override individual values.\n"
           "  context cache defaults: device-state=min(max-concurrency,8), private=2x\n"
           "  concurrency, shared=max(max-concurrency,7), anchors=2 (4 with\n"
           "  --auto-long-anchors), Host state=8 slots, Host KV=8192 MiB.\n";
}

// "1,2,3" selects the ordered devices the model's pipeline stages run on; the first also holds the
// embedding, head and round state. One entry is accepted and is equivalent to --device. The engine
// validates matching compute capability at startup; this only parses the shape.
constexpr std::size_t kMaximumDevices = 8;
std::vector<int> parse_device_list(std::string_view value) {
    std::vector<int> devices;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::string_view piece =
            value.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                                : comma - start);
        if (piece.empty()) { throw std::invalid_argument("--devices entries must not be empty"); }
        const std::string entry(piece);
        devices.push_back(parse_nonnegative_int(entry.c_str(), "devices"));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (devices.empty() || devices.size() > kMaximumDevices) {
        throw std::invalid_argument("--devices takes between one and " +
                                    std::to_string(kMaximumDevices) + " CUDA device ids");
    }
    // Repeated ids are deliberately permitted: they put several stages on one card, which saves no
    // memory but exercises the whole split path on a single-GPU machine.
    return devices;
}

// "0;1,2": one copy of the model on device 0 and one on devices 1 and 2.
std::vector<std::string> parse_copies(std::string_view value) {
    std::vector<std::string> copies;
    std::vector<int> seen;
    for (;;) {
        const std::size_t end = value.find(';');
        copies.emplace_back(value.substr(0, end));
        for (const int device : parse_device_list(copies.back())) {
            if (std::find(seen.begin(), seen.end(), device) != seen.end()) {
                throw std::invalid_argument("--copies names device " + std::to_string(device) +
                                            " twice");
            }
            seen.push_back(device);
        }
        if (end == std::string_view::npos) { break; }
        value.remove_prefix(end + 1);
    }
    if (copies.size() < 2 || copies.size() > kMaximumDevices) {
        throw std::invalid_argument("--copies takes between two and " +
                                    std::to_string(kMaximumDevices) +
                                    " device lists separated by ';'");
    }
    return copies;
}

// "30,34": the layers each pipeline stage owns, one count per device in --devices. Whether they add
// up to the model's layers is checked when the model loads; this only parses the shape.
std::vector<std::uint32_t> parse_stage_layers(std::string_view text) {
    std::vector<std::uint32_t> counts;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string_view piece =
            text.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                               : comma - start);
        if (piece.empty()) { throw std::invalid_argument("--stage-layers entries must not be empty"); }
        const std::string entry(piece);
        const int count = parse_nonnegative_int(entry.c_str(), "stage-layers");
        if (count == 0) { throw std::invalid_argument("--stage-layers counts must be positive"); }
        counts.push_back(static_cast<std::uint32_t>(count));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return counts;
}

namespace {

// The options after the artifact path, as one list. With `spans` it only splits them into options
// (product::parse_layered); without, it also validates them together.
ServeOptions parse_serve_arguments(bool artifact_given, const std::vector<std::string>& arguments,
                                   std::vector<product::OptionSpan>* spans) {
    ServeOptions options;
    bool kv_capacity_explicit         = false;
    bool device_explicit              = false;
    bool context_capacity_explicit    = false;
    bool host_state_slots_explicit    = false;
    bool host_kv_mib_explicit         = false;
    bool host_cache_budget_explicit   = false;
    bool host_cache_reserve_explicit  = false;
    bool long_anchor_spacing_explicit = false;
    bool ngram_width_explicit         = false;
    bool draft_width_explicit = false;
    bool spec_explicit                = false;
    bool kv_dtype_explicit            = false;
    bool kvmem_prefill_window_explicit = false;
    bool vision_max_merged_explicit   = false;
    std::optional<std::size_t> kv_headroom_mib;
    kvmem::CliOptions kvmem_memory;
    // Last flag seen that belongs to only one prefix-cache mode, for the cross-mode error.
    const char* legacy_cache_flag  = nullptr;
    const char* hybrid_option_flag = nullptr;
    bool original_cache_selected   = false;
    bool hybrid_cache_selected     = false;
    product::OptionSpanRecorder recorder(spans);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        recorder.begin(i);
        const std::string arg    = arguments[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= arguments.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return arguments[i].c_str();
        };
        // One `if` per option, each ending in `continue`, not an `else if` chain: MSVC nests each
        // `else if` one block deeper and stops compiling at 128 (C1061).
        if (arg == "--host") {
            options.host = require_value("--host");
            continue;
        }
        if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
            continue;
        }
        if (arg == "--stats-port") {
            options.stats_port = parse_nonnegative_int(require_value("--stats-port"), "stats-port");
            continue;
        }
        if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
            continue;
        }
        if (arg == "--admin-token") {
            options.admin_token = require_value("--admin-token");
            if (options.admin_token.empty()) {
                throw std::invalid_argument("--admin-token must not be empty");
            }
            continue;
        }
        if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
            continue;
        }
        if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
            continue;
        }
        if (arg == "--kv-page-budget") {
            options.kv_page_budget_mib = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-page-budget"), "kv-page-budget"));
            continue;
        }
        if (arg == "--kv-host-vmm") {
            options.muse_kv_host_vmm = true;
            continue;
        }
        if (arg == "--kvmem-recall-strategy") {
            const std::string value = require_value("--kvmem-recall-strategy");
            if (value == "legacy") { options.kvmem.recall_strategy = KvmemRecallStrategy::Legacy; }
            else if (value == "layerwise") { options.kvmem.recall_strategy = KvmemRecallStrategy::Layerwise; }
            else { throw std::invalid_argument("--kvmem-recall-strategy must be legacy or layerwise"); }
            continue;
        }
        if (arg == "--qsa-indexer-dtype") {
            const auto dtype = parse_qsa_indexer_dtype(require_value("--qsa-indexer-dtype"));
            if (!dtype) {
                throw std::invalid_argument(
                    "--qsa-indexer-dtype must be fp32, bf16, int8 or fp8_e4m3");
            }
            options.qsa_indexer_dtype = *dtype;
            continue;
        }
        if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
            continue;
        }
        if (arg == "--kvmem-query-replay-max-tokens") {
            options.kvmem.query_replay_max_tokens =
                kvmem::CliOptions::integer(arg, require_value(arg.c_str()), 1);
            continue;
        }
        if (arg == "--kvmem-query-max-tokens") {
            options.kvmem.query_max_tokens =
                kvmem::CliOptions::integer(arg, require_value(arg.c_str()), 1);
            continue;
        }
        if (arg == "--kvmem-keep" || arg == "--kvmem-pin-answer") {
            options.kvmem.keep = true;
            continue;
        }
        if (arg == "--kvmem-prefill-window") {
            options.kvmem.prefill_window_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value(arg.c_str()), "kvmem-prefill-window"));
            kvmem_prefill_window_explicit = true;
            continue;
        }
        if (arg == "--kvmem-query-source") {
            const std::string value = require_value(arg.c_str());
            if (value == "user") options.kvmem.query_source = KvmemQuerySource::User;
            else if (value == "action") options.kvmem.query_source = KvmemQuerySource::Action;
            else if (value == "auto") options.kvmem.query_source = KvmemQuerySource::Auto;
            else throw std::invalid_argument("invalid kvmem-query-source: " + value);
            continue;
        }
        if (arg == "--draft-kv-dtype") {
            const std::string value = require_value(arg.c_str());
            if (value == "bf16") options.kvmem.draft_kv_storage = KvCacheStorage::BFloat16;
            else if (value == "f16") options.kvmem.draft_kv_storage = KvCacheStorage::Float16;
            else if (value == "int8") options.kvmem.draft_kv_storage = KvCacheStorage::Int8Group64;
            else throw std::invalid_argument("invalid draft-kv-dtype: " + value);
            continue;
        }
        if (arg == "--mtp-kv-dtype") {
            const std::string value = require_value(arg.c_str());
            if (value == "bf16") options.mtp_kv_storage = KvCacheStorage::BFloat16;
            else if (value == "fp8") options.mtp_kv_storage = KvCacheStorage::Fp8E4M3Row256;
            else if (value == "int8") options.mtp_kv_storage = KvCacheStorage::Int8Group64;
            else throw std::invalid_argument("invalid mtp-kv-dtype: " + value);
            continue;
        }
        if (kvmem_memory.parse(arg, require_value)) continue;
        if (arg == "--kvmem-verify-transfers") {
            options.kvmem.verify_transfers = true;
            continue;
        }
        if (arg == "--kv-dspine-f16") {
            options.kvmem.dspine_f16_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-dspine-f16"), "kv-dspine-f16"));
            options.kvmem.dspine_f16_explicit = true;
            continue;
        }
        if (arg == "--kv-headroom-mib" || arg == "--vram-headroom-mib") {
            // --vram-headroom-mib is the Wallawalla47 fork's name for the same headroom.
            const std::uint64_t mib = parse_u64(require_value(arg.c_str()), arg.c_str() + 2);
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument(arg + " is out of range");
            }
            kv_headroom_mib = static_cast<std::size_t>(mib);
            continue;
        }
        if (arg == "--kv-host-mib") {
            const std::string value = require_value("--kv-host-mib");
            if (value == "auto") {
                options.kv_host_tier = KvHostTier{.bytes = 0, .automatic = true};
                continue;
            }
            const std::uint64_t mib = parse_u64(value.c_str(), "kv-host-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--kv-host-mib is out of range");
            }
            options.kv_host_tier = KvHostTier{.bytes = static_cast<std::size_t>(mib << 20)};
            continue;
        }
        if (arg == "--max-concurrency") {
            const std::string value = require_value("--max-concurrency");
            options.max_concurrency_auto = value == "auto";
            options.max_concurrency =
                options.max_concurrency_auto
                    ? kMaximumConcurrency
                    : static_cast<std::uint32_t>(
                          parse_nonnegative_int(value.c_str(), "max-concurrency"));
            continue;
        }
        if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
            options.max_pending_requests_given = true;
            continue;
        }
        if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
            continue;
        }
        if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
            continue;
        }
        if (arg == "--decode-rounds-per-prefill") {
            options.decode_rounds_per_prefill = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--decode-rounds-per-prefill"), "decode-rounds-per-prefill"));
            if (options.decode_rounds_per_prefill > 4096) {
                throw std::invalid_argument("--decode-rounds-per-prefill must be in [0,4096]");
            }
            continue;
        }
        if (arg == "--peer-prefill-span-chunks") {
            options.peer_prefill_span_chunks = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--peer-prefill-span-chunks"), "peer-prefill-span-chunks"));
            if (options.peer_prefill_span_chunks > 8) {
                throw std::invalid_argument("--peer-prefill-span-chunks must be in [0,8]");
            }
            continue;
        }
        if (arg == "--prefill-stall-budget-ms") {
            const std::string value = require_value("--prefill-stall-budget-ms");
            if (value == "round") {
                options.prefill_stall_budget_ms    = 0;
                options.prefill_stall_round_budget = true;
                continue;
            }
            options.prefill_stall_budget_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(value.c_str(), "prefill-stall-budget-ms"));
            if (options.prefill_stall_budget_ms > 60000) {
                throw std::invalid_argument("--prefill-stall-budget-ms must be in [0,60000] or round");
            }
            options.prefill_stall_round_budget = false;
            continue;
        }
        if (product::switch_option(arg, "fast-prefill-kernel",
                                   [&](bool on) { options.fast_prefill_kernel = on; })) {
            continue;
        }
        if (arg == "--device-profile") {
            options.device_profile = require_value("--device-profile");
            if (options.device_profile != "auto" && options.device_profile != "off" &&
                options.device_profile != "calibrate") {
                throw std::invalid_argument("--device-profile must be auto, off or calibrate");
            }
            continue;
        }
        if (arg == "--device-profile-path") {
            options.device_profile_path = require_value("--device-profile-path");
            if (options.device_profile_path.empty()) {
                throw std::invalid_argument("--device-profile-path must not be empty");
            }
            continue;
        }
        if (arg == "--context-cost-presets") {
            options.context_cost_presets = require_value("--context-cost-presets");
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
            continue;
        }
        if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
            continue;
        }
        if (arg == "--log-colours") {
            const std::string_view value = require_value("--log-colours");
            if (value == "on") {
                options.log_colours = true;
            } else if (value == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
            continue;
        }
        if (arg == "--log-stats-panel") {
            const std::string_view value = require_value("--log-stats-panel");
            if (value == "on") {
                options.log_stats_panel = true;
                options.log_stats_graph = false;
            } else if (value == "graph") {
                options.log_stats_panel = true;
                options.log_stats_graph = true;
            } else if (value == "off") {
                options.log_stats_panel = false;
                options.log_stats_graph = false;
            } else {
                throw std::invalid_argument("--log-stats-panel accepts on, off or graph");
            }
            continue;
        }
        if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (arg == "--media-urls") {
            const std::uint64_t bytes =
                parse_byte_size(require_value("--media-urls"), "--media-urls");
            if (bytes > ninfer::kMaximumPromptMediaBytes) {
                throw std::invalid_argument(
                    "--media-urls is at most 256M: a request's media stay within 256 MiB");
            }
            options.media_url_max_bytes = static_cast<std::size_t>(bytes);
            continue;
        }
        if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
            continue;
        }
        if (product::switch_option(arg, "use-alt-prefix-caching",
                                   [&](bool on) { hybrid_cache_selected = on; }) ||
            product::switch_option(arg, "use-original-prefix-caching",
                                   [&](bool on) { original_cache_selected = on; })) {
            continue;
        }
        if (arg == "--device-snapshot-slots") {
            options.context_cache.hybrid.device_snapshot_slots =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--device-snapshot-slots"), "device-snapshot-slots"));
            hybrid_option_flag = "--device-snapshot-slots";
            continue;
        }
        if (arg == "--cache-taps-per-request") {
            options.context_cache.hybrid.max_new_taps =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--cache-taps-per-request"), "cache-taps-per-request"));
            hybrid_option_flag = "--cache-taps-per-request";
            continue;
        }
        if (arg == "--cache-tap-ladder") {
            options.context_cache.hybrid.tap_ladder_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--cache-tap-ladder"), "cache-tap-ladder"));
            hybrid_option_flag = "--cache-tap-ladder";
            continue;
        }
        if (arg == "--prefix-cache-file") {
            options.context_cache.hybrid.persistent_file = require_value("--prefix-cache-file");
            if (options.context_cache.hybrid.persistent_file.empty()) {
                throw std::invalid_argument("--prefix-cache-file must not be empty");
            }
            // The families with an Engine core of their own save their cache to it too, so it
            // names the hybrid cache only when no other hybrid setting does.
            if (hybrid_option_flag == nullptr) { hybrid_option_flag = "--prefix-cache-file"; }
            continue;
        }
        if (arg == "--cache-tap-min-gap") {
            options.context_cache.hybrid.tap_min_gap_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--cache-tap-min-gap"), "cache-tap-min-gap"));
            hybrid_option_flag = "--cache-tap-min-gap";
            continue;
        }
        if (arg == "--device-state-slots") {
            legacy_cache_flag                        = "--device-state-slots";
            options.context_cache.device_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--device-state-slots"), "device-state-slots"));
            context_capacity_explicit = true;
            continue;
        }
        if (arg == "--host-state-slots") {
            legacy_cache_flag                      = "--host-state-slots";
            options.context_cache.host_state_slots = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--host-state-slots"), "host-state-slots"));
            context_capacity_explicit = true;
            host_state_slots_explicit = true;
            continue;
        }
        if (arg == "--host-kv-mib") {
            legacy_cache_flag       = "--host-kv-mib";
            const std::uint64_t mib = parse_u64(require_value("--host-kv-mib"), "host-kv-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-kv-mib is out of range");
            }
            options.context_cache.host_kv_capacity_bytes = static_cast<std::size_t>(mib << 20);
            context_capacity_explicit                    = true;
            host_kv_mib_explicit                         = true;
            continue;
        }
        if (arg == "--host-cache-mib") {
            const std::string value = require_value("--host-cache-mib");
            context_capacity_explicit  = true;
            host_cache_budget_explicit = true;
            if (value == "auto") {
                options.context_cache.host_cache_auto = true;
                options.context_cache.host_cache_budget_bytes.reset();
                continue;
            }
            options.context_cache.host_cache_auto = false;
            const std::uint64_t mib = parse_u64(value.c_str(), "host-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--host-cache-mib is out of range");
            }
            options.context_cache.host_cache_budget_bytes = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (arg == "--host-cache-reserve-mib" || arg == "--host-cache-max-mib") {
            const std::uint64_t mib = parse_u64(require_value(arg.c_str()), arg.c_str() + 2);
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument(arg + " is out of range");
            }
            const auto bytes = static_cast<std::size_t>(mib << 20);
            if (arg == "--host-cache-reserve-mib") {
                options.context_cache.host_cache_reserve_bytes = bytes;
                host_cache_reserve_explicit                    = true;
            } else {
                options.context_cache.host_cache_max_bytes = bytes;
            }
            continue;
        }
        if (arg == "--host-cache-percent") {
            const std::uint64_t percent =
                parse_u64(require_value("--host-cache-percent"), "host-cache-percent");
            if (percent == 0 || percent > 100) {
                throw std::invalid_argument("--host-cache-percent must be in [1,100]");
            }
            options.context_cache.host_cache_percent = static_cast<std::uint32_t>(percent);
            continue;
        }
        if (product::switch_option(arg, "stable-prefill", [&](bool on) {
                options.context_cache.stable_prefill = on;
            })) {
            continue;
        }
        if (product::switch_option(arg, "host-cache-sharing", [&](bool on) {
                options.context_cache.host_cache_sharing = on;
            })) {
            continue;
        }
        if (arg == "--disk-kv-path") {
            legacy_cache_flag                  = "--disk-kv-path";
            options.context_cache.disk_kv_path = require_value("--disk-kv-path");
            if (options.context_cache.disk_kv_path.empty()) {
                throw std::invalid_argument("--disk-kv-path must not be empty");
            }
            continue;
        }
        if (arg == "--disk-kv-gib") {
            const std::uint64_t gib = parse_u64(require_value("--disk-kv-gib"), "disk-kv-gib");
            if (gib == 0 || gib > (std::numeric_limits<std::uint64_t>::max() >> 30U)) {
                throw std::invalid_argument("--disk-kv-gib must be positive and in range");
            }
            options.context_cache.disk_kv_capacity_bytes = gib << 30U;
            continue;
        }
        if (product::switch_option(arg, "disk-kv-restore", [&](bool on) { options.context_cache.disk_kv_restore = on; })) {
            continue;
        }
        if (product::switch_option(arg, "disk-kv-directstorage", [&](bool on) { options.context_cache.disk_kv_directstorage = on; })) {
            continue;
        }
        if (arg == "--context-cache-policy") {
            legacy_cache_flag        = "--context-cache-policy";
            const std::string policy = require_value("--context-cache-policy");
            if (policy != "default" && policy != "rolling") {
                throw std::invalid_argument("--context-cache-policy must be default or rolling");
            }
            options.context_cache.rolling_retention = policy == "rolling";
            context_capacity_explicit               = true;
            continue;
        }
        if (product::switch_option(arg, "release-diverged-checkpoints", [&](bool on) {
                options.context_cache.release_diverged_checkpoints = on;
                if (on) {
                    legacy_cache_flag         = "--release-diverged-checkpoints";
                    context_capacity_explicit = true;
                }
            })) {
            continue;
        }
        if (product::switch_option(arg, "concurrent-prefill", [&](bool on) { options.concurrent_prefill = on; })) {
            continue;
        }
        if (product::switch_option(arg, "recover-invariant-failures", [&](bool on) { options.recover_invariant_failures = on; })) {
            continue;
        }
        if (product::switch_option(arg, "thorough-admission-search", [&](bool on) {
                options.context_cache.thorough_admission_search = on;
                if (on) {
                    legacy_cache_flag         = "--thorough-admission-search";
                    context_capacity_explicit = true;
                }
            })) {
            continue;
        }
        if (product::switch_option(arg, "recency-eviction", [&](bool on) {
                options.context_cache.recency_eviction = on;
                if (on) {
                    legacy_cache_flag         = "--recency-eviction";
                    context_capacity_explicit = true;
                }
            })) {
            continue;
        }
        if (product::switch_option(arg, "value-aware-demote", [&](bool on) {
                options.context_cache.value_aware_demote = on;
                if (on) {
                    legacy_cache_flag         = "--value-aware-demote";
                    context_capacity_explicit = true;
                }
            })) {
            continue;
        }
        if (product::switch_option(arg, "kv-lease-growth", [&](bool on) {
                options.context_cache.kv_lease_growth = on;
                if (on) { context_capacity_explicit = true; }
            })) {
            continue;
        }
        if (arg == "--max-private-continuations") {
            legacy_cache_flag = "--max-private-continuations";
            options.context_cache.max_private_continuations =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--max-private-continuations"), "max-private-continuations"));
            context_capacity_explicit = true;
            continue;
        }
        if (arg == "--max-shared-prefixes") {
            legacy_cache_flag = "--max-shared-prefixes";
            options.context_cache.max_shared_prefixes =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--max-shared-prefixes"), "max-shared-prefixes"));
            context_capacity_explicit = true;
            continue;
        }
        if (arg == "--max-long-anchors-per-continuation") {
            legacy_cache_flag = "--max-long-anchors-per-continuation";
            options.context_cache.max_long_anchors_per_continuation = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-long-anchors-per-continuation"),
                                      "max-long-anchors-per-continuation"));
            context_capacity_explicit = true;
            continue;
        }
        if (product::switch_option(arg, "auto-long-anchors", [&](bool on) {
                options.context_cache.automatic_long_anchors = on;
                if (on) {
                    legacy_cache_flag         = "--auto-long-anchors";
                    context_capacity_explicit = true;
                }
            })) {
            continue;
        }
        if (product::switch_option(arg, "branch-anchors", [&](bool on) {
                options.context_cache.branch_anchors = on;
                if (on) { legacy_cache_flag = "--branch-anchors"; }
            })) {
            continue;
        }
        if (product::switch_option(arg, "endpoint-anchors", [&](bool on) {
                options.context_cache.endpoint_anchors = on;
                if (!on) { legacy_cache_flag = "--no-endpoint-anchors"; }
            })) {
            continue;
        }
        if (arg == "--long-anchor-spacing") {
            legacy_cache_flag                                    = "--long-anchor-spacing";
            options.context_cache.long_anchor_min_spacing_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--long-anchor-spacing"),
                                      "long-anchor-spacing"));
            long_anchor_spacing_explicit = true;
            continue;
        }
        if (arg == "--progress-anchor-tokens") {
            legacy_cache_flag = "--progress-anchor-tokens";
            const int tokens  = parse_nonnegative_int(require_value("--progress-anchor-tokens"),
                                                      "progress-anchor-tokens");
            if (tokens != 0 && static_cast<std::uint32_t>(tokens) < kMinimumProgressAnchorTokens) {
                throw std::invalid_argument("--progress-anchor-tokens must be 0 or at least " +
                                            std::to_string(kMinimumProgressAnchorTokens));
            }
            options.context_cache.progress_anchor_tokens = static_cast<std::uint32_t>(tokens);
            continue;
        }
        if (arg == "--max-cache-markers-per-request") {
            options.context_cache.max_cache_markers_per_request = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-cache-markers-per-request"),
                                      "max-cache-markers-per-request"));
            context_capacity_explicit = true;
            continue;
        }
        if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
            continue;
        }
        if (arg == "--request-log-max-mib") {
            options.request_log_max_mib = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--request-log-max-mib"), "request-log-max-mib"));
            continue;
        }
        if (arg == "--request-log-keep") {
            options.request_log_keep = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--request-log-keep"), "request-log-keep"));
            continue;
        }
        if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
            continue;
        }
        if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
            continue;
        }
        if (arg == "--copies") {
            options.copies = parse_copies(require_value("--copies"));
            continue;
        }
        if (arg == "--devices") {
            options.devices = parse_device_list(require_value("--devices"));
            continue;
        }
        if (arg == "--expert-residency") {
            const std::string residency = require_value("--expert-residency");
            if (residency == "device") {
                options.expert_residency = ExpertResidency::Device;
            } else if (residency == "host") {
                options.expert_residency = ExpertResidency::Host;
            } else if (residency == "disk") {
                options.expert_residency = ExpertResidency::Disk;
            } else {
                throw std::invalid_argument("--expert-residency must be device, host or disk");
            }
            continue;
        }
        if (arg == "--expert-cache-mib") {
            const std::string mib = require_value("--expert-cache-mib");
            if (mib == "auto") {
                options.expert_cache_bytes.reset();
            } else {
                options.expert_cache_bytes =
                    std::uint64_t(parse_nonnegative_int(mib.c_str(), "expert-cache-mib")) << 20;
            }
            continue;
        }
        if (product::parse_hybrid_expert_option(arg, options.hybrid_experts,
                                               [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (product::parse_ngram_table_option(arg, options.ngram_table,
                                              [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (product::parse_kv_resident_option(arg, options.kv_resident_positions,
                                              [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (product::parse_loop_kv_option(arg, options.loop_kv,
                                          [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (product::parse_loop_depth_option(arg, options.loop_depth,
                                             [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (arg == "--stage-layers") {
            options.stage_layers = parse_stage_layers(require_value("--stage-layers"));
            continue;
        }
        if (product::switch_option(arg, "tensor-parallel", [&](bool on) { options.tensor_parallel = on; })) {
            continue;
        }
        if (arg == "--tensor-split") {
            options.tensor_split = product::parse_tensor_split(require_value("--tensor-split"));
            continue;
        }
        if (arg == "--expert-placement") {
            options.expert_placement =
                product::parse_expert_placement(require_value("--expert-placement"));
            continue;
        }
        if (arg == "--tensor-attention") {
            options.tensor_attention =
                product::parse_tensor_attention(require_value("--tensor-attention"));
            continue;
        }
        if (arg == "--tensor-parallel-transport") {
            options.tensor_parallel_transport = product::parse_tensor_parallel_transport(
                require_value("--tensor-parallel-transport"));
            continue;
        }
        if (arg == "--tensor-parallel-prompt-partials") {
            options.tensor_parallel_prompt_partials = product::parse_tensor_parallel_partials(
                require_value("--tensor-parallel-prompt-partials"));
            continue;
        }
        if (product::switch_option(arg, "invariant-attention", [&](bool on) { options.invariant_attention = on; })) {
            continue;
        }
        if (arg == "--kv-dtype") {
            options.kv_cache  = parse_kv_dtype(require_value("--kv-dtype"));
            kv_dtype_explicit = true;
            continue;
        }
        if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
            spec_explicit = true;
            continue;
        }
        if (arg == "--draft-tokens") {
            draft_width_explicit = true;
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
            continue;
        }
        if (arg == "--batch-draft-tokens") {
            options.speculative.batch_draft_tokens =
                product::parse_batch_draft_tokens(require_value("--batch-draft-tokens"));
            continue;
        }
        if (arg == "--draft-tree") {
            options.speculative.draft_tree = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tree"), "draft-tree"));
            if (!options.speculative.draft_tree) { throw std::invalid_argument("--draft-tree needs 1..31 nodes"); }
            continue;
        }
        if (product::switch_option(arg, "draft-gemv-order", [&](bool on) {
                options.speculative.draft_gemv_order = on;
            })) {
            continue;
        }
        if (product::switch_option(arg, "draft-probes", [&](bool on) {
                options.speculative.draft_probes = on;
            })) {
            continue;
        }
        if (arg == "--draft-min-joint-p") {
            options.speculative.draft_min_joint_p =
                parse_float_in(require_value("--draft-min-joint-p"), "draft-min-joint-p", 0.0F, 1.0F);
            continue;
        }
        if (arg == "--draft-min-p") {
            options.speculative.draft_min_p =
                parse_float_in(require_value("--draft-min-p"), "draft-min-p", 0.0F, 1.0F);
            continue;
        }
        if (arg == "--draft-model") {
            options.speculative.draft_model = require_value("--draft-model");
            continue;
        }
        if (arg == "--solospec-adapter") {
            options.solospec_adapter = require_value("--solospec-adapter");
            continue;
        }
        if (arg == "--draft-confidence") {
            options.speculative.draft_confidence =
                parse_float_in(require_value("--draft-confidence"), "draft-confidence", 0.0F, 1.0F);
            continue;
        }
        if (arg == "--draft-experts") {
            options.speculative.draft_experts = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-experts"), "draft-experts"));
            continue;
        }
        if (arg == "--ngram-draft-tokens") {
            options.speculative.ngram_draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--ngram-draft-tokens"), "ngram-draft-tokens"));
            ngram_width_explicit = true;
            continue;
        }
        if (arg == "--ngram-min-match") {
            options.speculative.ngram_min_match = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--ngram-min-match"), "ngram-min-match"));
            continue;
        }
        if (arg == "--ngram-archive-mib" || arg == "--ngram-session-mib") {
            const auto mib = parse_u64(require_value(arg.c_str()), arg.c_str());
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("ngram archive capacity is out of range");
            }
            auto& bytes = arg == "--ngram-archive-mib" ? options.speculative.ngram_archive_bytes
                                                       : options.speculative.ngram_session_bytes;
            bytes       = static_cast<std::size_t>(mib << 20);
            continue;
        }
        if (product::switch_option(arg, "ngram-native-sessions", [&](bool on) { options.ngram_native_sessions = on; })) {
            continue;
        }
        if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            continue;
        }
        if (arg == "--default-thinking-budget") {
            const std::uint64_t budget =
                parse_u64(require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
            continue;
        }
        if (arg == "--thinking-answer-reserve") {
            const std::uint64_t reserve =
                parse_u64(require_value("--thinking-answer-reserve"), "thinking-answer-reserve");
            if (reserve > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--thinking-answer-reserve is out of range");
            }
            options.thinking_answer_reserve = static_cast<std::uint32_t>(reserve);
            continue;
        }
        if (arg == "--default-reasoning-effort") {
            const std::string value = require_value("--default-reasoning-effort");
            const auto effort       = parse_requested_reasoning_effort(value);
            if (!effort) {
                throw std::invalid_argument("--default-reasoning-effort must be none, off, "
                                            "minimal, low, medium, high, xhigh, or max");
            }
            options.default_reasoning_effort = *effort;
            continue;
        }
        if (arg == "--thinking-budget-message") {
            options.thinking_budget_message = require_value("--thinking-budget-message");
            if (options.thinking_budget_message.empty()) {
                throw std::invalid_argument("--thinking-budget-message must not be empty");
            }
            continue;
        }
        if (arg == "--thinking-answer-reserve") {
            const std::uint64_t reserve =
                parse_u64(require_value("--thinking-answer-reserve"), "thinking-answer-reserve");
            if (reserve > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--thinking-answer-reserve is out of range");
            }
            options.thinking_answer_reserve = static_cast<std::uint32_t>(reserve);
            continue;
        }
        if (arg == "--reasoning-loop") {
            options.reasoning_loop =
                product::parse_reasoning_loop_action(require_value("--reasoning-loop"));
            continue;
        }
        if (product::switch_option(arg, "vision", [&](bool on) { options.enable_vision = on; })) {
            continue;
        }
        if (arg == "--vision-residency") {
            const std::string_view mode = require_value("--vision-residency");
            if (mode == "auto") {
                options.vision_residency = VisionResidency::Auto;
            } else if (mode == "resident") {
                options.vision_residency = VisionResidency::Resident;
            } else if (mode == "overlay") {
                options.vision_residency = VisionResidency::Overlay;
            } else if (mode == "cpu") {
                options.vision_residency = VisionResidency::Cpu;
            } else {
                throw std::invalid_argument(
                    "--vision-residency must be auto, resident, overlay or cpu");
            }
            continue;
        }
        if (product::switch_option(arg, "vision-cpu", [&](bool on) {
                // The gzenz fork's switch for Vision on CPU threads.
                if (on) { options.enable_vision = true; }
                options.vision_residency = on ? VisionResidency::Cpu : VisionResidency::Auto;
            })) {
            continue;
        }
        if (arg == "--vision-offload") {
            // The Wallawalla47 fork's switch for the same overlay residency.
            const std::string_view mode = require_value("--vision-offload");
            if (mode == "off") {
                options.vision_residency = VisionResidency::Resident;
            } else if (mode == "on") {
                options.vision_residency = VisionResidency::Overlay;
            } else {
                throw std::invalid_argument("--vision-offload must be on or off");
            }
            continue;
        }
        if (product::switch_option(arg, "vision-embedding-cache",
                                   [&](bool on) { options.vision_embedding_cache = on; })) {
            continue;
        }
        if (product::switch_option(arg, "vision-adaptive-video",
                                   [&](bool on) { options.vision_adaptive_video = on; })) {
            continue;
        }
        if (arg == "--vision-max-merged") {
            const std::uint64_t merged =
                parse_u64(require_value("--vision-max-merged"), "vision-max-merged");
            if (merged < 64 || merged > 16384) {
                throw std::invalid_argument("--vision-max-merged must be in [64, 16384]");
            }
            options.vision_max_merged_tokens = static_cast<std::uint32_t>(merged);
            vision_max_merged_explicit       = true;
            continue;
        }
        if (product::switch_option(arg, "cuda-graph", [&](bool on) {
                options.cuda_graph_mode = on ? CudaGraphMode::On : CudaGraphMode::Off;
            })) {
            continue;
        }
        if (arg == "--gpu-clock-floor") {
            const std::uint64_t mhz =
                parse_u64(require_value("--gpu-clock-floor"), "gpu-clock-floor");
            if (mhz == 0 || mhz > 5000) {
                throw std::invalid_argument("--gpu-clock-floor must be in [1, 5000] MHz");
            }
            options.gpu_clock_floor_mhz = static_cast<std::uint32_t>(mhz);
            continue;
        }
        if (arg == "--memory-plan") {
            options.memory_plan = true;
            continue;
        }
        if (arg == "--cuda-graph-allowance-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--cuda-graph-allowance-mib"), "cuda-graph-allowance-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--cuda-graph-allowance-mib is out of range");
            }
            options.cuda_graph_allowance_mib = mib;
            continue;
        }
        if (product::switch_option(arg, "prefix-reuse", [&](bool on) { options.allow_prefix_reuse = on; })) {
            continue;
        }
        if (product::switch_option(arg, "lenient-assistant-history", [&](bool on) { options.lenient_assistant_history = on; })) {
            continue;
        }
        if (product::switch_option(arg, "lenient-image-detail", [&](bool on) { options.lenient_image_detail = on; })) {
            continue;
        }
        if (product::switch_option(arg, "derive-session-keys", [&](bool on) {
                options.derive_session_keys = on;
                if (on) { legacy_cache_flag = "--derive-session-keys"; }
            })) {
            continue;
        }
        if (arg == "--slot-save-path") {
            // Slots are the checkpoint catalog's private continuation cells.
            legacy_cache_flag      = "--slot-save-path";
            options.slot_save_path = require_value("--slot-save-path");
            if (options.slot_save_path.empty()) {
                throw std::invalid_argument("--slot-save-path must not be empty");
            }
            continue;
        }
        if (product::switch_option(arg, "auto-save-evicted", [&](bool on) {
                options.auto_save_evicted = on;
                if (on) { legacy_cache_flag = "--auto-save-evicted"; }
            })) {
            continue;
        }
        if (product::switch_option(arg, "auto-prefix-grid", [&](bool on) {
                options.auto_prefix_grid = on;
                if (on) { legacy_cache_flag = "--auto-prefix-grid"; }
            })) {
            continue;
        }
        if (product::switch_option(arg, "lm-head-draft", [&](bool on) {
                options.speculative.proposal_head = on ? ProposalHead::Optimized : ProposalHead::Auto;
            }) ||
            product::switch_option(arg, "full-draft-head", [&](bool on) {
                options.speculative.proposal_head = on ? ProposalHead::Full : ProposalHead::Auto;
            })) {
            continue;
        }
        if (product::switch_option(arg, "adaptive-mtp", [&](bool on) {
                options.speculative.mtp_policy = on ? MtpDraftPolicy::Adaptive : MtpDraftPolicy::Fixed;
                options.speculative.mtp_policy_explicit = true;
            })) {
            continue;
        }
        if (arg == "--mtp-attention-window") {
            const char* text = require_value("--mtp-attention-window");
            options.speculative.mtp_attention_window =
                std::string_view(text) == "auto" ? std::nullopt
                               : std::optional(static_cast<std::uint32_t>(
                                     parse_nonnegative_int(text, "mtp-attention-window")));
            continue;
        }
        if (product::switch_option(arg, "lm-head-q4", [&](bool on) { options.lm_head_q4 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "lm-head-q6", [&](bool on) { options.lm_head_q6 = on; })) {
            continue;
        }
        if (arg == "--embedding-residency") {
            const std::string residency = require_value("--embedding-residency");
            if (residency == "auto") {
                options.embedding_residency = EmbeddingResidency::Auto;
            } else if (residency == "device") {
                options.embedding_residency = EmbeddingResidency::Device;
            } else if (residency == "host") {
                options.embedding_residency = EmbeddingResidency::Host;
            } else {
                throw std::invalid_argument("--embedding-residency must be auto, device or host");
            }
            continue;
        }
        if (product::switch_option(arg, "embedding-q4", [&](bool on) { options.embedding_q4 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "embedding-q6", [&](bool on) { options.embedding_q6 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "mtp-experts-q4", [&](bool on) { options.mtp_experts_q4 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "gdn-state-fp16", [&](bool on) { options.gdn_state_fp16 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "rope-yarn", [&](bool on) { options.rope_yarn = on; })) {
            continue;
        }
        if (arg == "--rope-yarn-factor") {
            options.rope_yarn_factor =
                product::parse_rope_yarn_factor(require_value("--rope-yarn-factor"));
            continue;
        }
        if (arg == "--rope-scaling-factor") {
            options.rope_scaling_factor =
                product::parse_rope_scaling_factor(require_value("--rope-scaling-factor"));
            continue;
        }
        if (arg == "--rope-scaling-original-context") {
            options.rope_scaling_original_context = product::parse_rope_scaling_original_context(
                require_value("--rope-scaling-original-context"));
            continue;
        }
        if (product::switch_option(arg, "wddm-evictable-budget", [&](bool on) { options.wddm_evictable_budget = on; })) {
            continue;
        }
        if (product::switch_option(arg, "model-suspend", [&](bool on) { options.suspend.enabled = on; })) {
            continue;
        }
        if (arg == "--models-dir") {
            options.models_dir = require_value("--models-dir");
            continue;
        }
        if (arg == "--models-preset") {
            options.models_preset = require_value("--models-preset");
            continue;
        }
        if (arg == "--models-max") {
            options.models_max = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--models-max"), "models-max"));
            continue;
        }
        if (product::switch_option(arg, "models-autoload",
                                   [&](bool on) { options.models_autoload = on; })) {
            continue;
        }
        if (arg == "--sleep-idle-seconds") {
            options.sleep_idle_seconds = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--sleep-idle-seconds"), "sleep-idle-seconds"));
            continue;
        }
        if (arg == "--unload-idle-seconds") {
            options.unload_idle_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--unload-idle-seconds"), "unload-idle-seconds"));
            continue;
        }
        if (arg == "--models-switch-seconds") {
            options.models_switch_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--models-switch-seconds"), "models-switch-seconds"));
            continue;
        }
        if (arg == "--models-hold-seconds") {
            options.models_hold_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--models-hold-seconds"), "models-hold-seconds"));
            continue;
        }
        if (arg == "--suspend-snapshot") {
            const std::string value = require_value("--suspend-snapshot");
            if (value == "pageable") {
                options.suspend.snapshot_memory = SuspendSnapshotMemory::Pageable;
            } else if (value == "pinned") {
                options.suspend.snapshot_memory = SuspendSnapshotMemory::Pinned;
            } else {
                throw std::invalid_argument("--suspend-snapshot must be pageable or pinned");
            }
            continue;
        }
        if (arg == "--suspend-weights") {
            const std::string value = require_value("--suspend-weights");
            if (value == "artifact") {
                options.suspend.weights = SuspendWeightSource::Artifact;
            } else if (value == "host") {
                options.suspend.weights = SuspendWeightSource::Host;
            } else {
                throw std::invalid_argument("--suspend-weights must be artifact or host");
            }
            continue;
        }
        if (product::switch_option(arg, "auto-resume", [&](bool on) { options.suspend.auto_resume = on; })) {
            continue;
        }
        if (product::switch_option(arg, "mlp-a8-decode", [&](bool on) { options.mlp_a8_decode = on; })) {
            continue;
        }
        if (product::switch_option(arg, "prefill-a8", [&](bool on) { options.prefill_a8 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "fp8-fuse-rmsnorm", [&](bool on) { options.fp8_fuse_rmsnorm = on; })) {
            continue;
        }
        if (product::switch_option(arg, "fp8-fuse-gated-norm", [&](bool on) { options.fp8_fuse_gated_norm = on; })) {
            continue;
        }
        if (product::switch_option(arg, "ada-fp8", [&](bool on) { options.ada_fp8 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "nvfp4-w4a8-int", [&](bool on) { options.nvfp4_w4a8_int = on; })) {
            continue;
        }
        if (product::switch_option(arg, "nvfp4-w4a16", [&](bool on) { options.nvfp4_w4a16 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "int4-w4a8", [&](bool on) { options.int4_w4a8 = on; })) {
            continue;
        }
        if (product::switch_option(arg, "fast-prefill",
                                   [&](bool on) { options.fast_prefill = on; })) {
            continue;
        }
        if (product::switch_option(arg, "gguf-shared-scales",
                                   [&](bool on) { options.gguf_shared_scales = on; })) {
            continue;
        }
        if (arg == "--lookup-ngram") {
            options.speculative.lookup_ngram = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--lookup-ngram"), "lookup-ngram"));
            continue;
        }
        if (arg == "--lookup-draft-tokens") {
            options.speculative.lookup_draft_tokens = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--lookup-draft-tokens"), "lookup-draft-tokens"));
            continue;
        }
        if (product::switch_option(arg, "prefill-cublas", [&](bool on) { options.prefill_cublas = on; })) {
            continue;
        }
        if (product::switch_option(arg, "prefill-cublas-projections", [&](bool on) { options.prefill_cublas_projections = on; })) {
            continue;
        }
        if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
            if (options.chat_template_path.empty()) {
                throw std::invalid_argument("--chat-template must not be empty");
            }
            continue;
        }
        if (product::switch_option(arg, "thinking", [&](bool on) { options.enable_thinking = on; })) {
            continue;
        }
        if (product::switch_option(arg, "preserve-thinking", [&](bool on) { options.preserve_thinking = on; })) {
            continue;
        }
        if (arg == "--graft") {
            const std::string_view spec = require_value("--graft");
            const std::size_t equals    = spec.find('=');
            if (equals == 0 || equals == std::string_view::npos || equals + 1 == spec.size()) {
                throw std::invalid_argument("--graft must be NAME=PATH");
            }
            options.grafts.push_back(GraftSource{.name = std::string(spec.substr(0, equals)),
                                                 .path = std::string(spec.substr(equals + 1))});
            continue;
        }
        if (product::parse_steering_flag(
                arg, [&]() -> const char* { return require_value(arg.c_str()); },
                options.steering)) {
            continue;
        }
        if (product::parse_prompt_route_option(arg, options.prompt_routes,
                                               [&] { return require_value(arg.c_str()); })) {
            continue;
        }
        if (arg == "--default-graft") {
            options.default_graft = require_value("--default-graft");
            if (options.default_graft.empty()) {
                throw std::invalid_argument("--default-graft needs a graft name");
            }
            continue;
        }
        if (product::switch_option(arg, "cors", [&](bool on) { options.enable_cors = on; })) {
            continue;
        }
        if (product::switch_option(arg, "webui", [&](bool on) { options.enable_webui = on; })) {
            continue;
        }
        if (product::switch_option(arg, "webui-mcp-proxy", [&](bool on) { options.webui_mcp_proxy = on; })) {
            continue;
        }
        if (arg == "--banned-script") {
            options.banned_scripts.push_back(require_value("--banned-script"));
            continue;
        }
        if (arg == "--ui-config-file") {
            options.ui_settings = read_ui_settings(require_value("--ui-config-file"));
            continue;
        }
        if (product::switch_option(arg, "structured-output", [&](bool on) { options.structured_output = on; })) {
            continue;
        }
        if (product::switch_option(arg, "prompt-logprobs", [&](bool on) { options.prompt_logprobs = on; })) {
            continue;
        }
        if (arg == "--decision-max-cot-share") {
            const std::string value = require_value("--decision-max-cot-share");
            if (value == "off") {
                options.decision_max_cot_share.reset();
            } else {
                char* end          = nullptr;
                const double share = std::strtod(value.c_str(), &end);
                if (end == value.c_str() || *end != '\0' || !std::isfinite(share) ||
                    share < 0.0 || share > 1.0) {
                    throw std::invalid_argument(
                        "--decision-max-cot-share must be between 0 and 1, or off");
                }
                options.decision_max_cot_share = share;
            }
            continue;
        }
        if (arg == "--decision-cot-window") {
            const std::uint64_t window =
                parse_u64(require_value("--decision-cot-window"), "decision-cot-window");
            options.decision_cot_window = static_cast<std::size_t>(window);
            continue;
        }
        if (product::switch_option(arg, "unconstrained-response-format", [&](bool on) { options.unconstrained_response_format = on; })) {
            continue;
        }
        if (arg == "--strict-tools") {
            const std::string mode = require_value("--strict-tools");
            if (mode == "off") {
                options.strict_tools = ninfer::StrictTools::Declared;
            } else if (mode == "unset") {
                options.strict_tools = ninfer::StrictTools::Unset;
            } else if (mode == "all") {
                options.strict_tools = ninfer::StrictTools::All;
            } else {
                throw std::invalid_argument("--strict-tools must be off, unset or all");
            }
            continue;
        }
        if (product::switch_option(arg, "structured-output-instruction", [&](bool on) { options.structured_output_instruction = on; })) {
            continue;
        }
        if (product::switch_option(arg, "assistant-prefill", [&](bool on) { options.assistant_prefill = on; })) {
            continue;
        }
        if (product::switch_option(arg, "usage-chunk-choice", [&](bool on) { options.usage_chunk_choice = on; })) {
            continue;
        }
        if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f,
                               std::numeric_limits<float>::max());
            continue;
        }
        if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
            continue;
        }
        if (arg == "--top-k") {
            const int top_k = parse_nonnegative_int(require_value("--top-k"), "top-k");
            if (top_k > kSamplingTopKCap) {
                throw std::invalid_argument("top-k must be in [0," +
                                            std::to_string(kSamplingTopKCap) + "]");
            }
            options.sampling_overrides.top_k = top_k;
            continue;
        }
        if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
            continue;
        }
        if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty",
                -std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
            continue;
        }
        if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty",
                -std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
            continue;
        }
        if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
            continue;
        }
        if (product::switch_option(arg, "greedy", [&](bool on) { options.greedy = on; })) {
            continue;
        }
        if (product::switch_option(arg, "gumbel-sampling", [&](bool on) { options.gumbel_sampling = on; })) {
            continue;
        }
        if (product::switch_option(arg, "post-thinking", [&](bool on) {
                if (!on) {
                    options.post_thinking_overrides.reset();
                } else if (!options.post_thinking_overrides) {
                    options.post_thinking_overrides.emplace();
                }
            })) {
            continue;
        }
        if (arg == "--post-thinking-temperature" || arg == "--post-thinking-top-p" ||
            arg == "--post-thinking-top-k") {
            const std::string_view key = arg == "--post-thinking-temperature" ? "temp"
                                         : arg == "--post-thinking-top-p"     ? "top_p"
                                                                              : "top_k";
            if (!options.post_thinking_overrides) { options.post_thinking_overrides.emplace(); }
            product::set_post_thinking_field(*options.post_thinking_overrides, key,
                                             require_value(arg.c_str()));
            continue;
        }
        if (arg == "--post-thinking-sampler") {
            if (!options.post_thinking_overrides) { options.post_thinking_overrides.emplace(); }
            product::apply_post_thinking_sampler(require_value("--post-thinking-sampler"),
                                                 *options.post_thinking_overrides);
            continue;
        }
        if (arg == "--log-level") {
            options.log_level = product::parse_log_level(require_value("--log-level"));
            continue;
        }
        throw std::invalid_argument("unknown argument: " + arg);
    }
    recorder.finish(arguments.size());
    if (recorder.splitting()) { return options; }
    kvmem_memory.resolve();
    if (kvmem_memory.enabled) {
        kvmem::normalize_memory_tokens(kvmem_memory.budget, kvmem_memory.gen_reserve,
                                       kvmem_memory.sink_tokens, kvmem_memory.recent_tokens, 64,
                                       false, false);
        // Zero selects the device-resident engine default. Resolve it before applying R.
        const auto requested_prefill = options.prefill_chunk ? options.prefill_chunk : 1024U;
        options.prefill_chunk =
            kvmem::normalize_prefill(requested_prefill, kvmem_memory.gen_reserve, 128);
    } else if (options.prefill_chunk) {
        options.prefill_chunk =
            kvmem::normalize_prefill(options.prefill_chunk, options.prefill_chunk, 128);
    }
    options.kvmem.selected_tokens    = kvmem_memory.budget;
    options.kvmem.reserve_tokens     = kvmem_memory.gen_reserve;
    options.kvmem.host_bytes        = static_cast<std::size_t>(kvmem_memory.payload_host_bytes);
    options.kvmem.disk_bytes        = kvmem_memory.payload_disk_bytes;
    options.kvmem.disk_path         = std::filesystem::u8path(kvmem_memory.payload_disk_dir);
    options.kvmem.sink_tokens       = kvmem_memory.sink_tokens;
    options.kvmem.recent_tokens     = kvmem_memory.recent_tokens;
    if (kvmem_memory.enabled && !kvmem_prefill_window_explicit) {
        // Default the prompt window to the selected-history budget (both page-aligned), so a
        // larger budget does not leave prefill attention with a smaller window than decode.
        options.kvmem.prefill_window_tokens = kvmem_memory.budget;
    }
    options.kvmem.retained_sessions = kvmem_memory.sessions;
    options.kvmem.lrfu              = kvmem_memory.lrfu;
    options.kvmem.lrfu_lambda       = kvmem_memory.lrfu_lambda;
    options.kvmem.lrfu_top_fraction = kvmem_memory.lrfu_top_fraction;
    options.kvmem.score_agg_max     = kvmem_memory.score_agg == 1;
    options.kvmem.query_meanq_cosine =
        kvmem_memory.query_scorer == kvmem::QueryScorer::MeanQCosine;
    options.kvmem.graph_alpha = kvmem_memory.graph_alpha;
    if (!options.default_graft.empty() &&
        std::none_of(options.grafts.begin(), options.grafts.end(), [&](const GraftSource& source) {
            return source.name == options.default_graft;
        })) {
        throw product::OptionConflict({"default-graft", "graft"},
                                      "--default-graft '" + options.default_graft +
                                          "' does not name a --graft");
    }
    if (original_cache_selected && hybrid_cache_selected) {
        throw std::invalid_argument(
            "--use-original-prefix-caching and --use-alt-prefix-caching select different prefix "
            "caching systems");
    }
    // The hybrid prefix cache is the default. What only the checkpoint catalog serves selects the
    // catalog instead: one of its options, several devices, disabled prefix reuse (the hybrid
    // cache cannot be off) or a graft (a direct graft lives in a catalog shared-prefix slot).
    // A named --use-alt-prefix-caching keeps the hybrid cache, also over several devices, and
    // rejects the others below.
    const char* catalog_option = legacy_cache_flag;
    if (catalog_option == nullptr && options.devices.size() > 1) { catalog_option = "--devices"; }
    if (catalog_option == nullptr && !options.allow_prefix_reuse) {
        catalog_option = "--no-prefix-reuse";
    }
    if (catalog_option == nullptr && !options.grafts.empty()) { catalog_option = "--graft"; }
    if (catalog_option == nullptr && options.kvmem.selected_tokens != 0) {
        catalog_option = "--kvmem";
    }
    if (catalog_option == nullptr && options.derive_session_keys) {
        catalog_option = "--derive-session-keys";
    }
    options.context_cache.mode =
        hybrid_cache_selected || (!original_cache_selected && catalog_option == nullptr)
            ? ContextCacheMode::Hybrid
            : ContextCacheMode::Legacy;
    if (!kv_capacity_explicit) {
        // The hybrid cache turns every Device page no active request holds into block cache, so
        // it sizes the KV pool to free VRAM unless a capacity is given. The checkpoint catalog
        // shares one --max-context window among up to eight requests; past eight that window
        // holds too few pages to give each request one (2048 tokens are 32 pages of 64), so the
        // pool takes free VRAM too, up to a window per request. KVMem's device pool is its B+R
        // window: the rest of each sequence's KV lives in the pinned Host tier, so the device
        // capacity is the window, not --max-context.
        options.kv_capacity =
            options.kvmem.selected_tokens != 0
                ? KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(
                      options.kvmem.device_tokens()))
                : (options.context_cache.mode == ContextCacheMode::Hybrid ||
                           options.max_concurrency > kMaximumSpeculativeRows
                       ? KvCapacityPolicy::automatic()
                       : KvCapacityPolicy::explicit_capacity(options.max_context));
    }
    if (options.context_cache.mode == ContextCacheMode::Hybrid) {
        if (legacy_cache_flag != nullptr) {
            throw std::invalid_argument(std::string(legacy_cache_flag) +
                                        " configures the checkpoint catalog and cannot be "
                                        "combined with --use-alt-prefix-caching");
        }
        if (!options.allow_prefix_reuse) {
            throw product::OptionConflict(
                {"use-alt-prefix-caching", "prefix-reuse"},
                "--use-alt-prefix-caching cannot be combined with --no-prefix-reuse");
        }
        if (hybrid_cache_selected) {
            options.hybrid_cache_flag = "--use-alt-prefix-caching";
        } else if (hybrid_option_flag != nullptr) {
            options.hybrid_cache_flag = hybrid_option_flag;
        }
    } else if (hybrid_option_flag != nullptr &&
               std::string_view(hybrid_option_flag) == "--prefix-cache-file") {
        // The families with an Engine core of their own also save their context caches to it,
        // which the catalog's options configure; the server refuses it for the other families
        // once it knows the artifact's.
        options.hybrid_cache_flag  = hybrid_option_flag;
        options.catalog_cache_flag =
            original_cache_selected ? "--use-original-prefix-caching" : catalog_option;
    } else if (hybrid_option_flag != nullptr) {
        throw std::invalid_argument(
            std::string(hybrid_option_flag) + " configures the hybrid prefix cache, and " +
            (original_cache_selected ? "--use-original-prefix-caching" : catalog_option) +
            " selects the checkpoint catalog");
    }
    if (std::filesystem::path& file = options.context_cache.hybrid.persistent_file;
        !file.empty()) {
        if (host_cache_budget_explicit && !options.context_cache.host_cache_auto &&
            options.context_cache.host_cache_budget_bytes == 0) {
            throw product::OptionConflict(
                {"prefix-cache-file", "host-cache-mib"},
                "--prefix-cache-file saves the Host tier, which --host-cache-mib 0 removes");
        }
        // Resolved now, so the save at shutdown writes where startup read, and checked now, so
        // an unusable location fails at launch rather than after a session of caching.
        file = std::filesystem::absolute(file).lexically_normal();
        std::error_code error;
        if (std::filesystem::is_directory(file, error)) {
            throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                        " is a directory; name a file in it");
        }
        if (!std::filesystem::is_directory(file.parent_path(), error)) {
            throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                        ": the directory " + file.parent_path().string() +
                                        " does not exist");
        }
    }
    if (kv_headroom_mib.has_value()) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw product::OptionConflict({"kv-headroom-mib", "kv-capacity"},
                                          "--kv-headroom-mib requires --kv-capacity auto");
        }
        options.kv_capacity = KvCapacityPolicy::automatic(*kv_headroom_mib << 20);
    }
    if (long_anchor_spacing_explicit && !options.context_cache.automatic_long_anchors) {
        throw product::OptionConflict({"long-anchor-spacing", "auto-long-anchors"},
                                      "--long-anchor-spacing requires --auto-long-anchors");
    }
    if (!options.allow_prefix_reuse) {
        if (context_capacity_explicit) {
            std::vector<std::string> settings{"prefix-reuse"};
            settings.insert(settings.end(), std::begin(kContextCapacitySettings),
                            std::end(kContextCapacitySettings));
            throw product::OptionConflict(
                std::move(settings),
                "--no-prefix-reuse cannot be combined with context-cache capacity options");
        }
        if (options.context_cache.host_cache_sharing.value_or(false)) {
            throw product::OptionConflict(
                {"prefix-reuse", "host-cache-sharing"},
                "--no-prefix-reuse cannot be combined with --host-cache-sharing");
        }
        if (options.auto_prefix_grid) {
            throw product::OptionConflict(
                {"prefix-reuse", "auto-prefix-grid"},
                "--no-prefix-reuse cannot be combined with --auto-prefix-grid");
        }
        if (options.derive_session_keys) {
            throw product::OptionConflict(
                {"prefix-reuse", "derive-session-keys"},
                "--no-prefix-reuse cannot be combined with --derive-session-keys");
        }
        if (!options.slot_save_path.empty()) {
            throw product::OptionConflict(
                {"prefix-reuse", "slot-save-path"},
                "--no-prefix-reuse cannot be combined with --slot-save-path");
        }
        if (!options.context_cache.disk_kv_path.empty()) {
            throw product::OptionConflict(
                {"prefix-reuse", "disk-kv-path"},
                "--no-prefix-reuse cannot be combined with --disk-kv-path");
        }
        if (options.context_cache.host_cache_sharing.value_or(false)) {
            throw product::OptionConflict(
                {"prefix-reuse", "host-cache-sharing"},
                "--no-prefix-reuse cannot be combined with --host-cache-sharing");
        }
        options.context_cache.host_cache_sharing.reset();
        options.context_cache.enabled                = false;
        options.context_cache.host_state_slots       = 0;
        options.context_cache.host_kv_capacity_bytes = 0;
    }
    if (options.context_cache.disk_kv_path.empty() &&
        (options.context_cache.disk_kv_restore || options.context_cache.disk_kv_directstorage ||
         options.context_cache.disk_kv_capacity_bytes != 0)) {
        throw product::OptionConflict(
            {"disk-kv-path", "disk-kv-restore", "disk-kv-directstorage", "disk-kv-gib"},
            "--disk-kv-restore, --disk-kv-directstorage and --disk-kv-gib need --disk-kv-path");
    }
    if (!options.devices.empty() && device_explicit) {
        throw std::invalid_argument("--device and --devices are mutually exclusive");
    }
    if (!options.copies.empty()) {
        if (device_explicit || !options.devices.empty()) {
            throw product::OptionConflict({"copies", "devices"},
                                          "--copies names every copy's devices: it excludes "
                                          "--device and --devices");
        }
        if (options.router()) {
            throw product::OptionConflict({"copies", "models-dir", "models-preset"},
                                          "--copies serves one model: give an artifact path");
        }
        // The server's own options are checked against the copy with the most devices; each
        // copy's are parsed again with its devices (copy_options).
        for (const std::string& devices : options.copies) {
            std::vector<int> list = parse_device_list(devices);
            if (list.size() > options.devices.size()) { options.devices = std::move(list); }
        }
    }
    if (!options.stage_layers.empty() && options.devices.size() < 2) {
        throw product::OptionConflict(
            {"stage-layers", "devices"}, "--stage-layers needs --devices naming more than one device");
    }
    if (options.tensor_parallel && options.devices.size() < 2) {
        throw product::OptionConflict({"tensor-parallel", "devices"},
                                      "--tensor-parallel needs --devices naming more than one device");
    }
    product::check_tensor_split(options.tensor_split, options.devices.size(),
                                options.tensor_parallel);
    product::check_tensor_attention(options.tensor_attention, options.tensor_parallel);
    product::check_expert_placement(options.expert_placement, options.tensor_parallel);
    product::check_tensor_parallel_transport(options.tensor_parallel_transport,
                                             options.tensor_parallel);
    product::check_tensor_parallel_partials(options.tensor_parallel_prompt_partials,
                                            options.tensor_parallel);
    if (options.request_log_max_mib != 0 && options.request_log_jsonl.empty()) {
        throw product::OptionConflict({"request-log-max-mib", "request-log-jsonl"},
                                      "--request-log-max-mib requires --request-log-jsonl");
    }
    if (options.auto_save_evicted && options.slot_save_path.empty()) {
        throw product::OptionConflict({"auto-save-evicted", "slot-save-path"},
                                      "--auto-save-evicted requires --slot-save-path");
    }
    if (!options.context_cache.host_cache_auto &&
        (host_cache_reserve_explicit || options.context_cache.host_cache_max_bytes ||
         options.context_cache.host_cache_percent)) {
        throw product::OptionConflict(
            {"host-cache-reserve-mib", "host-cache-max-mib", "host-cache-percent", "host-cache-mib"},
            "--host-cache-reserve-mib, --host-cache-max-mib and --host-cache-percent size "
            "--host-cache-mib auto");
    }
    if (host_cache_budget_explicit) {
        // The budget is the one host RAM ceiling; the two component flags would silently
        // fight it, and their independent-allocation semantics are exactly what the budget
        // exists to replace.
        if (host_state_slots_explicit || host_kv_mib_explicit) {
            throw product::OptionConflict(
                {"host-cache-mib", "host-state-slots", "host-kv-mib"},
                "--host-cache-mib cannot be combined with --host-state-slots or --host-kv-mib: "
                "the budget derives both Host state slots and Host KV bytes");
        }
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.stats_port > 65535) {
        throw std::invalid_argument("--stats-port must be in [1,65535]");
    }
    if (options.stats_port != 0 && options.stats_port == options.port) {
        throw product::OptionConflict({"stats-port", "port"}, "--stats-port must differ from --port");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    // KVMem's explicit device capacity is its B+R window; --max-context bounds the logical
    // context whose history the Host tier keeps.
    if (options.kvmem.selected_tokens == 0 &&
        options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw product::OptionConflict({"kv-capacity", "max-context"},
                                      "--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1," +
                                    std::to_string(kMaximumConcurrency) + "] or auto");
    }
    // MTP drafts while at most kMaximumSpeculativeRows requests decode and runs ordinary rounds
    // past that; a block drafter's slots serve at most that many requests.
    if (options.speculative.backend != SpeculativeBackend::None &&
        options.speculative.backend != SpeculativeBackend::Mtp) {
        if (options.max_concurrency_auto) {
            options.max_concurrency = std::min(options.max_concurrency, kMaximumSpeculativeRows);
        } else if (options.max_concurrency > kMaximumSpeculativeRows) {
            throw product::OptionConflict(
                {"spec", "max-concurrency"},
                "a block drafter runs at most " + std::to_string(kMaximumSpeculativeRows) +
                    " requests at once. Use --max-concurrency " +
                    std::to_string(kMaximumSpeculativeRows) + " or less, --spec mtp or --spec none");
        }
    }
    if (!options.max_pending_requests_given) {
        options.max_pending_requests = std::max(16U, options.max_concurrency);
    }
    // MTP drafts while at most kMaximumSpeculativeRows requests decode and runs ordinary rounds
    // past that; a block drafter's slots serve at most that many requests.
    if (options.speculative.backend != SpeculativeBackend::None &&
        options.speculative.backend != SpeculativeBackend::Mtp) {
        if (options.max_concurrency_auto) {
            options.max_concurrency = std::min(options.max_concurrency, kMaximumSpeculativeRows);
        } else if (options.max_concurrency > kMaximumSpeculativeRows) {
            throw product::OptionConflict(
                {"spec", "max-concurrency"},
                "a block drafter runs at most " + std::to_string(kMaximumSpeculativeRows) +
                    " requests at once. Use --max-concurrency " +
                    std::to_string(kMaximumSpeculativeRows) + " or less, --spec mtp or --spec none");
        }
    }
    if (!options.max_pending_requests_given) {
        options.max_pending_requests = std::max(16U, options.max_concurrency);
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (!options.banned_scripts.empty()) {
        try {
            options.banned_scripts = text::normalize_banned_scripts(options.banned_scripts);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("--banned-script: ") + e.what());
        }
        if (!options.structured_output) {
            throw std::invalid_argument("--banned-script requires --structured-output");
        }
    }
    if (options.strict_tools != ninfer::StrictTools::Declared && !options.structured_output) {
        throw product::OptionConflict({"strict-tools", "structured-output"},
                                      "--strict-tools requires --structured-output");
    }
    if (options.unconstrained_response_format && options.structured_output) {
        throw product::OptionConflict(
            {"unconstrained-response-format", "structured-output"},
            "--unconstrained-response-format conflicts with --structured-output");
    }
    product::apply_default_draft_widths(options.speculative, draft_width_explicit,
                                        ngram_width_explicit);
    product::apply_automatic_speculation(options.speculative, spec_explicit);
    options.kv_cache_automatic = !kv_dtype_explicit;
    product::validate_speculative_cli_options(options.speculative);
    if (options.vision_adaptive_video && !options.enable_vision) {
        throw product::OptionConflict({"vision-adaptive-video", "vision"},
                                      "--vision-adaptive-video requires --vision");
    }
    if ((options.vision_residency == VisionResidency::Overlay ||
         options.vision_residency == VisionResidency::Cpu) &&
        !options.enable_vision) {
        throw product::OptionConflict({"vision-residency", "vision"},
                                      "--vision-residency overlay or cpu requires --vision");
    }
    // A CPU encode grows with the square of an item's patches: 256 merged tokens (about 512x512
    // pixels) keeps one to a few seconds.
    if (options.vision_residency == VisionResidency::Cpu && !vision_max_merged_explicit) {
        options.vision_max_merged_tokens = 256;
    }
    if (options.enable_thinking == false && options.default_reasoning_effort &&
        *options.default_reasoning_effort != RequestedReasoningEffort::None) {
        throw product::OptionConflict({"default-reasoning-effort", "thinking"},
                                      "--default-reasoning-effort conflicts with --no-thinking");
    }
    if (options.cuda_graph_allowance_mib != 0 && options.cuda_graph_mode == CudaGraphMode::Off) {
        throw product::OptionConflict(
            {"cuda-graph-allowance-mib", "cuda-graph"},
            "--cuda-graph-allowance-mib requires CUDA graphs (omit --no-cuda-graph)");
    }
    // The GDN conv-record workspace admits at most 16 verification columns when the batch holds
    // more than one request, so a wider ngram proposal is admitted only for one active request.
    if (options.speculative.ngram_draft_tokens > 15 && options.max_concurrency != 1) {
        throw product::OptionConflict({"ngram-draft-tokens", "max-concurrency"},
                                      "--ngram-draft-tokens above 15 requires --max-concurrency 1");
    }
    if (options.ngram_native_sessions && options.speculative.ngram_archive_bytes == 0) {
        throw product::OptionConflict({"ngram-native-sessions", "ngram-archive-mib"},
                                      "--ngram-native-sessions requires --ngram-archive-mib");
    }
    if (options.default_max_tokens && *options.default_max_tokens <= 0) {
        throw std::invalid_argument("--default-max-tokens must be positive");
    }
    if (!artifact_given && !options.router()) {
        throw std::invalid_argument(
            "artifact path is required (or --models-dir / --models-preset for router mode)");
    }
    if (artifact_given && options.router()) {
        throw std::invalid_argument(
            "router mode takes its models from --models-dir / --models-preset, not an artifact "
            "path");
    }
    if (options.memory_plan && (options.router() || !options.copies.empty())) {
        throw product::OptionConflict({"memory-plan", "models-dir", "models-preset", "copies"},
                                      "--memory-plan measures one model on its devices: give an "
                                      "artifact path without --copies");
    }
    if (options.sleep_idle_seconds != 0 && !options.suspend.enabled && !options.router()) {
        throw product::OptionConflict({"sleep-idle-seconds", "model-suspend"},
                                      "--sleep-idle-seconds requires --model-suspend");
    }
    return options;
}

} // namespace

ServeOptions parse_serve_options(const product::CommandLine& command_line) {
    ServeOptions options;
    if (command_line.version) {
        options.version_requested = true;
        return options;
    }
    if (command_line.help) {
        options.help_requested = true;
        return options;
    }
    std::vector<std::string> effective;
    const bool artifact_given = command_line.artifact.has_value();
    options                   = product::parse_layered(
        command_line.layer_arguments(), kSettingAliases,
        [&](const std::vector<std::string>& arguments, std::vector<product::OptionSpan>* spans) {
            return parse_serve_arguments(artifact_given, arguments, spans);
        },
        &effective);
    if (artifact_given) { options.artifact_path = *command_line.artifact; }
    options.effective_arguments =
        product::redact_arguments(std::move(effective), {"--api-key", "--admin-token"});
    options.startup_argv        = {command_line.program};
    if (artifact_given) { options.startup_argv.push_back(*command_line.artifact); }
    options.startup_argv.insert(options.startup_argv.end(), options.effective_arguments.begin(),
                                options.effective_arguments.end());
    // Router options apply to the router; every other argument of each layer is each model's.
    for (const product::ArgumentLayer& layer : command_line.layers) {
        product::ArgumentLayer model_layer{.source = layer.source, .arguments = {}};
        for (std::size_t i = 0; i < layer.arguments.size(); ++i) {
            const std::string& argument = layer.arguments[i];
            if (router_option(argument)) {
                ++i;
                continue;
            }
            if (argument == "--models-autoload" || argument == "--no-models-autoload") { continue; }
            model_layer.arguments.push_back(argument);
        }
        options.model_layers.push_back(std::move(model_layer));
    }
    return options;
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options = parse_serve_options(
        product::read_command_line(argc, argv, product::PositionalArtifact::Taken));
    std::vector<std::string> startup;
    for (int i = 0; i < argc; ++i) { startup.emplace_back(argv[i] == nullptr ? "" : argv[i]); }
    options.startup_argv =
        product::redact_arguments(std::move(startup), {"--api-key", "--admin-token"});
    return options;
}

ServeOptions copy_options(const ServeOptions& options, std::size_t index) {
    product::CommandLine command_line{.program  = options.startup_argv.front(),
                                      .artifact = options.artifact_path,
                                      .layers   = options.model_layers};
    command_line.layers.push_back(
        {.source = "--copies", .arguments = {"--devices", options.copies.at(index)}});
    ServeOptions copy = parse_serve_options(command_line);
    if (index != 0) {
        const std::string suffix = ".copy" + std::to_string(index + 1);
        for (std::filesystem::path* path :
             {&copy.context_cache.hybrid.persistent_file, &copy.context_cache.disk_kv_path,
              &copy.hybrid_experts.map}) {
            if (!path->empty()) { *path += suffix; }
        }
    }
    return copy;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

} // namespace ninfer::serve
