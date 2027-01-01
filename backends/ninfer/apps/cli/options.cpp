#include "options.h"
#include "product/hub/hub.h"
#include "product/kv_resident_options.h"
#include "product/loop_depth_options.h"
#include "product/loop_kv_options.h"
#include "product/launch_config/launch_config.h"
#include "product/option_layers.h"
#include "product/ngram_table_options.h"
#include "product/hybrid_expert_options.h"
#include "product/post_thinking_options.h"
#include "product/reasoning_loop_options.h"
#include "product/rope_yarn_options.h"
#include "product/tensor_split_options.h"
#include "product/speculative_options.h"
#include "text/bad_words.h"
#include "text/banned_scripts.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

// Same shape as serve's --devices: the ordered devices the model's pipeline stages run on.
// Repeating an id puts several stages on one card, which exercises the split path without a
// second GPU. Existence is checked at engine startup; this only parses the shape.
constexpr std::size_t kMaximumDevices = 8;
std::vector<int> parse_device_list(std::string_view text) {
    std::vector<int> devices;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string_view piece =
            text.substr(start, comma == std::string_view::npos ? std::string_view::npos
                                                               : comma - start);
        if (piece.empty()) { throw std::invalid_argument("--devices entries must not be empty"); }
        const std::string entry(piece);
        const std::uint64_t raw = parse_u64(entry.c_str(), "devices");
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("invalid devices: " + entry);
        }
        devices.push_back(static_cast<int>(raw));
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
        counts.push_back(parse_u32(entry.c_str(), "stage-layers", false));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    return counts;
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<float>(value);
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "fp16") { return KvCacheStorage::Float16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    // RotorQuant rk8v4: rotated INT8 keys with a packed signed int4 value plane. Opt-in.
    if (text == "rk8v4") { return KvCacheStorage::RotatedInt8KeyInt4ValueGroup64; }
    // rk4v4: rotated 4-bit Lloyd-Max keys with rk8v4's packed int4 value plane. Opt-in.
    if (text == "rk4v4") { return KvCacheStorage::RotatedLloyd4KeyInt4Value; }
    // rk4v4-e8: rotated E8-snapped int4 keys with the rk8v4 value plane. Opt-in.
    if (text == "rk4v4-e8") { return KvCacheStorage::RotatedInt4KeyInt4ValueE8; }
    // rk2v4-e8: rotated keys as E8 root codes, two bytes per eight dimensions. Opt-in.
    if (text == "rk2v4-e8") { return KvCacheStorage::RotatedE8RootKeyInt4Value; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (text == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    // bf16p: BF16 rows packed losslessly into 392 bytes (bf16p_codec.cuh). Opt-in.
    if (text == "bf16p") { return KvCacheStorage::Bf16Packed; }
    // sk4v4, sk4v2, sk2v2: pages sealed with a trellis code, N bits a key and M a value. Opt-in.
    if (text == "sk4v4") { return KvCacheStorage::SealedK4V4; }
    if (text == "sk4v2") { return KvCacheStorage::SealedK4V2; }
    if (text == "sk2v2") { return KvCacheStorage::SealedK2V2; }
    // mxfp8: E4M3 values over a power-of-two scale per 32 (Inkling 2's default; Flint, Muse
    // Glimmer and Mistral 5 Nano take it too).
    if (text == "mxfp8") { return KvCacheStorage::Mxfp8; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text));
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

// Spellings of one setting: a later layer's option replaces an earlier layer's other spelling.
constexpr product::SettingAlias kSettingAliases[] = {
    {"device", "devices"},
    {"vram-headroom-mib", "kv-headroom-mib"},
    {"full-draft-head", "lm-head-draft"},
    {"json-schema", "json"},
    {"vision-offload", "vision-residency"},
    {"vision-cpu", "vision-residency"},
    {"lora-scaled", "lora"},
    {"control-vector-scaled", "control-vector"},
};

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "none" || text == "off") { return ReasoningEffort::None; }
    if (text == "minimal") { return ReasoningEffort::Minimal; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "max") { return ReasoningEffort::Max; }
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> (--prompt <text>|--messages <messages.json>) [options]\n"
           "\n"
           "Runs one generation: the answer streams to stdout, reasoning and diagnostics\n"
           "to stderr.\n" +
           std::string(ninfer::product::hub::kArtifactReferenceHelp) +
           "  --help, -h                    show this help and exit\n"
           "  --version                     print the build version and exit\n"
           "  --config FILE                 read options from a launch configuration file\n"
           "                                (`key = value` lines, docs/cli.md); repeatable,\n"
           "                                each later file and the command line override\n"
           "                                earlier ones; a file's `model` names the artifact\n"
           "  Every switch below also takes a --no- form, which turns it off.\n"
           "\n"
           "INPUT\n"
           "  --prompt TEXT                 one user message\n"
           "  --messages FILE               a JSON chat transcript; message content accepts\n"
           "                                text, image/image_url and video/video_url parts,\n"
           "                                whose sources may be local paths, HTTP(S) URLs\n"
           "                                or base64 data URIs\n"
           "  --chat-template FILE          replace the artifact's chat template\n"
           "\n"
           "CONTEXT\n"
           "  --max-context N               context ceiling in tokens (default 2048)\n"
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
           "  --max-new N                   cap on generated tokens (default 128)\n"
           "  --device N                    CUDA device index (default 0)\n"
           "  --devices A,B,...             one pipeline stage per listed GPU, each owning\n"
           "                                its layers' weights, KV cache and state, the\n"
           "                                first also the embedding, head and round state;\n"
           "                                the cards may differ where the build runs on\n"
           "                                each, and a repeated id (--devices 0,0)\n"
           "                                exercises the path on one GPU\n"
           "  --stage-layers A,B,...        layers per stage (default: split by each GPU's\n"
           "                                free memory)\n"
           "  --tensor-parallel             the --devices share every layer: GDN heads, KV\n"
           "                                heads, dense FFN rows or MoE experts; head and\n"
           "                                MTP on the first (Qwen3.5-core models;\n"
           "                                the other MoE families divide only their routed\n"
           "                                experts)\n"
           "  --tensor-split A,B,...        relative share of each --devices entry (default:\n"
           "                                by each card's measured bandwidth and free memory)\n" +
           std::string(ninfer::product::kTensorAttentionHelp) +
           std::string(ninfer::product::kExpertPlacementHelp) +
           std::string(ninfer::product::kTensorParallelTransportHelp) +
           std::string(ninfer::product::kTensorParallelPartialsHelp) +
           std::string(ninfer::product::kInvariantAttentionHelp) +
           std::string(ninfer::product::kSteeringHelp) +
           "  --expert-residency device|host|disk  MoE experts on GPU (default), in pinned\n"
           "                                host memory, or in artifact files\n"
           "  --embedding-residency auto|device|host  token embedding on GPU or in mapped\n"
           "                                pinned host memory, read in place (default auto:\n"
           "                                host beside Mistral 5 Nano's host or disk experts)\n"
           "  --expert-cache-mib N|auto     persistent GPU cache (default auto); native Qwen,\n"
           "                                Gemma and Flint allow 0 (layer banks only).\n"
           "                                Flash-Next GGUF caps slots including loans at N MiB.\n"
           "                                Disk slots must hold one full layer call\n" +
           std::string(ninfer::product::kHybridExpertHelp) +
           std::string(ninfer::product::kNgramTableHelp) +
           "  --no-cuda-graph               decode without CUDA Graphs\n"
           "  --cuda-graph                  enable graphs for host or disk experts on\n"
           "                                Windows and WSL2 (already on for Flash-Next)\n"
           "  --gpu-clock-floor MHZ         hold the GPUs' graphics clock at MHZ or more while\n"
           "                                a request runs, so pipeline stages do not wait at\n"
           "                                idle clocks (needs administrator or root rights)\n"
           "\n"
           "KV CACHE\n"
           "  --kv-capacity N|auto          KV capacity in tokens (default --max-context);\n"
           "                                auto sizes the pool from free memory\n"
           "  --kv-headroom-mib N           memory --kv-capacity auto leaves free (default\n"
           "                                " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "); alias --vram-headroom-mib\n"
           "  --kv-host-mib N|auto          Qwen3.5 family, one device, Linux: extend the KV\n"
           "                                pool past the device by N MiB of pinned host\n"
           "                                memory the GPU reads across the bus (default 0,\n"
           "                                off); auto: enough for --max-context\n"
           "  --kv-dtype T                  bf16 (default), int8, fp8, rk8v4, rk4v4,\n"
           "                                rk4v4-e8, rk2v4-e8, nvfp4, k8v4, bf16p,\n"
           "                                sk4v4, sk4v2 or sk2v2;\n"
           "                                fp16: Flash-Next, Gemma 4, Flint and Muse\n"
           "                                Glimmer; mxfp8: Inkling 2 (its default), Flint,\n"
           "                                Muse Glimmer and Mistral 5 Nano\n" +
           std::string(product::kKvResidentHelp) + std::string(product::kLoopKvHelp) +
           std::string(product::kLoopDepthHelp) +
           "\n"
           "SPECULATIVE DECODING\n"
           "  --spec none|mtp|dmtp|dflash|dflash2|dspark|dspine\n"
           "                                speculative decoding backend (default: dflash2\n"
           "                                with 4 drafts for Flash-Next host experts on one\n"
           "                                device whose artifact has that drafter, mtp with\n"
           "                                3 for those over pipeline stages or with only the\n"
           "                                MTP block, for Edge0 device experts serving one\n"
           "                                request at a time and for Gemma 4 host or disk\n"
           "                                experts whose artifact has the drafter, dspark\n"
           "                                with 3 adapting for Inkling 2 serving one\n"
           "                                request at a time whose artifact has its\n"
           "                                drafter, dflash2 for Muse Glimmer with its\n"
           "                                drafter up to 2 slots (7 drafts for one slot\n"
           "                                on a single Volta or newer GPU, 4 otherwise),\n"
           "                                else none; dspark: the release's\n"
           "                                DSpark drafter\n"
           "                                (DeepSeek-V4.1, Inkling 2); dflash2 on Inkling 2:\n"
           "                                incoai's DFlash2 drafter; on Muse Glimmer: the\n"
           "                                release's assistant; dflash and dspark on\n"
           "                                the Gemma 4 31B: the artifact's DFlash or DSpark\n"
           "                                drafter;\n"
           "                                dmtp: Qwen4-35B-A3B MTP and 1..6 more drafts\n"
           "                                (7 total by default); dspine: DSpine)\n"
           "  --draft-model PATH            DMTP or DSpine drafter artifact trained for\n"
           "                                this model\n"
           "  --draft-tokens N              drafts per round, 1..15 (Flash-Next dflash2: 1..7;\n"
           "                                Mistral 5 Nano mtp: 1..3;\n"
           "                                Inkling 2 dflash2: 1..7, 7 the default;\n"
           "                                Muse Glimmer with --spec dflash2: up to 15,\n"
           "                                the block less one by default;\n"
           "                                dspark: up to its block of 5, the default, 7 for\n"
           "                                Inkling 2; Gemma 4 dflash and dspark: 1..7;\n"
           "                                dspine: up to its block less one, 7 for Gemma 4,\n"
           "                                Flint and DeepSeek-V4.1)\n"
           "  --draft-tree N                Muse DFlash2: 1..31 nodes (one slot, F16 KV, greedy)\n"
           "  --draft-gemv-order            Muse DFlash2: keep single-token NVFP4 sums during\n"
           "                                verification (one GPU and slot, F16 KV, slower)\n"
           "  --no-draft-probes             Muse DFlash2 with one slot: skip timed switches\n"
           "                                to plain decode (requires fixed draft width)\n"
           "  --draft-min-joint-p P         Muse DFlash2, one slot: stop after cumulative\n"
           "                                confidence falls to P or below (0..1)\n"
           "  --draft-min-p P               draft probability floor 0..1 for Flash-Next MTP,\n"
           "                                DFlash2 and DSpine; Gemma 4 MTP, DSpark and\n"
           "                                DSpine; Flint and DeepSeek-V4.1 DSpine;\n"
           "                                Inkling 2 DSpark, DFlash2 and DSpine; Muse\n"
           "                                Glimmer DFlash2; and Mistral 5 Nano MTP. Verify\n"
           "                                through the first draft at or below P. Default 0\n"
           "                                with --spec, 0.5 for automatic Flash-Next MTP,\n"
           "                                Inkling 2 DSpark and Nano MTP with RAM or disk\n"
           "                                experts (0.8 on Turing), 0.7 for automatic\n"
           "                                DFlash2, 0.9 for automatic MTP of six drafts\n"
           "                                (Qwen4-35B-A3B, Gemma 4 26B-A4B).\n"
           "  --draft-confidence C          dspark: verify drafts while their confidence is\n"
           "                                at least C, 0..1 (default 0.5; 0 keeps every draft)\n"
           "  --draft-experts N             dspark: each drafter block keeps its N most routed\n"
           "                                experts on the GPU, 3..128 (0 keeps all; default 64\n"
           "                                with the STQ drafter and host or disk experts,\n"
           "                                else all)\n"
           "  --lm-head-draft               draft with the optimized proposal head, which\n"
           "                                the artifact must store (the default when it does)\n"
           "  --full-draft-head             draft with the full output head even when the\n"
           "                                artifact stores a proposal head\n"
           "  --mtp-attention-window auto|N the MTP draft head attends to its first 64 keys\n"
           "                                and the newest N before its query, not the\n"
           "                                whole history; verification is unchanged; 0\n"
           "                                reads the whole history (default auto: Qwen3.5-\n"
           "                                core models the newest 4096 from position 32768)\n"
           "  --ngram-draft-tokens 0..63    copy up to that many tokens per round from\n"
           "                                earlier prompt, tool-result or output text that\n"
           "                                the last --ngram-min-match tokens match,\n"
           "                                verified alongside --spec; on with 15 whenever\n"
           "                                --spec is set, 0 disables it\n"
           "  --ngram-min-match N           shortest match a copy is drawn from, 4..64\n"
           "                                (default 12)\n"
           "  --lookup-ngram N              context-lookup drafting: the last N tokens are\n"
           "                                matched against the sequence so far and what\n"
           "                                followed is proposed, alone (Flint, Hy4-Flash,\n"
           "                                DeepSeek-V4.1, Inkling 2, Mistral 5 Nano, Muse\n"
           "                                Glimmer) or where the drafter's proposal would be\n"
           "                                (default 0: off; without --spec 8 on Flint and\n"
           "                                beside the MTP of Qwen4-35B-A3B, Gemma 4 26B-A4B\n"
           "                                and Mistral 5 Nano)\n"
           "  --lookup-draft-tokens N       drafts a context lookup proposes a round, apart\n"
           "                                from --draft-tokens: 1..63 on Flash-Next's family\n"
           "                                (past 15 with device-resident GGUF experts on\n"
           "                                one device), 1..127 on Muse Glimmer (1..63 with\n"
           "                                sealed KV, above 15 may extend DFlash2), 1..7\n"
           "                                on other families\n"
           "                                (default 31 on a wide route, 7 elsewhere, 3 on\n"
           "                                Inkling 2, DeepSeek-V4.1 and Hy4-Flash)\n"
           "\n"
           "PRECISION & KERNELS (off by default)\n"
           "  --lm-head-q4 | --lm-head-q6   store the output head as Q4 or Q6 while loading\n"
           "  --embedding-q4 | --embedding-q6\n"
           "                                store the token embedding as Q4 or Q6 while\n"
           "                                loading\n"
           "  --mtp-experts-q4              Qwen3.6-35B-A3B: store the MTP layer's routed\n"
           "                                experts in the text layers' formats\n"
           "  --gdn-state-fp16              keep the GDN recurrent state in FP16\n"
           "  --mlp-a8-decode               integer-activation MLP gate_up at decode and\n"
           "                                verify widths\n"
           "  --no-prefill-a8               return full prefill tiles to their A16 routes,\n"
           "                                which is how the integer routes are measured on\n"
           "                                a whole request\n"
           "  --fp8-fuse-rmsnorm            fuse attention and MLP norms with FP8 A8 quantization\n"
           "  --fp8-fuse-gated-norm         fuse GDN output norm with FP8 A8 quantization\n"
           "  --ada-fp8                     allow FP8 A8 on Ada for Qwen3.5 and Qwen4Exp\n"
           "                                (requires a build with sm_89). Qwen3.5 requires\n"
           "                                Ada or Blackwell on every rank. Qwen4Exp uses\n"
           "                                A16 on older ranks. Off by default.\n"
           "  --nvfp4-w4a8-int              NVFP4 weights on int8 tensor cores (W4A8): the\n"
           "                                stored E2M1 codes feed an s8 MMA mainloop, prefill\n"
           "                                and decode alike; the route band picks MMQ (own)\n"
           "                                or grouped (unified), T<=8 runs the row-form kernel\n"
           "  --nvfp4-w4a16                 on a native-FP4 card, run NVFP4 weights on the\n"
           "                                dequantising A16 routes instead of W4A4 (no-op\n"
           "                                elsewhere; wins over --nvfp4-w4a8-int)\n"
           "  --int4-w4a8                   packed INT4 weights (Muse Glimmer INT4): INT8\n"
           "                                activations, one scale a token, as the release was\n"
           "                                trained; default BF16\n"
           "  --fast-prefill                lossy prompt routes past the defaults (Qwen3.5\n"
           "                                core: --prefill-cublas. Mistral 5: Q8 dense products\n"
           "                                except on Volta, Turing, A100-class and RTX A6000.\n"
           "                                Experts: E4M3 on Ada and Blackwell, int8 on Ampere.\n"
           "                                Muse Glimmer on Ada: int8 for NVFP4 blocks).\n"
           "                                Decode keeps its usual routes. Off by\n"
           "                                default\n"
           "  --prefill-cublas              hand wide prefill GEMMs to cuBLAS: a large\n"
           "                                prefill speedup for a small perplexity cost;\n"
           "                                wants a larger --prefill-chunk\n"
           "  --no-prefill-cublas-projections\n"
           "                                with --prefill-cublas, keep the attention and\n"
           "                                GDN input projections off that route\n"
           "  --rope-yarn                   past the model's native window, apply Qwen's\n"
           "                                YaRN at factor --max-context / native instead of\n"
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
           "SAMPLING\n"
           "  --temperature F               0 or more\n"
           "  --top-p F                     0..1\n"
           "  --top-k N                     0..64\n"
           "  --min-p F                     0..1\n"
           "  --presence-penalty F          any finite value\n"
           "  --frequency-penalty F         any finite value\n"
           "  --seed N                      fixed random seed\n"
           "  --greedy                      force temperature 0 (exact argmax)\n"
           "  --gumbel-sampling             draw sampled tokens by Gumbel-max over keyed\n"
           "                                noise, and MTP-style and DSpark drafts as the\n"
           "                                drafter's draws under the same noise: other\n"
           "                                tokens than the default draw for the same seed\n"
           "                                (default off)\n"
           "  --post-thinking               sample the answer of a thinking request with the\n"
           "                                post-thinking preset (temperature 0.2) from the\n"
           "                                token after its reasoning closes (default off)\n"
           "  --post-thinking-temperature F 0 or more; implies --post-thinking\n"
           "  --post-thinking-top-p F       0..1; implies --post-thinking\n"
           "  --post-thinking-top-k N       0..64; implies --post-thinking\n"
           "  --post-thinking-sampler temp=F,top_p=F,top_k=N[,min_p=F,presence=F,frequency=F]\n"
           "                                the same fields in one flag\n"
           "  --stop-token-id N             stop on this token id; repeatable\n"
           "  --stop TEXT                   stop on this answer text; repeatable\n"
           "  --reasoning-stop TEXT         stop on this reasoning text; repeatable\n"
           "\n"
           "THINKING (off by default; an explicit effort or budget enables it)\n"
           "  --no-thinking                 disable thinking\n"
           "  --reasoning-effort E          none, off, minimal, low, medium, high, xhigh or max\n"
           "  --thinking-budget N           cap model-origin thinking tokens; inserted\n"
           "                                control tokens count toward --max-new\n"
           "  --thinking-answer-reserve N   output tokens kept for the answer, at most a\n"
           "                                third of --max-new: thinking still open there\n"
           "                                closes as at a budget (default 512; 0: off)\n"
           "  --reasoning-loop off|stop|conclude\n"
           "                                every 512 thinking tokens, test whether the\n"
           "                                thinking repeats whole passages; stop ends the\n"
           "                                reply, conclude closes the thinking and lets\n"
           "                                the model answer (default off)\n"
           "\n"
           "OUTPUT\n"
           "  --json                        constrain the answer to a JSON object\n"
           "  --json-schema FILE            enforce a supported JSON schema\n"
           "  --bad-word TEXT               never write this text anywhere in the reply\n"
           "                                (vLLM's bad_words); repeatable\n"
           "  --banned-script NAME          never write a letter of this Unicode script\n"
           "                                (Han, Hiragana, Katakana, Hangul, CJK, ...);\n"
           "                                repeatable\n"
           "  --raw-output                  print the raw generated text without framing\n"
           "  --print-token-ids             also print the generated token ids\n"
           "\n"
           "VISION (off by default)\n"
           "  --vision                      accept images and video and load the Vision GPU\n"
           "                                allocations\n"
           "                                Mistral 5 Nano accepts images with a resident tower.\n"
           "  --vision-residency auto|resident|overlay|cpu\n"
           "                                overlay keeps the Vision tower in host memory\n"
           "                                and borrows device memory per image (alias\n"
           "                                --vision-offload); cpu runs it on CPU threads\n"
           "                                with no device Vision memory, and caps\n"
           "                                --vision-max-merged at 256 unless given; auto\n"
           "                                (the default) is overlay with the routed\n"
           "                                experts off the device, resident otherwise\n"
           "  --vision-cpu                  --vision with --vision-residency cpu\n"
           "  --vision-adaptive-video       opt-in Qwen4/Flash-Next video geometry\n"
           "                                (default off; preserves frame sampling)\n"
           "  --vision-max-merged N         merged tokens of one media item (default 16384);\n"
           "                                larger media is downscaled\n"
           "\n"
           "LOGGING\n"
           "  --log-level L                 trace, debug, info (default), warning, error,\n"
           "                                critical or off\n"
           "  --log-colours on|off          colour the statistics on stderr (default off)\n"
           "\n"
           "NOTES\n"
           "  The precision options trade speed or memory for quality;\n"
           "  docs/maintainer/quality-trade-experiments.md measures each.\n"
           "  Sampling defaults come from the loaded model and thinking mode; flags override\n"
           "  individual fields.\n";
}

namespace {

// The options after the artifact path, as one list. With `spans` it only splits them into options
// (product::parse_layered); without, it also validates them together.
Options parse_arguments(const std::vector<std::string>& arguments,
                        std::vector<product::OptionSpan>* spans) {
    Options options;
    bool kv_capacity_explicit = false;
    bool device_explicit      = false;
    bool ngram_width_explicit       = false;
    bool draft_width_explicit = false;
    bool spec_explicit              = false;
    bool kv_dtype_explicit          = false;
    bool vision_max_merged_explicit = false;
    std::optional<std::size_t> kv_headroom_mib;

    product::OptionSpanRecorder recorder(spans);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        recorder.begin(i);
        const std::string_view arg(arguments[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= arguments.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return arguments[i].c_str();
        };

        if (ninfer::product::parse_steering_flag(
                arg, [&]() -> const char* { return value(arg); }, options.steering)) {
            continue;
        }
        if (ninfer::product::parse_prompt_route_option(arg, options.prompt_routes,
                                                       [&] { return value(arg); })) {
            continue;
        }
        if (arg == "--prompt") {
            options.prompt = value(arg);
        } else if (arg == "--chat-template") {
            options.chat_template_path = value(arg);
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--max-context") {
            options.max_context = parse_u32(value(arg), "max-context");
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(value(arg));
            kv_capacity_explicit = true;
        } else if (arg == "--kv-headroom-mib" || arg == "--vram-headroom-mib") {
            // --vram-headroom-mib is the Wallawalla47 fork's name for the same headroom.
            const std::uint64_t mib = parse_u64(value(arg), arg.substr(2));
            if (mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                throw std::invalid_argument(std::string(arg) + " is out of range");
            }
            kv_headroom_mib = static_cast<std::size_t>(mib);
        } else if (arg == "--kv-host-mib") {
            const char* tier = value(arg);
            if (std::string_view(tier) == "auto") {
                options.kv_host_tier = KvHostTier{.bytes = 0, .automatic = true};
            } else {
                const std::uint64_t mib = parse_u64(tier, "kv-host-mib");
                if (mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                    throw std::invalid_argument("--kv-host-mib is out of range");
                }
                options.kv_host_tier = KvHostTier{.bytes = static_cast<std::size_t>(mib << 20)};
            }
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk");
        } else if (arg == "--device") {
            options.device  = parse_device(value(arg));
            device_explicit = true;
        } else if (arg == "--devices") {
            options.devices = parse_device_list(value(arg));
        } else if (arg == "--stage-layers") {
            options.stage_layers = parse_stage_layers(value(arg));
        } else if (product::switch_option(arg, "tensor-parallel",
                                          [&](bool on) { options.tensor_parallel = on; })) {
        } else if (arg == "--tensor-split") {
            options.tensor_split = ninfer::product::parse_tensor_split(value(arg));
        } else if (arg == "--tensor-attention") {
            options.tensor_attention = ninfer::product::parse_tensor_attention(value(arg));
        } else if (arg == "--expert-placement") {
            options.expert_placement = ninfer::product::parse_expert_placement(value(arg));
        } else if (arg == "--tensor-parallel-transport") {
            options.tensor_parallel_transport =
                ninfer::product::parse_tensor_parallel_transport(value(arg));
        } else if (arg == "--tensor-parallel-prompt-partials") {
            options.tensor_parallel_prompt_partials =
                ninfer::product::parse_tensor_parallel_partials(value(arg));
        } else if (product::switch_option(arg, "invariant-attention",
                                          [&](bool on) { options.invariant_attention = on; })) {
        } else if (arg == "--expert-residency") {
            const std::string residency = value(arg);
            if (residency == "device") {
                options.expert_residency = ninfer::ExpertResidency::Device;
            } else if (residency == "host") {
                options.expert_residency = ninfer::ExpertResidency::Host;
            } else if (residency == "disk") {
                options.expert_residency = ninfer::ExpertResidency::Disk;
            } else {
                throw std::invalid_argument("--expert-residency must be device, host or disk");
            }
        } else if (arg == "--embedding-residency") {
            const std::string residency = value(arg);
            if (residency == "auto") {
                options.embedding_residency = ninfer::EmbeddingResidency::Auto;
            } else if (residency == "device") {
                options.embedding_residency = ninfer::EmbeddingResidency::Device;
            } else if (residency == "host") {
                options.embedding_residency = ninfer::EmbeddingResidency::Host;
            } else {
                throw std::invalid_argument("--embedding-residency must be auto, device or host");
            }
        } else if (arg == "--expert-cache-mib") {
            const std::string mib = value(arg);
            if (mib == "auto") {
                options.expert_cache_bytes.reset();
            } else {
                options.expert_cache_bytes =
                    std::uint64_t(parse_u32(mib.c_str(), "expert-cache-mib", true)) << 20;
            }
        } else if (product::parse_hybrid_expert_option(arg, options.hybrid_experts,
                                                      [&] { return value(arg); })) {
        } else if (product::parse_ngram_table_option(arg, options.ngram_table,
                                                     [&] { return value(arg); })) {
        } else if (product::parse_kv_resident_option(arg, options.kv_resident_positions,
                                                     [&] { return value(arg); })) {
        } else if (product::parse_loop_kv_option(arg, options.loop_kv,
                                                 [&] { return value(arg); })) {
        } else if (product::parse_loop_depth_option(arg, options.loop_depth,
                                                    [&] { return value(arg); })) {
        } else if (arg == "--kv-dtype") {
            options.kv_cache   = parse_kv_cache(value(arg));
            kv_dtype_explicit  = true;
        } else if (arg == "--spec") {
            options.speculative.backend = product::parse_speculative_backend(value(arg));
            spec_explicit               = true;
        } else if (arg == "--draft-tokens") {
            draft_width_explicit = true;
            options.speculative.draft_tokens = parse_u32(value(arg), "draft-tokens");
        } else if (arg == "--draft-model") {
            options.speculative.draft_model = value(arg);
        } else if (arg == "--draft-confidence") {
            options.speculative.draft_confidence =
                parse_float(value(arg), "draft-confidence", 0.0F, 1.0F);
        } else if (arg == "--draft-experts") {
            options.speculative.draft_experts = parse_u32(value(arg), "draft-experts", true);
        } else if (arg == "--draft-tree") {
            options.speculative.draft_tree = parse_u32(value(arg), "draft-tree");
        } else if (product::switch_option(arg, "draft-gemv-order", [&](bool on) {
                       options.speculative.draft_gemv_order = on;
                   })) {
        } else if (product::switch_option(arg, "draft-probes", [&](bool on) {
                       options.speculative.draft_probes = on;
                   })) {
        } else if (arg == "--draft-min-joint-p") {
            options.speculative.draft_min_joint_p =
                parse_float(value(arg), "draft-min-joint-p", 0.0F, 1.0F);
        } else if (arg == "--draft-min-p") {
            options.speculative.draft_min_p = parse_float(value(arg), "draft-min-p", 0.0F, 1.0F);
        } else if (arg == "--ngram-draft-tokens") {
            options.speculative.ngram_draft_tokens =
                parse_u32(value(arg), "ngram-draft-tokens", true);
            ngram_width_explicit = true;
        } else if (arg == "--ngram-min-match") {
            options.speculative.ngram_min_match = parse_u32(value(arg), "ngram-min-match");
        } else if (product::switch_option(arg, "lm-head-draft", [&](bool on) {
                       options.speculative.proposal_head =
                           on ? ProposalHead::Optimized : ProposalHead::Auto;
                   })) {
        } else if (product::switch_option(arg, "full-draft-head", [&](bool on) {
                       options.speculative.proposal_head = on ? ProposalHead::Full : ProposalHead::Auto;
                   })) {
        } else if (product::switch_option(arg, "lm-head-q4",
                                          [&](bool on) { options.lm_head_q4 = on; })) {
        } else if (product::switch_option(arg, "lm-head-q6",
                                          [&](bool on) { options.lm_head_q6 = on; })) {
        } else if (product::switch_option(arg, "embedding-q4",
                                          [&](bool on) { options.embedding_q4 = on; })) {
        } else if (product::switch_option(arg, "embedding-q6",
                                          [&](bool on) { options.embedding_q6 = on; })) {
        } else if (product::switch_option(arg, "mtp-experts-q4",
                                          [&](bool on) { options.mtp_experts_q4 = on; })) {
        } else if (product::switch_option(arg, "gdn-state-fp16",
                                          [&](bool on) { options.gdn_state_fp16 = on; })) {
        } else if (product::switch_option(arg, "rope-yarn",
                                          [&](bool on) { options.rope_yarn = on; })) {
        } else if (arg == "--rope-yarn-factor") {
            options.rope_yarn_factor = product::parse_rope_yarn_factor(value(arg));
        } else if (arg == "--rope-scaling-factor") {
            options.rope_scaling_factor = product::parse_rope_scaling_factor(value(arg));
        } else if (arg == "--rope-scaling-original-context") {
            options.rope_scaling_original_context =
                product::parse_rope_scaling_original_context(value(arg));
        } else if (product::switch_option(arg, "wddm-evictable-budget",
                                          [&](bool on) { options.wddm_evictable_budget = on; })) {
        } else if (product::switch_option(arg, "mlp-a8-decode",
                                          [&](bool on) { options.mlp_a8_decode = on; })) {
        } else if (product::switch_option(arg, "prefill-a8",
                                          [&](bool on) { options.prefill_a8 = on; })) {
        } else if (product::switch_option(arg, "fp8-fuse-rmsnorm",
                                          [&](bool on) { options.fp8_fuse_rmsnorm = on; })) {
        } else if (product::switch_option(arg, "fp8-fuse-gated-norm",
                                          [&](bool on) { options.fp8_fuse_gated_norm = on; })) {
        } else if (product::switch_option(arg, "ada-fp8",
                                          [&](bool on) { options.ada_fp8 = on; })) {
        } else if (product::switch_option(arg, "nvfp4-w4a8-int",
                                          [&](bool on) { options.nvfp4_w4a8_int = on; })) {
        } else if (product::switch_option(arg, "nvfp4-w4a16",
                                          [&](bool on) { options.nvfp4_w4a16 = on; })) {
        } else if (product::switch_option(arg, "int4-w4a8",
                                          [&](bool on) { options.int4_w4a8 = on; })) {
        } else if (arg == "--lookup-ngram") {
            options.speculative.lookup_ngram = parse_u32(value("--lookup-ngram"), "lookup-ngram");
        } else if (arg == "--lookup-draft-tokens") {
            options.speculative.lookup_draft_tokens =
                parse_u32(value("--lookup-draft-tokens"), "lookup-draft-tokens");
        } else if (arg == "--mtp-attention-window") {
            const char* text = value(arg);
            options.speculative.mtp_attention_window =
                std::string_view(text) == "auto"
                    ? std::nullopt
                    : std::optional(parse_u32(text, "mtp-attention-window", true));
        } else if (product::switch_option(arg, "prefill-cublas",
                                          [&](bool on) { options.prefill_cublas = on; })) {
        } else if (product::switch_option(arg, "fast-prefill",
                                          [&](bool on) { options.fast_prefill = on; })) {
        } else if (product::switch_option(arg, "prefill-cublas-projections", [&](bool on) {
                       options.prefill_cublas_projections = on;
                   })) {
        } else if (product::switch_option(arg, "json", [&](bool on) {
                       if (on && options.structured_output.kind != StructuredOutputKind::None) {
                           throw std::invalid_argument("choose exactly one structured output mode");
                       }
                       options.structured_output.kind =
                           on ? StructuredOutputKind::JsonObject : StructuredOutputKind::None;
                       options.structured_output.schema.clear();
                   })) {
        } else if (arg == "--json-schema") {
            if (options.structured_output.kind != StructuredOutputKind::None) {
                throw std::invalid_argument("choose exactly one structured output mode");
            }
            options.structured_output.kind = StructuredOutputKind::JsonSchema;
            std::ifstream schema(value(arg));
            if (!schema) { throw std::invalid_argument("cannot read JSON schema file"); }
            options.structured_output.schema.assign(std::istreambuf_iterator<char>(schema), {});
        } else if (product::switch_option(arg, "raw-output",
                                          [&](bool on) { options.raw_output = on; })) {
        } else if (product::switch_option(arg, "print-token-ids",
                                          [&](bool on) { options.print_token_ids = on; })) {
        } else if (arg == "--log-colours") {
            const std::string_view mode = value(arg);
            if (mode == "on") {
                options.log_colours = true;
            } else if (mode == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
        } else if (product::switch_option(arg, "thinking",
                                          [&](bool on) { options.enable_thinking = on; })) {
        } else if (arg == "--thinking-budget") {
            options.thinking_budget = parse_u32(value(arg), "thinking-budget");
        } else if (arg == "--thinking-answer-reserve") {
            options.thinking_answer_reserve =
                parse_u32(value(arg), "thinking-answer-reserve", true);
        } else if (arg == "--reasoning-loop") {
            options.reasoning_loop = ninfer::product::parse_reasoning_loop_action(value(arg));
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (product::switch_option(arg, "vision",
                                          [&](bool on) { options.enable_vision = on; })) {
        } else if (arg == "--vision-residency") {
            const std::string_view mode = value(arg);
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
        } else if (product::switch_option(arg, "vision-cpu", [&](bool on) {
                       // The gzenz fork's switch for Vision on CPU threads.
                       if (on) { options.enable_vision = true; }
                       options.vision_residency = on ? VisionResidency::Cpu : VisionResidency::Auto;
                   })) {
        } else if (arg == "--vision-offload") {
            // The Wallawalla47 fork's switch for the same overlay residency.
            const std::string_view mode = value(arg);
            if (mode == "off") {
                options.vision_residency = VisionResidency::Resident;
            } else if (mode == "on") {
                options.vision_residency = VisionResidency::Overlay;
            } else {
                throw std::invalid_argument("--vision-offload must be on or off");
            }
        } else if (product::switch_option(arg, "vision-adaptive-video",
                                          [&](bool on) { options.vision_adaptive_video = on; })) {
        } else if (arg == "--vision-max-merged") {
            options.vision_max_merged_tokens = parse_u32(value(arg), "vision-max-merged");
            vision_max_merged_explicit       = true;
            if (options.vision_max_merged_tokens < 64 || options.vision_max_merged_tokens > 16384) {
                throw std::invalid_argument("--vision-max-merged must be in [64, 16384]");
            }
        } else if (product::switch_option(arg, "cuda-graph", [&](bool on) {
                       options.cuda_graph_mode = on ? CudaGraphMode::On : CudaGraphMode::Off;
                   })) {
        } else if (arg == "--gpu-clock-floor") {
            options.gpu_clock_floor_mhz = parse_u32(value(arg), "gpu-clock-floor");
            if (options.gpu_clock_floor_mhz == 0 || options.gpu_clock_floor_mhz > 5000) {
                throw std::invalid_argument("--gpu-clock-floor must be in [1, 5000] MHz");
            }
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--bad-word") {
            options.bad_words.push_back(value(arg));
        } else if (arg == "--banned-script") {
            options.banned_scripts.push_back(value(arg));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F,
                                                       std::numeric_limits<float>::max());
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(kSamplingTopKCap)) {
                throw std::invalid_argument("--top-k must be in [0," +
                                            std::to_string(kSamplingTopKCap) + "]");
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max());
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max());
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (product::switch_option(arg, "greedy", [&](bool on) { options.greedy = on; })) {
        } else if (product::switch_option(arg, "gumbel-sampling",
                                          [&](bool on) { options.gumbel_sampling = on; })) {
        } else if (product::switch_option(arg, "post-thinking", [&](bool on) {
                       if (!on) {
                           options.post_thinking_sampling.reset();
                       } else if (!options.post_thinking_sampling) {
                           options.post_thinking_sampling.emplace();
                       }
                   })) {
        } else if (arg == "--post-thinking-temperature" || arg == "--post-thinking-top-p" ||
                   arg == "--post-thinking-top-k") {
            const std::string_view key = arg == "--post-thinking-temperature" ? "temp"
                                         : arg == "--post-thinking-top-p"     ? "top_p"
                                                                              : "top_k";
            if (!options.post_thinking_sampling) { options.post_thinking_sampling.emplace(); }
            product::set_post_thinking_field(*options.post_thinking_sampling, key, value(arg));
        } else if (arg == "--post-thinking-sampler") {
            if (!options.post_thinking_sampling) { options.post_thinking_sampling.emplace(); }
            product::apply_post_thinking_sampler(value(arg), *options.post_thinking_sampling);
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(value(arg));
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    recorder.finish(arguments.size());
    if (recorder.splitting()) { return options; }

    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (!options.devices.empty() && device_explicit) {
        throw std::invalid_argument("--device and --devices are mutually exclusive");
    }
    if (!options.stage_layers.empty() && options.devices.size() < 2) {
        throw product::OptionConflict(
            {"stage-layers", "devices"}, "--stage-layers needs --devices naming more than one device");
    }
    if (options.tensor_parallel && options.devices.size() < 2) {
        throw product::OptionConflict({"tensor-parallel", "devices"},
                                      "--tensor-parallel needs --devices naming more than one device");
    }
    ninfer::product::check_tensor_split(options.tensor_split, options.devices.size(),
                                        options.tensor_parallel);
    ninfer::product::check_tensor_attention(options.tensor_attention, options.tensor_parallel);
    ninfer::product::check_expert_placement(options.expert_placement, options.tensor_parallel);
    ninfer::product::check_tensor_parallel_transport(options.tensor_parallel_transport,
                                                     options.tensor_parallel);
    ninfer::product::check_tensor_parallel_partials(options.tensor_parallel_prompt_partials,
                                                    options.tensor_parallel);
    if (kv_headroom_mib.has_value()) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw product::OptionConflict({"kv-headroom-mib", "kv-capacity"},
                                          "--kv-headroom-mib requires --kv-capacity auto");
        }
        options.kv_capacity = KvCapacityPolicy::automatic(*kv_headroom_mib << 20);
    }

    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw product::OptionConflict({"prompt", "messages"},
                                      "pass exactly one of --prompt or --messages");
    }
    if (options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128");
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw product::OptionConflict({"kv-capacity", "max-context"},
                                      "--kv-capacity must be at least --max-context");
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
    if (!options.bad_words.empty()) {
        try {
            (void)text::normalize_bad_words(options.bad_words);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("--bad-word: ") + e.what());
        }
    }
    if (!options.banned_scripts.empty()) {
        try {
            options.banned_scripts = text::normalize_banned_scripts(options.banned_scripts);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("--banned-script: ") + e.what());
        }
    }
    if (options.structured_output.kind != StructuredOutputKind::None) {
        if (options.raw_output || !options.stop_strings.empty() ||
            !options.stop_token_ids.empty()) {
            throw product::OptionConflict(
                {"json", "raw-output", "stop", "reasoning-stop", "stop-token-id"},
                "structured output requires decoded text and default stops");
        }
        if (!options.reasoning_effort && !options.thinking_budget) {
            options.enable_thinking = false;
        }
    }
    if (options.enable_thinking == false && options.reasoning_effort &&
        *options.reasoning_effort != ReasoningEffort::None) {
        throw product::OptionConflict({"reasoning-effort", "thinking"},
                                      "--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.reasoning_effort == ReasoningEffort::None) options.enable_thinking = false;
    if (options.enable_thinking == false && options.thinking_budget) {
        throw product::OptionConflict({"thinking-budget", "thinking"},
                                      "--thinking-budget cannot be combined with --no-thinking");
    }
    if (options.enable_thinking == false &&
        options.reasoning_loop != ninfer::ReasoningLoopAction::Off) {
        throw product::OptionConflict({"reasoning-loop", "thinking"},
                                      "--reasoning-loop cannot be combined with --no-thinking");
    }
    if (options.greedy) {
        options.sampling.temperature = 0.0F;
        if (options.post_thinking_sampling) { options.post_thinking_sampling->temperature = 0.0F; }
    }
    return options;
}

} // namespace

Options parse_options(int argc, char** argv) {
    const product::CommandLine command_line =
        product::read_command_line(argc, argv, product::PositionalArtifact::Taken);
    Options options;
    if (command_line.version) {
        options.version_requested = true;
        return options;
    }
    if (command_line.help) {
        options.help_requested = true;
        return options;
    }
    if (!command_line.artifact) { throw std::invalid_argument(".ninfer model path is required"); }
    options = product::parse_layered(command_line.layer_arguments(), kSettingAliases,
                                     parse_arguments);
    options.artifact_path = *command_line.artifact;
    return options;
}

} // namespace ninfer::cli
