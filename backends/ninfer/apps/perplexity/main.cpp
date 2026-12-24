#include "ninfer_build_id.h"
#include "corpus.h"
#include "evaluation.h"

#include "ninfer/engine.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"
#include "product/logging/startup_log.h"
#include "product/hub/hub.h"
#include "product/kv_resident_options.h"
#include "product/loop_depth_options.h"
#include "product/loop_kv_options.h"
#include "product/launch_config/launch_config.h"
#include "product/option_layers.h"
#include "product/tensor_split_options.h"
#include "product/ngram_table_options.h"
#include "product/hybrid_expert_options.h"
#include "product/rope_yarn_options.h"
#include "product/prompt_route_options.h"
#include "product/steering_options.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using json  = nlohmann::json;
using ninfer::perplexity::CorpusSelection;
using ninfer::perplexity::ScoreAggregate;
using ninfer::perplexity::WindowPlan;

struct Options {
    bool help_requested = false;
    std::filesystem::path artifact;
    std::optional<std::filesystem::path> corpus;
    std::optional<std::filesystem::path> text;
    std::optional<std::filesystem::path> output;
    std::uint32_t context     = 4096;
    std::uint32_t stride      = 2048;
    bool disjoint             = false;
    int device                = 0;
    // Qwen3.8-Flash-Next: a pipeline over several devices, host-resident experts and their
    // device cache, and where the n-gram table comes from.
    std::vector<int> devices;
    // The devices share every layer (`--tensor-parallel`), each its `--tensor-split` share.
    bool tensor_parallel = false;
    std::vector<double> tensor_split;
    ninfer::TensorAttention tensor_attention = ninfer::TensorAttention::Heads;
    ninfer::ExpertPlacement expert_placement = ninfer::ExpertPlacement::Contiguous;
    ninfer::TensorParallelTransport tensor_parallel_transport =
        ninfer::TensorParallelTransport::Auto;
    ninfer::TensorParallelPartials tensor_parallel_prompt_partials =
        ninfer::TensorParallelPartials::Fp32;
    bool invariant_attention                 = false;
    ninfer::ExpertResidency expert_residency = ninfer::ExpertResidency::Device;
    std::optional<std::uint64_t> expert_cache_bytes;
    ninfer::HybridExpertOptions hybrid_experts;
    ninfer::NgramTableOptions ngram_table;
    std::optional<std::uint32_t> kv_resident;
    ninfer::LoopKvCache loop_kv = ninfer::LoopKvCache::PerPass; // Inkling 2: --loop-kv
    ninfer::LoopDepthOptions loop_depth; // --loop-adapter, --loop-passes, --loop-cd-*
#if defined(NINFER_SM8X_COMPAT)
    // FP8 E4M3 KV attention has no SM86 implementation, so the upstream default would fail at
    // engine construction on this fork. INT8 group-64 is the qualified quantized profile here.
    ninfer::KvCacheStorage kv = ninfer::KvCacheStorage::Int8Group64;
#else
    ninfer::KvCacheStorage kv = ninfer::KvCacheStorage::Fp8E4M3Row256;
#endif
    // --kv-dtype given: without it Inkling 2 scores its MXFP8 default (EngineOptions).
    bool kv_explicit = false;
    ninfer::QsaIndexerDtype qsa_indexer_dtype = ninfer::QsaIndexerDtype::Fp32; // --qsa-indexer-dtype
    bool quick                          = false;
    bool lm_head_q4                     = false;
    bool lm_head_q6                     = false;
    bool embedding_q4                   = false;
    bool embedding_q6                   = false;
    ninfer::EmbeddingResidency embedding_residency = ninfer::EmbeddingResidency::Device;
    // LoRA adapters (at their scales) and control vectors the scored model runs with.
    ninfer::product::SteeringFlags steering;
    // --iq1m-experts (scoring computes every row, so the prefill tail does not apply).
    ninfer::product::PromptRouteFlags prompt_routes;
    bool mtp_experts_q4                 = false;
    bool gdn_state_fp16                 = false;
    bool rope_yarn                      = false;
    float rope_yarn_factor              = 1.0F;
    float rope_scaling_factor                   = 1.0F;
    std::uint32_t rope_scaling_original_context = 0;
    bool mlp_a8_decode                  = false;
    bool prefill_a8                     = true;
    bool prefill_cublas                 = false;
    bool fast_prefill                   = false;
    bool gguf_shared_scales             = false;
    bool int4_w4a8                      = false;
    bool prefill_cublas_projections     = true;
    bool fast_prefill_kernel            = false;
    // NVFP4 W4A8 (int8 tensor cores): the family needs the model layer's admission flag, the same
    // one the CLI exposes. Without it scoring silently runs the A16 route, which is a different
    // numerical path and cannot answer a route-quality question.
    bool nvfp4_w4a8_int                 = false;
    // NVFP4 weights on the dequantising A16 routes of a native-FP4 card, as the CLI's flag.
    bool nvfp4_w4a16                    = false;
    // FP8 A8 on sm_89 cards where the shape is registered; the same flag the CLI exposes. Without
    // it an sm_89 load demotes every stored A8 permission to its A16 route.
    bool ada_fp8                        = false;
    ninfer::product::LogLevel log_level = ninfer::product::LogLevel::Info;
};

std::string usage_text() {
    return "usage: ninfer-perplexity <model.ninfer> "
           "(--corpus <manifest.json> [--quick] | --text <utf8-file>)\n"
           "       (<model.ninfer> may also be OWNER/REPO or OWNER/REPO:FILE, a Hugging Face\n"
           "        repository's artifact, fetched once into the Hub's cache)\n"
           "       [--context N] [--stride N | --disjoint] [--device N | --devices A,B,...]\n"
           "       [--tensor-parallel] [--tensor-split A,B,...]\n"
           "       [--tensor-attention heads|positions] [--invariant-attention]\n"
           "       [--expert-placement contiguous|hot]\n"
           "       [--tensor-parallel-transport auto|host|peer-read|peer-write]\n"
           "       [--tensor-parallel-prompt-partials fp32|bf16|int8]\n"
           "       [--experts-per-token N [--expert-token-alpha]] (experimental, 1..16)\n"
           "       [--expert-residency device|host|disk] [--expert-cache-mib N|auto]\n"
           "       [--expert-dma-share F] [--expert-cpu-threads N] [--expert-cache-adaptive]\n"
           "       [--expert-misses staged|mapped] [--expert-tail-skip N]\n"
           "       [--expert-prefill-buffers 1|2] [--expert-host-mib N] [--expert-route-bias B]\n"
           "       [--ngram-table PATH] [--ngram-residency disk|ram|ram-hot] [--ngram-lock]\n"
           "       [--ngram-io buffered|direct|mmap] [--ngram-io-depth N] [--ngram-ram-mib N]\n"
           "       [--ngram-hot-profile PATH] [--no-ngram-table] [--ngram-dedupe on|off]\n"
           "       [--iq1m-experts matrix|vector]\n"
           "       [--kv-resident N|all|auto]   (Qwen3.8-Flash-Next)\n"
           "       [--loop-kv per-pass|last-full|last-all]   (Inkling 2; lossy past per-pass)\n"
           "       [--loop-adapter PATH] [--loop-passes N] [--loop-cd-omega X|auto]\n"
           "       [--loop-cd-ref prev|first] [--loop-cd-mode hidden|logits|adaptive]\n"
           "       [--loop-halt-threshold X|auto]   (LoopCD and the halting head score every token;\n"
           "       --loop-early-exit and --loop-scope change decode steps only and do not apply)\n"
           "       [--kv-dtype bf16|fp16|int8|fp8|rk8v4|rk4v4|rk4v4-e8|rk2v4-e8|nvfp4|k8v4|bf16p|"
           "sk4v4|sk4v2|sk2v2|mxfp8]\n"
           "       [--qsa-indexer-dtype fp32|bf16|int8|fp8_e4m3] [--output <directory>]\n"
           "       [--lm-head-q4|--lm-head-q6] [--embedding-q4|--embedding-q6] [--mtp-experts-q4] "
           "[--gdn-state-fp16]\n"
           "       [--embedding-residency device|host]\n"
           "       [--lora FNAME[,...]] [--lora-scaled FNAME:SCALE[,...]]\n"
           "       [--control-vector FNAME[,...]] [--control-vector-scaled FNAME:SCALE[,...]]\n"
           "       [--control-vector-layer-range START END]   (Qwen3.5-core models)\n"
           "       [--mlp-a8-decode] [--no-prefill-a8] [--rope-yarn] [--rope-yarn-factor F]\n"
           "       [--rope-scaling-factor F [--rope-scaling-original-context N]]\n"
           "       (--mlp-a8-decode is inert here: the route it enables is verify-phase"
           "        only, and scoring runs the prefill phase)\n"
           "       (--no-prefill-a8 is the opposite: scoring runs the prefill phase, so this is\n"
           "        how the integer prefill routes' perplexity cost is measured)\n"
           "       [--prefill-cublas [--no-prefill-cublas-projections]] [--fast-prefill-kernel]\n"
           "       [--fast-prefill]    (the lossy prompt routes past the defaults; scoring runs\n"
           "        the prompt phase, so this is how their perplexity cost is measured)\n"
           "       [--gguf-shared-scales]  (lossy: one activation scale per 128 values in the\n"
           "        matrix products of GGUF weights)\n"
           "       [--nvfp4-w4a8-int]   (NVFP4 weights on the int8 tensor cores; --linear-routes\n"
           "        is the NINFER_LINEAR_ROUTES env, legacy=own MMQ, unified=grouped mainloop)\n"
           "       [--nvfp4-w4a16]     (NVFP4 weights on the A16 routes of a native-FP4 card\n"
           "        instead of W4A4; wins over --nvfp4-w4a8-int)\n"
           "       [--int4-w4a8]       (packed INT4 weights with INT8 activations, one scale a\n"
           "        token, as the release was trained)\n"
           "       [--ada-fp8]         (FP8 A8 routes on sm_89 cards where the shape is\n"
           "        registered; a build without the sm_89 A8 unit refuses the flag)\n"
           "       (--prefill-cublas scores through the cuBLAS prefill route, which is how its\n"
           "        perplexity cost is measured; the projections flag keeps the attention and GDN\n"
           "        input projections off it)\n"
           "       [--log-level trace|debug|info|warning|error|critical|off]\n"
           "       [--config FILE]...  options from a launch configuration file (docs/cli.md);\n"
           "        later files and the command line override earlier ones, a file's `model`\n"
           "        names the artifact, and every switch also takes a --no- form\n";
}

[[noreturn]] void usage_error(std::string_view message) {
    throw std::invalid_argument(std::string(message));
}

template <class Integer>
Integer parse_integer(std::string_view text, const char* label) {
    Integer value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        usage_error(std::string("invalid ") + label + ": " + std::string(text));
    }
    return value;
}

// Spellings of one setting: a later layer's option replaces an earlier layer's other spelling.
constexpr ninfer::product::SettingAlias kSettingAliases[] = {
    {"device", "devices"},
    {"lora-scaled", "lora"},
    {"control-vector-scaled", "control-vector"},
};

// The options after the artifact path, as one list. With `spans` it only splits them into options
// (ninfer::product::parse_layered); without, it also validates them together.
Options parse_arguments(const std::vector<std::string>& arguments,
                        std::vector<ninfer::product::OptionSpan>* spans) {
    Options out;
    ninfer::product::OptionSpanRecorder recorder(spans);
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        recorder.begin(i);
        const std::string_view option = arguments[i];
        const auto value              = [&](const char* label) -> std::string_view {
            if (++i >= arguments.size()) { usage_error(std::string(label) + " requires a value"); }
            return arguments[i];
        };
        if (ninfer::product::parse_steering_flag(
                option, [&, label = std::string(option)] { return value(label.c_str()); },
                out.steering)) {
            continue;
        }
        if (option == "--corpus") {
            out.corpus = std::filesystem::path(value("--corpus"));
        } else if (option == "--text") {
            out.text = std::filesystem::path(value("--text"));
        } else if (ninfer::product::switch_option(option, "quick",
                                                   [&](bool on) { out.quick = on; })) {
        } else if (option == "--context") {
            out.context = parse_integer<std::uint32_t>(value("--context"), "context");
        } else if (option == "--stride") {
            out.stride = parse_integer<std::uint32_t>(value("--stride"), "stride");
        } else if (ninfer::product::switch_option(option, "disjoint",
                                                   [&](bool on) { out.disjoint = on; })) {
        } else if (option == "--device") {
            out.device = parse_integer<int>(value("--device"), "device");
        } else if (ninfer::product::switch_option(option, "fast-prefill-kernel",
                                                   [&](bool on) { out.fast_prefill_kernel = on; })) {
        } else if (ninfer::product::switch_option(option, "nvfp4-w4a8-int",
                                                   [&](bool on) { out.nvfp4_w4a8_int = on; })) {
        } else if (ninfer::product::switch_option(option, "nvfp4-w4a16",
                                                   [&](bool on) { out.nvfp4_w4a16 = on; })) {
        } else if (ninfer::product::switch_option(option, "ada-fp8",
                                                   [&](bool on) { out.ada_fp8 = on; })) {
        } else if (option == "--kv-dtype") {
            const std::string_view dtype = value("--kv-dtype");
            out.kv_explicit              = true;
            if (dtype == "bf16") {
                out.kv = ninfer::KvCacheStorage::BFloat16;
            } else if (dtype == "fp16") {
                out.kv = ninfer::KvCacheStorage::Float16;
            } else if (dtype == "int8") {
                out.kv = ninfer::KvCacheStorage::Int8Group64;
            } else if (dtype == "fp8") {
                out.kv = ninfer::KvCacheStorage::Fp8E4M3Row256;
            } else if (dtype == "rk8v4") {
                out.kv = ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
            } else if (dtype == "rk4v4") {
                out.kv = ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value;
            } else if (dtype == "rk4v4-e8") {
                out.kv = ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8;
            } else if (dtype == "rk2v4-e8") {
                out.kv = ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value;
            } else if (dtype == "nvfp4") {
                out.kv = ninfer::KvCacheStorage::Nvfp4Group16;
            } else if (dtype == "k8v4") {
                out.kv = ninfer::KvCacheStorage::Fp8KeyNvfp4Value;
            } else if (dtype == "bf16p") {
                out.kv = ninfer::KvCacheStorage::Bf16Packed;
            } else if (dtype == "sk4v4") {
                out.kv = ninfer::KvCacheStorage::SealedK4V4;
            } else if (dtype == "sk4v2") {
                out.kv = ninfer::KvCacheStorage::SealedK4V2;
            } else if (dtype == "sk2v2") {
                out.kv = ninfer::KvCacheStorage::SealedK2V2;
            } else if (dtype == "mxfp8") {
                out.kv = ninfer::KvCacheStorage::Mxfp8;
            } else {
                usage_error("--kv-dtype must be bf16, fp16 (Flash-Next, Gemma 4, Flint, Muse Glimmer), "
                            "int8, "
                            "fp8, rk8v4, rk4v4, "
                            "rk4v4-e8, rk2v4-e8, nvfp4, k8v4, bf16p, sk4v4, sk4v2, sk2v2 or mxfp8 "
                            "(Inkling 2, Flint, Muse Glimmer, Mistral 5 Nano)");
            }
        } else if (option == "--qsa-indexer-dtype") {
            const auto dtype =
                ninfer::parse_qsa_indexer_dtype(std::string(value("--qsa-indexer-dtype")));
            if (!dtype) { usage_error("--qsa-indexer-dtype must be fp32, bf16, int8 or fp8_e4m3"); }
            out.qsa_indexer_dtype = *dtype;
        } else if (option == "--output") {
            out.output = std::filesystem::path(value("--output"));
        } else if (ninfer::product::switch_option(option, "lm-head-q4",
                                                   [&](bool on) { out.lm_head_q4 = on; })) {
        } else if (ninfer::product::switch_option(option, "lm-head-q6",
                                                   [&](bool on) { out.lm_head_q6 = on; })) {
        } else if (ninfer::product::switch_option(option, "embedding-q4",
                                                   [&](bool on) { out.embedding_q4 = on; })) {
        } else if (ninfer::product::switch_option(option, "embedding-q6",
                                                   [&](bool on) { out.embedding_q6 = on; })) {
        } else if (option == "--embedding-residency") {
            const std::string residency(value("--embedding-residency"));
            if (residency == "device") {
                out.embedding_residency = ninfer::EmbeddingResidency::Device;
            } else if (residency == "host") {
                out.embedding_residency = ninfer::EmbeddingResidency::Host;
            } else {
                throw std::invalid_argument("--embedding-residency must be device or host");
            }
        } else if (ninfer::product::switch_option(option, "mtp-experts-q4",
                                                   [&](bool on) { out.mtp_experts_q4 = on; })) {
        } else if (ninfer::product::switch_option(option, "gdn-state-fp16",
                                                   [&](bool on) { out.gdn_state_fp16 = on; })) {
        } else if (option == "--devices") {
            const std::string list(value("--devices"));
            std::size_t begin = 0;
            while (begin <= list.size()) {
                const std::size_t end = std::min(list.find(',', begin), list.size());
                out.devices.push_back(
                    parse_integer<int>(list.substr(begin, end - begin), "devices"));
                begin = end + 1;
            }
        } else if (ninfer::product::switch_option(option, "tensor-parallel",
                                                   [&](bool on) { out.tensor_parallel = on; })) {
        } else if (option == "--tensor-split") {
            out.tensor_split = ninfer::product::parse_tensor_split(value("--tensor-split"));
        } else if (option == "--tensor-attention") {
            out.tensor_attention =
                ninfer::product::parse_tensor_attention(value("--tensor-attention"));
        } else if (option == "--expert-placement") {
            out.expert_placement =
                ninfer::product::parse_expert_placement(value("--expert-placement"));
        } else if (option == "--tensor-parallel-transport") {
            out.tensor_parallel_transport = ninfer::product::parse_tensor_parallel_transport(
                value("--tensor-parallel-transport"));
        } else if (option == "--tensor-parallel-prompt-partials") {
            out.tensor_parallel_prompt_partials = ninfer::product::parse_tensor_parallel_partials(
                value("--tensor-parallel-prompt-partials"));
        } else if (ninfer::product::switch_option(option, "invariant-attention",
                                                   [&](bool on) { out.invariant_attention = on; })) {
        } else if (option == "--expert-residency") {
            const std::string residency(value("--expert-residency"));
            if (residency == "device") {
                out.expert_residency = ninfer::ExpertResidency::Device;
            } else if (residency == "host") {
                out.expert_residency = ninfer::ExpertResidency::Host;
            } else if (residency == "disk") {
                out.expert_residency = ninfer::ExpertResidency::Disk;
            } else {
                throw std::invalid_argument("--expert-residency must be device, host or disk");
            }
        } else if (option == "--expert-cache-mib") {
            const std::string mib(value("--expert-cache-mib"));
            if (mib == "auto") {
                out.expert_cache_bytes.reset();
            } else {
                out.expert_cache_bytes =
                    std::uint64_t(parse_integer<std::uint32_t>(mib, "expert-cache-mib")) << 20;
            }
        } else if (ninfer::product::parse_hybrid_expert_option(
                       option, out.hybrid_experts, [&] { return value(option.data()); })) {
        } else if (ninfer::product::parse_ngram_table_option(
                       option, out.ngram_table, [&] { return value(option.data()); })) {
        } else if (ninfer::product::parse_prompt_route_option(
                       option, out.prompt_routes, [&] { return value(option.data()); }, false)) {
        } else if (ninfer::product::parse_kv_resident_option(
                       option, out.kv_resident, [&] { return value(option.data()); })) {
        } else if (ninfer::product::parse_loop_kv_option(
                       option, out.loop_kv, [&] { return value(option.data()); })) {
        } else if (ninfer::product::parse_loop_depth_option(
                       option, out.loop_depth, [&] { return value(option.data()); })) {
        } else if (ninfer::product::switch_option(option, "rope-yarn",
                                                   [&](bool on) { out.rope_yarn = on; })) {
        } else if (option == "--rope-yarn-factor") {
            out.rope_yarn_factor =
                ninfer::product::parse_rope_yarn_factor(value("--rope-yarn-factor"));
        } else if (option == "--rope-scaling-factor") {
            out.rope_scaling_factor =
                ninfer::product::parse_rope_scaling_factor(value("--rope-scaling-factor"));
        } else if (option == "--rope-scaling-original-context") {
            out.rope_scaling_original_context =
                ninfer::product::parse_rope_scaling_original_context(
                    value("--rope-scaling-original-context"));
        } else if (ninfer::product::switch_option(option, "mlp-a8-decode",
                                                   [&](bool on) { out.mlp_a8_decode = on; })) {
        } else if (ninfer::product::switch_option(option, "prefill-a8",
                                                   [&](bool on) { out.prefill_a8 = on; })) {
        } else if (ninfer::product::switch_option(option, "prefill-cublas",
                                                   [&](bool on) { out.prefill_cublas = on; })) {
        } else if (ninfer::product::switch_option(option, "fast-prefill",
                                                   [&](bool on) { out.fast_prefill = on; })) {
        } else if (ninfer::product::switch_option(option, "int4-w4a8",
                                                   [&](bool on) { out.int4_w4a8 = on; })) {
        } else if (ninfer::product::switch_option(option, "gguf-shared-scales",
                                                   [&](bool on) { out.gguf_shared_scales = on; })) {
        } else if (ninfer::product::switch_option(option, "prefill-cublas-projections",
                                                   [&](bool on) { out.prefill_cublas_projections = on; })) {
        } else if (option == "--log-level") {
            out.log_level = ninfer::product::parse_log_level(value("--log-level"));
        } else {
            usage_error("unknown option: " + std::string(option));
        }
    }
    recorder.finish(arguments.size());
    if (recorder.splitting()) { return out; }
    if (out.corpus.has_value() == out.text.has_value()) {
        throw ninfer::product::OptionConflict({"corpus", "text"},
                                              "exactly one of --corpus and --text is required");
    }
    if (out.quick && !out.corpus) {
        throw ninfer::product::OptionConflict({"quick", "corpus"}, "--quick requires --corpus");
    }
    if (out.context < 2) { usage_error("--context must be at least 2"); }
    if (!out.disjoint && (out.stride == 0 || out.stride >= out.context)) {
        throw ninfer::product::OptionConflict(
            {"stride", "context", "disjoint"},
            "context/stride must satisfy context>=2 and 1<=stride<context");
    }
    if (out.tensor_parallel && out.devices.size() < 2) {
        throw ninfer::product::OptionConflict(
            {"tensor-parallel", "devices"},
            "--tensor-parallel needs --devices naming more than one device");
    }
    ninfer::product::check_tensor_split(out.tensor_split, out.devices.size(), out.tensor_parallel);
    ninfer::product::check_tensor_attention(out.tensor_attention, out.tensor_parallel);
    ninfer::product::check_expert_placement(out.expert_placement, out.tensor_parallel);
    ninfer::product::check_tensor_parallel_transport(out.tensor_parallel_transport,
                                                     out.tensor_parallel);
    ninfer::product::check_tensor_parallel_partials(out.tensor_parallel_prompt_partials,
                                                    out.tensor_parallel);
    return out;
}

Options parse_options(int argc, char** argv) {
    const ninfer::product::CommandLine command_line = ninfer::product::read_command_line(
        argc, argv, ninfer::product::PositionalArtifact::Taken);
    if (command_line.help) { return Options{.help_requested = true}; }
    if (!command_line.artifact) { usage_error("artifact path is required"); }
    Options out = ninfer::product::parse_layered(command_line.layer_arguments(), kSettingAliases,
                                                 parse_arguments);
    out.artifact = *command_line.artifact;
    return out;
}

std::string kv_name(ninfer::KvCacheStorage value) {
    switch (value) {
    case ninfer::KvCacheStorage::BFloat16:
        return "bf16";
    case ninfer::KvCacheStorage::Float16:
        return "fp16";
    case ninfer::KvCacheStorage::Int8Group64:
        return "int8-g64";
    case ninfer::KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-r256";
    case ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return "rotated-k8g64-v4g32";
    case ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return "rotated-lloyd4g64-v4g32";
    case ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return "rotated-k4e8g64-v4g32";
    case ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value:
        return "rotated-k2e8g64-v4g32";
    case ninfer::KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case ninfer::KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case ninfer::KvCacheStorage::Bf16Packed:
        return "bf16p";
    case ninfer::KvCacheStorage::SealedK4V4:
        return "sk4v4";
    case ninfer::KvCacheStorage::SealedK4V2:
        return "sk4v2";
    case ninfer::KvCacheStorage::SealedK2V2:
        return "sk2v2";
    case ninfer::KvCacheStorage::Mxfp8:
        return "mxfp8";
    }
    throw std::logic_error("unknown KV dtype");
}

std::string safe_component(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char c : value) {
        out.push_back(std::isalnum(c) || c == '-' || c == '_' || c == '.' ? static_cast<char>(c)
                                                                          : '-');
    }
    return out.empty() ? "unknown" : out;
}

// gmtime_r is POSIX. MSVC provides gmtime_s with the destination first, the reverse of the
// POSIX argument order, so the two cannot be swapped by macro alone.
bool to_utc(const std::time_t& source, std::tm& out) {
#ifdef _WIN32
    return ::gmtime_s(&out, &source) == 0;
#else
    return ::gmtime_r(&source, &out) != nullptr;
#endif
}

std::string timestamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm utc{};
    if (!to_utc(now, utc)) { throw std::runtime_error("failed to convert timestamp to UTC"); }
    std::ostringstream out;
    out << std::put_time(&utc, "%Y%m%d-%H%M%S");
    return out.str();
}

std::filesystem::path prepare_output_directory(const Options& options,
                                               const ninfer::LoadSummary& load,
                                               ninfer::KvCacheStorage kv,
                                               const CorpusSelection& corpus) {
    std::filesystem::path output = options.output.value_or(
        std::filesystem::path("profiles/perplexity") / safe_component(load.model_name) /
        safe_component(load.prefill_signature) / kv_name(kv) / safe_component(corpus.corpus_id) /
        safe_component(corpus.mode) / timestamp());
    if (std::filesystem::exists(output)) {
        if (!std::filesystem::is_directory(output) ||
            std::filesystem::directory_iterator(output) != std::filesystem::directory_iterator()) {
            throw std::runtime_error("output directory exists and is not empty: " +
                                     output.string());
        }
    } else if (!std::filesystem::create_directories(output)) {
        throw std::runtime_error("cannot create output directory: " + output.string());
    }
    return std::filesystem::absolute(output).lexically_normal();
}

double seconds_since(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

json aggregate_json(const ScoreAggregate& value) {
    return json{{"scored_tokens", value.scored_tokens},
                {"total_nll", value.total_nll},
                {"mean_nll", value.mean_nll()},
                {"perplexity", value.ppl()}};
}

struct EvaluationStream {
    ninfer::perplexity::CorpusStream source;
    std::vector<ninfer::TokenId> tokens;
    std::vector<WindowPlan> windows;
};

int run(const Options& options, const std::shared_ptr<spdlog::logger>& logger,
        ninfer::product::StartupLogRenderer& startup_log,
        const std::shared_ptr<ninfer::product::TerminalProgress>& progress) {
    const Clock::time_point total_started = Clock::now();
    ninfer::EngineOptions engine_options;
    engine_options.artifact_path    = options.artifact;
    engine_options.purpose          = ninfer::EnginePurpose::CausalScoring;
    engine_options.device           = options.device;
    engine_options.devices                       = options.devices;
    engine_options.tensor_parallel               = options.tensor_parallel;
    engine_options.tensor_split                  = options.tensor_split;
    engine_options.tensor_attention              = options.tensor_attention;
    engine_options.expert_placement              = options.expert_placement;
    engine_options.tensor_parallel_transport     = options.tensor_parallel_transport;
    engine_options.tensor_parallel_prompt_partials = options.tensor_parallel_prompt_partials;
    engine_options.invariant_attention           = options.invariant_attention;
    engine_options.expert_residency              = options.expert_residency;
    engine_options.expert_cache_bytes            = options.expert_cache_bytes;
    engine_options.hybrid_experts                = options.hybrid_experts;
    // Scoring runs prompt chunks: a route bias then shapes every scored token, as it shapes each
    // token a reply generates.
    engine_options.hybrid_experts.route_bias_prompts = options.hybrid_experts.route_bias > 0;
    engine_options.ngram_table                   = options.ngram_table;
    engine_options.kv_resident_positions         = options.kv_resident;
    engine_options.max_context      = options.context;
    engine_options.qsa_indexer_dtype = options.qsa_indexer_dtype;
    engine_options.kv_cache         = options.kv;
    engine_options.kv_cache_automatic = !options.kv_explicit;
    engine_options.loop_kv          = options.loop_kv;
    engine_options.loop_depth       = options.loop_depth;
    engine_options.lm_head_q4       = options.lm_head_q4;
    engine_options.lm_head_q6       = options.lm_head_q6;
    engine_options.embedding_q4     = options.embedding_q4;
    engine_options.embedding_q6     = options.embedding_q6;
    engine_options.embedding_residency = options.embedding_residency;
    options.steering.apply(engine_options);
    options.prompt_routes.apply(engine_options);
    engine_options.mtp_experts_q4   = options.mtp_experts_q4;
    engine_options.gdn_state_fp16   = options.gdn_state_fp16;
    engine_options.rope_yarn        = options.rope_yarn;
    engine_options.rope_yarn_factor = options.rope_yarn_factor;
    engine_options.rope_scaling_factor           = options.rope_scaling_factor;
    engine_options.rope_scaling_original_context = options.rope_scaling_original_context;
    engine_options.mlp_a8_decode    = options.mlp_a8_decode;
    engine_options.prefill_a8       = options.prefill_a8;
    engine_options.prefill_cublas   = options.prefill_cublas;
    engine_options.fast_prefill     = options.fast_prefill;
    engine_options.gguf_shared_scales = options.gguf_shared_scales;
    engine_options.int4_w4a8          = options.int4_w4a8;
    engine_options.prefill_cublas_projections = options.prefill_cublas_projections;
    engine_options.fast_prefill_kernel        = options.fast_prefill_kernel;
    engine_options.nvfp4_w4a8_int             = options.nvfp4_w4a8_int;
    engine_options.nvfp4_w4a16                = options.nvfp4_w4a16;
    engine_options.ada_fp8                    = options.ada_fp8;
    engine_options.startup_observer = startup_log.observer();
    engine_options.diagnostic_observer        = ninfer::product::engine_diagnostic_observer(logger);
    ninfer::Engine engine(std::move(engine_options));
    const ninfer::LoadSummary load = engine.load_summary();
    // What the engine runs, which a family with one KV format keeps whatever was asked.
    const ninfer::KvCacheStorage kv = engine.memory_summary().kv_cache;
    startup_log.engine_ready(load);

    const Clock::time_point preflight_started = Clock::now();
    logger->info("preparing corpus");
    CorpusSelection corpus = options.corpus
                                 ? ninfer::perplexity::load_corpus(*options.corpus, options.quick)
                                 : ninfer::perplexity::load_custom_text(*options.text);
    std::vector<EvaluationStream> streams;
    streams.reserve(corpus.streams.size());
    std::uint64_t total_scored_tokens = 0;
    std::uint64_t total_input_tokens  = 0;
    std::uint64_t total_windows       = 0;
    for (auto& source : corpus.streams) {
        std::vector<ninfer::TokenId> tokens = engine.tokenize_text(source.text);
        if (tokens.size() < 2) {
            throw std::runtime_error("stream tokenized to fewer than two tokens: " + source.id);
        }
        std::vector<WindowPlan> windows =
            options.disjoint
                ? ninfer::perplexity::plan_disjoint_windows(tokens.size(), options.context)
                : ninfer::perplexity::plan_windows(tokens.size(), options.context, options.stride);
        total_input_tokens += static_cast<std::uint64_t>(tokens.size());
        for (const WindowPlan& window : windows) {
            total_scored_tokens += static_cast<std::uint64_t>(window.target_end - window.target_begin);
        }
        total_windows += static_cast<std::uint64_t>(windows.size());
        streams.push_back(EvaluationStream{.source  = std::move(source),
                                           .tokens  = std::move(tokens),
                                           .windows = std::move(windows)});
    }
    const double preflight_seconds = seconds_since(preflight_started);
    logger->info("corpus ready | {} streams | {} input tokens | {} scored tokens | {} windows | {}",
                 ninfer::product::format_pretty_count(streams.size()),
                 ninfer::product::format_pretty_count(total_input_tokens),
                 ninfer::product::format_pretty_count(total_scored_tokens),
                 ninfer::product::format_pretty_count(total_windows),
                 ninfer::product::format_pretty_duration(preflight_seconds));

    const std::filesystem::path output_directory =
        prepare_output_directory(options, load, kv, corpus);
    const Clock::time_point scoring_started      = Clock::now();
    logger->info("scoring | {} streams | {} tokens | {} windows",
                 ninfer::product::format_pretty_count(streams.size()),
                 ninfer::product::format_pretty_count(total_scored_tokens),
                 ninfer::product::format_pretty_count(total_windows));
    Clock::time_point next_progress = scoring_started + std::chrono::seconds(10);
    ScoreAggregate overall;
    std::map<std::string, ScoreAggregate> domains;
    json stream_reports             = json::array();
    std::uint64_t completed_windows = 0;

    for (std::size_t stream_index = 0; stream_index < streams.size(); ++stream_index) {
        EvaluationStream& stream = streams[stream_index];
        std::ostringstream stream_status;
        stream_status << "  scoring [" << stream_index + 1 << '/' << streams.size() << "] "
                      << ninfer::product::format_pretty_text(stream.source.id) << " | "
                      << ninfer::product::format_pretty_count(stream.tokens.size()) << " tokens | "
                      << ninfer::product::format_pretty_count(stream.windows.size()) << " windows";
        if (progress->enabled()) {
            progress->update(stream_status.str());
        } else {
            logger->debug("{}", stream_status.str());
        }
        const Clock::time_point stream_started = Clock::now();
        ScoreAggregate stream_score;
        json window_reports = json::array();
        for (std::size_t window_index = 0; window_index < stream.windows.size(); ++window_index) {
            const WindowPlan& window = stream.windows[window_index];
            std::vector<ninfer::TokenId> input(
                stream.tokens.begin() + static_cast<std::ptrdiff_t>(window.input_begin),
                stream.tokens.begin() + static_cast<std::ptrdiff_t>(window.input_end));
            const Clock::time_point window_started = Clock::now();
            std::vector<float> logprobs;
            try {
                logprobs = engine.score_tokens(std::move(input), window.first_target);
            } catch (const std::exception& error) {
                throw std::runtime_error("scoring " + stream.source.id + " window " +
                                         std::to_string(window_index) + " failed: " + error.what());
            }
            const std::size_t expected = window.target_end - window.target_begin;
            if (logprobs.size() != expected) {
                throw std::runtime_error("scoring returned an invalid target count for " +
                                         stream.source.id);
            }
            ScoreAggregate window_score;
            window_score.add(logprobs);
            stream_score.add(window_score);
            overall.add(window_score);
            domains[stream.source.domain].add(window_score);
            ++completed_windows;
            json window_report            = aggregate_json(window_score);
            window_report["index"]        = window_index;
            window_report["input_begin"]  = window.input_begin;
            window_report["input_end"]    = window.input_end;
            window_report["target_begin"] = window.target_begin;
            window_report["target_end"]   = window.target_end;
            window_report["first_target"] = window.first_target;
            window_report["seconds"]      = seconds_since(window_started);
            window_reports.push_back(std::move(window_report));

            if (Clock::now() >= next_progress) {
                const double elapsed = seconds_since(scoring_started);
                const double rate    = static_cast<double>(overall.scored_tokens) / elapsed;
                const std::uint64_t remaining = total_scored_tokens - overall.scored_tokens;
                const double eta = rate > 0 ? static_cast<double>(remaining) / rate : 0.0;
                std::ostringstream line;
                line << "scoring | " << ninfer::product::format_pretty_count(overall.scored_tokens)
                     << '/' << ninfer::product::format_pretty_count(total_scored_tokens)
                     << " tokens | " << completed_windows << '/' << total_windows
                     << " windows | PPL " << std::fixed << std::setprecision(4) << overall.ppl()
                     << " | " << ninfer::product::format_pretty_rate(rate, "tok") << " | elapsed "
                     << ninfer::product::format_pretty_duration(elapsed) << " | ETA "
                     << ninfer::product::format_pretty_duration(eta);
                if (progress->enabled()) {
                    progress->update("  " + line.str());
                } else {
                    logger->info("{}", line.str());
                }
                next_progress = Clock::now() + std::chrono::seconds(10);
            }
        }
        const double stream_seconds = seconds_since(stream_started);
        progress->clear();
        logger->info("[{}/{}] {} | {} scored tokens | PPL {:.6g} | {}", stream_index + 1,
                     streams.size(), ninfer::product::format_pretty_text(stream.source.id),
                     ninfer::product::format_pretty_count(stream_score.scored_tokens),
                     stream_score.ppl(), ninfer::product::format_pretty_duration(stream_seconds));
        json stream_report               = aggregate_json(stream_score);
        stream_report["id"]              = stream.source.id;
        stream_report["domain"]          = stream.source.domain;
        stream_report["path"]            = stream.source.path.string();
        stream_report["input_tokens"]    = stream.tokens.size();
        stream_report["unscored_tokens"] = 1;
        stream_report["seconds"]         = stream_seconds;
        stream_report["windows"]         = std::move(window_reports);
        stream_reports.push_back(std::move(stream_report));
    }

    const double scoring_seconds = seconds_since(scoring_started);
    progress->clear();
    logger->info("scoring complete | {} tokens | {} windows | PPL {:.6g} | {} | {}",
                 ninfer::product::format_pretty_count(overall.scored_tokens), completed_windows,
                 overall.ppl(), ninfer::product::format_pretty_duration(scoring_seconds),
                 ninfer::product::format_pretty_rate(
                     static_cast<double>(overall.scored_tokens) / scoring_seconds, "tok"));
    json domain_reports = json::array();
    for (const auto& [domain, aggregate] : domains) {
        json item      = aggregate_json(aggregate);
        item["domain"] = domain;
        domain_reports.push_back(std::move(item));
    }

    json report{
        {"schema_version", 4},
        {"metric",
         {{"name", "fixed-window truncated-context causal perplexity"}, {"log_base", "natural"}}},
        {"artifact",
         {{"path", std::filesystem::absolute(options.artifact).lexically_normal().string()},
          {"architecture", load.architecture},
          {"name", load.model_name},
          {"prefill_signature", load.prefill_signature},
          {"formats", load.weight_formats}}},
        {"corpus",
         {{"id", corpus.corpus_id},
          {"mode", corpus.mode},
          {"source", corpus.source.string()},
          {"stream_count", streams.size()}}},
        {"execution",
         {{"purpose", "causal_scoring"},
          {"device", options.device},
          {"context_tokens", options.context},
          {"rope_yarn", options.rope_yarn},
          {"rope_yarn_factor", options.rope_yarn_factor},
          {"rope_scaling_factor", options.rope_scaling_factor},
          {"rope_scaling_original_context", options.rope_scaling_original_context},
          {"fast_prefill", options.fast_prefill},
          {"gguf_shared_scales", options.gguf_shared_scales},
          {"int4_w4a8", options.int4_w4a8},
          {"fast_prefill_kernel", options.fast_prefill_kernel},
          {"stride_tokens", options.disjoint ? options.context : options.stride},
          {"windows", options.disjoint ? "disjoint" : "sliding"},
          {"prefill_chunk_tokens", 1024},
          {"score_tile_tokens", 1024},
          {"kv_dtype", kv_name(kv)},
          {"qsa_indexer_dtype", ninfer::qsa_indexer_dtype_name(options.qsa_indexer_dtype)},
          {"loop_kv", ninfer::product::loop_kv_name(options.loop_kv)},
          {"loop_adapter", options.loop_depth.adapter.empty()
                               ? nlohmann::json(nullptr)
                               : nlohmann::json(options.loop_depth.adapter.string())},
          {"loop_passes", options.loop_depth.passes},
          {"loop_cd_omega", options.loop_depth.cd_omega ? nlohmann::json(*options.loop_depth.cd_omega)
                                                         : nlohmann::json("auto")},
          {"loop_cd_ref", ninfer::product::loop_cd_reference_name(options.loop_depth.cd_reference)},
          {"loop_cd_mode", ninfer::product::loop_cd_mode_name(options.loop_depth.cd_mode)},
          {"loop_halt_threshold", options.loop_depth.halt_threshold
                                      ? nlohmann::json(*options.loop_depth.halt_threshold)
                                      : nlohmann::json("auto")}}},
        {"timing",
         {{"load_seconds", load.load_seconds},
          {"read_and_tokenize_seconds", preflight_seconds},
          {"score_seconds", scoring_seconds},
          {"total_seconds", seconds_since(total_started)},
          {"scored_tokens_per_second",
           static_cast<double>(overall.scored_tokens) / scoring_seconds}}},
        {"streams", std::move(stream_reports)},
        {"domains", std::move(domain_reports)},
        {"overall", aggregate_json(overall)},
    };

    const std::filesystem::path temporary = output_directory / "report.json.tmp";
    const std::filesystem::path final     = output_directory / "report.json";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) { throw std::runtime_error("cannot create report: " + temporary.string()); }
        output << std::setw(2) << report << '\n';
        output.flush();
        if (!output) { throw std::runtime_error("cannot write report: " + temporary.string()); }
    }
    std::filesystem::rename(temporary, final);

    std::cout << "Perplexity result\n"
              << "artifact: " << load.model_name << '\n'
              << "kv: " << kv_name(kv) << ", corpus: " << corpus.corpus_id << " / " << corpus.mode
              << ", context/stride: " << options.context << '/'
              << (options.disjoint ? options.context : options.stride)
              << (options.disjoint ? " (disjoint windows)" : "") << "\n\n";
    std::cout << std::left << std::setw(24) << "domain" << std::right << std::setw(16) << "tokens"
              << std::setw(16) << "mean_nll" << std::setw(16) << "ppl" << '\n';
    for (const auto& [domain, aggregate] : domains) {
        std::cout << std::left << std::setw(24) << domain << std::right << std::setw(16)
                  << aggregate.scored_tokens << std::setw(16) << std::fixed << std::setprecision(6)
                  << aggregate.mean_nll() << std::setw(16) << aggregate.ppl() << '\n';
    }
    std::cout << std::left << std::setw(24) << "overall" << std::right << std::setw(16)
              << overall.scored_tokens << std::setw(16) << std::fixed << std::setprecision(6)
              << overall.mean_nll() << std::setw(16) << overall.ppl() << "\n\n"
              << "score rate: " << std::setprecision(1)
              << static_cast<double>(overall.scored_tokens) / scoring_seconds << " tok/s\n"
              << "report: " << final << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "ninfer-perplexity: " << error.what() << '\n';
        std::cerr << usage_text();
        return 1;
    }
    if (options.help_requested) {
        std::cout << usage_text();
        return 0;
    }

    ninfer::product::LoggingRuntime logging(
        {.logger_name  = "ninfer-perplexity",
         .level        = options.log_level,
         .presentation = ninfer::product::LogPresentation::Tool});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    logger->info("build {} ({})", NINFER_BUILD_ID, NINFER_TOOLCHAIN);
    ninfer::product::StartupLogRenderer startup_log(logging);
    try {
        // OWNER/REPO[:FILE] names an artifact on the Hugging Face Hub, fetched into its cache.
        options.artifact = ninfer::product::hub::resolve_artifact(
            options.artifact.string(), [&](const std::string& line) { logger->info("{}", line); });
        if (!options.loop_depth.adapter.empty()) {
            options.loop_depth.adapter = ninfer::product::hub::resolve_artifact(
                options.loop_depth.adapter.string(),
                [&](const std::string& line) { logger->info("{}", line); });
        }
        return run(options, logger, startup_log, logging.terminal_progress());
    } catch (const std::exception& error) {
        logging.terminal_progress()->clear();
        logger->error("{}", ninfer::product::format_pretty_text(error.what()));
        return 1;
    }
}
